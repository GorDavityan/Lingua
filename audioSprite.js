import fs from 'fs/promises';
import path from 'path';
import crypto from 'crypto';
import { execFile } from 'child_process';
import { promisify } from 'util';
import { fileURLToPath } from 'url';

const execFileAsync = promisify(execFile);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const AUDIO_DIR = path.join(__dirname, 'public', 'audio');
export const BASE_AUDIO_PATH = path.join(AUDIO_DIR, 'base-audio.json');
export const REGAL_CLIPS_DIR = path.join(AUDIO_DIR, 'regal-clips');
export const SPRITE_OGG_PATH = path.join(AUDIO_DIR, 'all-audio.ogg');
export const SPRITE_M4A_PATH = path.join(AUDIO_DIR, 'all-audio.m4a');
export const SPRITE_MANIFEST_PATH = path.join(AUDIO_DIR, 'all-audio.json');

const SAMPLE_RATE = 24000;
const BYTES_PER_SAMPLE = 2; // s16le mono
const GAP_SECONDS = 0.08;
const GAP_BYTES = Math.round(SAMPLE_RATE * GAP_SECONDS) * BYTES_PER_SAMPLE;

export function clipFileName(key) {
  const hash = crypto.createHash('sha256').update(key).digest('hex');
  return `${hash}.json`;
}

export async function saveRegalClip(key, lang, text, audio, mimeType = 'audio/wav') {
  await fs.mkdir(REGAL_CLIPS_DIR, { recursive: true });
  const filePath = path.join(REGAL_CLIPS_DIR, clipFileName(key));
  const payload = { key, lang, text, audio, mimeType, voice: 'Regal Monarch', savedAt: Date.now() };
  await fs.writeFile(filePath, JSON.stringify(payload), 'utf8');
  return payload;
}

export async function getRegalClip(key) {
  try {
    const raw = await fs.readFile(path.join(REGAL_CLIPS_DIR, clipFileName(key)), 'utf8');
    const parsed = JSON.parse(raw);
    if (parsed?.audio) return parsed;
  } catch {}
  return null;
}

function extFromMime(mimeType) {
  if (!mimeType) return 'wav';
  if (mimeType.includes('mpeg') || mimeType.includes('mp3')) return 'mp3';
  if (mimeType.includes('ogg')) return 'ogg';
  return 'wav';
}

async function decodeToPcm(base64Audio, mimeType, tmpDir, idx) {
  const ext = extFromMime(mimeType);
  const inPath = path.join(tmpDir, `in_${idx}.${ext}`);
  const outPath = path.join(tmpDir, `out_${idx}.pcm`);
  await fs.writeFile(inPath, Buffer.from(base64Audio, 'base64'));
  await execFileAsync('ffmpeg', [
    '-y',
    '-loglevel', 'error',
    '-i', inPath,
    '-f', 's16le',
    '-ar', String(SAMPLE_RATE),
    '-ac', '1',
    outPath,
  ]);
  const pcm = await fs.readFile(outPath);
  await Promise.all([
    fs.unlink(inPath).catch(() => {}),
    fs.unlink(outPath).catch(() => {}),
  ]);
  return pcm;
}

let buildQueue = Promise.resolve();
let scheduledTimer = null;

export function buildAudioSprite() {
  const run = buildQueue.then(() => doBuildAudioSprite());
  buildQueue = run.catch(() => {});
  return run;
}

export function scheduleSpriteRebuild(delayMs = 500) {
  if (scheduledTimer) clearTimeout(scheduledTimer);
  scheduledTimer = setTimeout(() => {
    scheduledTimer = null;
    buildAudioSprite().catch((err) => {
      console.error('Background sprite rebuild failed:', err?.message || err);
    });
  }, delayMs);
}

async function doBuildAudioSprite() {
  await fs.mkdir(AUDIO_DIR, { recursive: true });
  await fs.mkdir(REGAL_CLIPS_DIR, { recursive: true });

  const entries = new Map();

  try {
    const files = (await fs.readdir(REGAL_CLIPS_DIR)).filter((f) => f.endsWith('.json')).sort();
    for (const file of files) {
      try {
        const raw = await fs.readFile(path.join(REGAL_CLIPS_DIR, file), 'utf8');
        const clip = JSON.parse(raw);
        if (clip?.key && clip?.audio) {
          entries.set(clip.key, {
            key: clip.key,
            audio: clip.audio,
            mimeType: clip.mimeType || 'audio/wav',
            isRegal: true,
          });
        }
      } catch {}
    }
  } catch {}

  if (entries.size === 0) {
    throw new Error('No audio clips found to merge into all-audio.ogg');
  }

  const tmpDir = path.join(AUDIO_DIR, `.tmp-build-${process.pid}-${Date.now()}`);
  await fs.mkdir(tmpDir, { recursive: true });

  try {
    const pcmChunks = [];
    const silenceGap = Buffer.alloc(GAP_BYTES);
    const sprites = {};
    let byteOffset = 0;
    let idx = 0;
    let regalCount = 0;

    // Leading silence so initial playback starts cleanly without Vorbis framing edge
    const leadBytes = Math.round(SAMPLE_RATE * 0.04) * BYTES_PER_SAMPLE;
    pcmChunks.push(Buffer.alloc(leadBytes));
    byteOffset += leadBytes;

    const sortedKeys = Array.from(entries.keys()).sort();
    for (const key of sortedKeys) {
      const item = entries.get(key);
      const pcm = await decodeToPcm(item.audio, item.mimeType, tmpDir, idx++);
      if (!pcm.length) continue;

      const startSec = byteOffset / BYTES_PER_SAMPLE / SAMPLE_RATE;
      const durSec = pcm.length / BYTES_PER_SAMPLE / SAMPLE_RATE;

      pcmChunks.push(pcm);
      byteOffset += pcm.length;
      pcmChunks.push(silenceGap);
      byteOffset += silenceGap.length;

      sprites[key] = [
        Number(startSec.toFixed(4)),
        Number(durSec.toFixed(4)),
        item.isRegal ? 1 : 0,
      ];
      if (item.isRegal) regalCount++;
    }

    const totalDuration = Number((byteOffset / BYTES_PER_SAMPLE / SAMPLE_RATE).toFixed(4));
    const combinedPcmPath = path.join(tmpDir, 'combined.pcm');
    await fs.writeFile(combinedPcmPath, Buffer.concat(pcmChunks));

    const oggTmpPath = path.join(AUDIO_DIR, `all-audio.tmp.${process.pid}.ogg`);
    const m4aTmpPath = path.join(AUDIO_DIR, `all-audio.tmp.${process.pid}.m4a`);
    await Promise.all([
      execFileAsync('ffmpeg', [
        '-y',
        '-loglevel', 'error',
        '-f', 's16le',
        '-ar', String(SAMPLE_RATE),
        '-ac', '1',
        '-i', combinedPcmPath,
        '-c:a', 'libvorbis',
        '-q:a', '5',
        '-f', 'ogg',
        oggTmpPath,
      ]),
      execFileAsync('ffmpeg', [
        '-y',
        '-loglevel', 'error',
        '-f', 's16le',
        '-ar', String(SAMPLE_RATE),
        '-ac', '1',
        '-i', combinedPcmPath,
        '-c:a', 'aac',
        '-b:a', '64k',
        '-movflags', '+faststart',
        '-f', 'mp4',
        m4aTmpPath,
      ]),
    ]);

    const manifest = {
      version: Date.now(),
      sampleRate: SAMPLE_RATE,
      totalClips: Object.keys(sprites).length,
      regalCount,
      totalDuration,
      formats: ['ogg', 'm4a'],
      sprites,
    };

    const manifestTmpPath = path.join(AUDIO_DIR, `all-audio.json.tmp.${process.pid}`);
    await fs.writeFile(manifestTmpPath, JSON.stringify(manifest), 'utf8');

    await fs.rename(oggTmpPath, SPRITE_OGG_PATH);
    await fs.rename(m4aTmpPath, SPRITE_M4A_PATH);
    await fs.rename(manifestTmpPath, SPRITE_MANIFEST_PATH);

    return manifest;
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}

export async function readSpriteManifest() {
  try {
    const raw = await fs.readFile(SPRITE_MANIFEST_PATH, 'utf8');
    return JSON.parse(raw);
  } catch {
    return null;
  }
}
