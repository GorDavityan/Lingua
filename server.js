import express from 'express';
import fs from 'fs/promises';
import crypto from 'crypto';
import path from 'path';
import { fileURLToPath } from 'url';
import { execFile } from 'child_process';
import { promisify } from 'util';
import { GoogleGenAI } from '@google/genai';

const execFileAsync = promisify(execFile);
import {
  AUDIO_DIR,
  buildAudioSprite,
  getRegalClip,
  readSpriteManifest,
  saveRegalClip,
  scheduleSpriteRebuild,
} from './audioSprite.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const TTS_MODEL = 'gemini-3.8-flash-lite-tts';
const TTS_FALLBACK_MODEL = 'gemini-3.8-flash-tts';
const DISK_CACHE_DIR = '/tmp/lingua-tts-cache';

app.use(express.json({ limit: '16kb' }));
app.use(
  ['/audio', '/public/audio'],
  express.static(AUDIO_DIR, {
    setHeaders(res, filePath) {
      if (filePath.endsWith('.ogg')) res.type('audio/ogg');
      else if (filePath.endsWith('.m4a')) res.type('audio/mp4');
      res.setHeader('Cache-Control', 'no-cache');
    },
  })
);
app.use('/public/assets', express.static(path.join(__dirname, 'public', 'assets')));
app.use('/public/slides', express.static(path.join(__dirname, 'public', 'slides')));
app.get('/presentation.html', (_req, res) => {
  res.sendFile(path.join(__dirname, 'presentation.html'));
});

let aiClient = null;
function getAI() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) return null;
  if (!aiClient) {
    aiClient = new GoogleGenAI({
      apiKey,
      apiVersion: 'v1beta',
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return aiClient;
}

const ttsCache = new Map();
const inFlight = new Map();
const MAX_CACHE = 500;

fs.mkdir(DISK_CACHE_DIR, { recursive: true }).catch(() => {});

function cacheFilePath(key) {
  const hash = crypto.createHash('sha256').update(key).digest('hex');
  return path.join(DISK_CACHE_DIR, `${hash}.json`);
}

async function cacheGet(key) {
  const mem = ttsCache.get(key);
  if (mem) return mem;

  const regal = await getRegalClip(key);
  if (regal?.audio) {
    const payload = { audio: regal.audio, mimeType: regal.mimeType || 'audio/wav' };
    ttsCache.set(key, payload);
    return payload;
  }

  try {
    const raw = await fs.readFile(cacheFilePath(key), 'utf8');
    const parsed = JSON.parse(raw);
    if (parsed?.audio) {
      if (ttsCache.size >= MAX_CACHE) {
        const oldestKey = ttsCache.keys().next().value;
        if (oldestKey !== undefined) ttsCache.delete(oldestKey);
      }
      ttsCache.set(key, parsed);
      return parsed;
    }
  } catch {}
  return null;
}

async function cacheSet(key, lang, text, payload) {
  if (ttsCache.size >= MAX_CACHE) {
    const oldestKey = ttsCache.keys().next().value;
    if (oldestKey !== undefined) ttsCache.delete(oldestKey);
  }
  ttsCache.set(key, payload);
  fs.writeFile(cacheFilePath(key), JSON.stringify(payload)).catch(() => {});
  await saveRegalClip(key, lang, text, payload.audio, payload.mimeType).catch(() => {});
}

function buildTtsParams(rawText, lang, model = TTS_MODEL) {
  const style =
    lang === 'hy'
      ? 'Regal Monarch: poised, commanding, distinguished sovereign with deep resonance, crisp enunciation, and measured royal cadence speaking natural Eastern Armenian.'
      : 'Regal Monarch: poised, commanding, distinguished sovereign with deep resonance, crisp British diction, and measured royal cadence.';

  return {
    model,
    input: [
      {
        type: 'text',
        text: rawText,
        annotations: [
          {
            type: 'speech_metadata',
            style,
          },
        ],
      },
    ],
    response_format: { type: 'audio' },
    generation_config: {
      speech_config: [
        {
          language: lang === 'hy' ? 'hy-AM' : 'en-GB',
          voice: 'Charon',
        },
      ],
    },
  };
}

function parseErrorStatus(err) {
  const rawStatus = err?.status || err?.code;
  if (typeof rawStatus === 'number' && rawStatus >= 400 && rawStatus < 600) return rawStatus;
  const msg = String(err?.message || '');
  if (msg.includes('429') || msg.includes('RESOURCE_EXHAUSTED')) return 429;
  if (msg.includes('403') || msg.includes('PERMISSION_DENIED')) return 403;
  if (msg.includes('401') || msg.includes('API_KEY_INVALID')) return 401;
  if (msg.includes('404') || msg.includes('NOT_FOUND')) return 404;
  return 500;
}

const modelCooldownUntil = new Map();

function parseRetryDelayMs(err) {
  const msg = String(err?.message || '');
  const full = msg.match(/retry in\s+(?:(\d+)h)?(?:(\d+)m)?([\d.]+)s/i);
  if (full) {
    const h = Number(full[1] || 0);
    const m = Number(full[2] || 0);
    const s = Number(full[3] || 0);
    const totalMs = Math.ceil((h * 3600 + m * 60 + s) * 1000);
    return Math.max(15000, Math.min(totalMs, 300000));
  }
  return msg.includes('per day') ? 300000 : 60000;
}

function getRateLimitInfo() {
  const now = Date.now();
  const liteUntil = modelCooldownUntil.get(TTS_MODEL) || 0;
  const flashUntil = modelCooldownUntil.get(TTS_FALLBACK_MODEL) || 0;
  const bothBlocked = liteUntil > now && flashUntil > now;
  const retryAfterSeconds = bothBlocked
    ? Math.max(1, Math.ceil((Math.min(liteUntil, flashUntil) - now) / 1000))
    : 0;
  return { rateLimited: bothBlocked, retryAfterSeconds };
}

async function generateRegalClip(rawText, lang, { rebuildImmediately = false } = {}) {
  const cacheKey = `${lang}:${rawText}`;
  const cached = await cacheGet(cacheKey);
  if (cached) return { ...cached, cached: true };

  const ai = getAI();
  if (!ai) {
    const err = new Error('GEMINI_API_KEY is not configured. Add it in Settings > Secrets to use Regal Monarch.');
    err.status = 503;
    throw err;
  }

  const rl = getRateLimitInfo();
  if (rl.rateLimited) {
    const err = new Error(`Regal Monarch rate limit active. Retry in ${rl.retryAfterSeconds}s or upgrade tier.`);
    err.status = 429;
    err.retryAfterSeconds = rl.retryAfterSeconds;
    throw err;
  }

  let pending = inFlight.get(cacheKey);
  if (!pending) {
    pending = (async () => {
      const modelsToTry = [TTS_MODEL, TTS_FALLBACK_MODEL].filter(
        (m, idx, arr) => arr.indexOf(m) === idx && (modelCooldownUntil.get(m) || 0) <= Date.now()
      );
      let interaction = null;
      let lastErr = null;
      for (const model of modelsToTry) {
        try {
          interaction = await ai.interactions.create(buildTtsParams(rawText, lang, model));
          modelCooldownUntil.delete(model);
          break;
        } catch (err) {
          lastErr = err;
          if (parseErrorStatus(err) === 429) {
            const delayMs = parseRetryDelayMs(err);
            modelCooldownUntil.set(model, Date.now() + delayMs);
            console.warn(`TTS quota limit for ${model}; pausing retries for ${Math.round(delayMs / 1000)}s.`);
            continue;
          }
          throw err;
        }
      }
      if (!interaction) {
        throw lastErr || new Error('Regal Monarch rate limit reached.');
      }
      const outputAudio = interaction.output_audio;
      const audio = outputAudio?.data;
      const mimeType = outputAudio?.mime_type || 'audio/wav';
      if (!audio) {
        throw new Error('No audio returned from speech model.');
      }
      const payload = { audio, mimeType };
      await cacheSet(cacheKey, lang, rawText, payload);
      if (rebuildImmediately) {
        await buildAudioSprite().catch(() => {});
      } else {
        scheduleSpriteRebuild(600);
      }
      return { ...payload, cached: false };
    })().finally(() => {
      inFlight.delete(cacheKey);
    });
    inFlight.set(cacheKey, pending);
  }

  return pending;
}

app.get('/api/audio/manifest', async (_req, res) => {
  try {
    let manifest = await readSpriteManifest();
    if (!manifest) {
      manifest = await buildAudioSprite();
    }
    let totalCourseKeys = manifest.totalClips;
    try {
      const courseKeys = JSON.parse(await fs.readFile(path.join(AUDIO_DIR, 'course-keys.json'), 'utf8'));
      if (Array.isArray(courseKeys)) totalCourseKeys = courseKeys.length;
    } catch {}
    return res.json({
      ...manifest,
      configured: Boolean(process.env.GEMINI_API_KEY),
      ...getRateLimitInfo(),
      totalCourseKeys,
    });
  } catch (err) {
    return res.status(500).json({ error: err?.message || 'Failed to read audio manifest.' });
  }
});

app.get('/api/tts/status', async (_req, res) => {
  const manifest = await readSpriteManifest();
  res.json({
    configured: Boolean(process.env.GEMINI_API_KEY),
    model: TTS_MODEL,
    voice: 'Regal Monarch',
    ...getRateLimitInfo(),
    sprite: manifest
      ? {
          version: manifest.version,
          totalClips: manifest.totalClips,
          regalCount: manifest.regalCount,
          totalDuration: manifest.totalDuration,
        }
      : null,
  });
});

app.post('/api/tts', async (req, res) => {
  try {
    const rawText = typeof req.body?.text === 'string' ? req.body.text.trim() : '';
    const lang = req.body?.lang === 'hy' ? 'hy' : 'en';

    if (!rawText || rawText.length > 500) {
      return res.status(400).json({ error: 'Invalid text for speech generation.' });
    }

    const payload = await generateRegalClip(rawText, lang);
    return res.json({
      audio: payload.audio,
      mimeType: payload.mimeType,
      voice: 'Regal Monarch',
    });
  } catch (err) {
    const status = parseErrorStatus(err);
    if (status !== 429) {
      console.error('TTS error:', err?.message || err);
    }
    return res.status(status).json({
      error:
        status === 429
          ? 'Regal Monarch Free Tier daily limit reached. Preloaded .ogg words remain instant.'
          : err?.message || 'Speech generation failed.',
      code: status === 429 ? 'RATE_LIMIT' : 'TTS_ERROR',
      retryAfterSeconds: err?.retryAfterSeconds || getRateLimitInfo().retryAfterSeconds || 60,
    });
  }
});

app.post('/api/audio/sync-regal', async (req, res) => {
  try {
    if (!getAI()) {
      return res.status(503).json({
        error: 'GEMINI_API_KEY is not configured. Add it in Settings > Secrets to generate Regal Monarch clips.',
      });
    }

    const reqLimit = Number(req.body?.limit);
    const limit = Number.isFinite(reqLimit) ? Math.max(1, Math.min(8, Math.floor(reqLimit))) : 3;

    let manifest = (await readSpriteManifest()) || (await buildAudioSprite());
    const courseKeys = JSON.parse(await fs.readFile(path.join(AUDIO_DIR, 'course-keys.json'), 'utf8'));

    let added = 0;
    let rateLimited = false;
    let lastError = null;

    for (const item of courseKeys) {
      if (added >= limit) break;
      const existing = manifest?.sprites?.[item.key];
      if (existing && existing[2] === 1) continue;
      try {
        await generateRegalClip(item.text, item.lang, { rebuildImmediately: false });
        added++;
      } catch (err) {
        const status = parseErrorStatus(err);
        lastError = err?.message || 'Speech generation failed.';
        if (status === 429) {
          rateLimited = true;
          break;
        }
      }
    }

    if (added > 0) {
      manifest = await buildAudioSprite();
    }

    return res.json({
      added,
      rateLimited,
      error: lastError,
      manifest,
    });
  } catch (err) {
    const status = parseErrorStatus(err);
    return res.status(status).json({ error: err?.message || 'Sync failed.' });
  }
});

async function detectSpeechSegments(wavPath, totalDur, expectedCount) {
  const thresholds = [0.85, 0.7, 1.0, 0.55, 1.15, 0.42, 0.32];
  const counts = [];
  for (const d of thresholds) {
    const { stderr } = await execFileAsync('ffmpeg', [
      '-i', wavPath,
      '-af', `silencedetect=noise=-36dB:d=${d}`,
      '-f', 'null', '-',
    ]);
    const silences = [];
    let curStart = null;
    for (const line of stderr.split('\n')) {
      const mStart = line.match(/silence_start:\s*([\d.]+)/);
      if (mStart) curStart = Number(mStart[1]);
      const mEnd = line.match(/silence_end:\s*([\d.]+)/);
      if (mEnd) {
        const end = Number(mEnd[1]);
        silences.push([curStart ?? 0, end]);
        curStart = null;
      }
    }
    if (curStart !== null) {
      silences.push([curStart, totalDur]);
    }
    const segs = [];
    let pos = 0;
    for (const [sStart, sEnd] of silences) {
      if (sStart - pos >= 0.16) {
        segs.push([pos, sStart]);
      }
      pos = Math.max(pos, sEnd);
    }
    if (totalDur - pos >= 0.16) {
      segs.push([pos, totalDur]);
    }
    counts.push({ d, count: segs.length });
    if (segs.length === expectedCount) {
      return { segments: segs, threshold: d, counts };
    }
  }
  return { segments: null, counts };
}

app.post('/api/audio/batch-sync', async (req, res) => {
  const ai = getAI();
  if (!ai) {
    return res.status(503).json({ error: 'GEMINI_API_KEY not configured.' });
  }
  const rl = getRateLimitInfo();
  if (rl.rateLimited) {
    return res.status(429).json({ error: 'Rate limit active', retryAfterSeconds: rl.retryAfterSeconds });
  }

  const lang = req.body?.lang === 'hy' ? 'hy' : 'en';
  const batchSize = Math.max(1, Math.min(26, Number(req.body?.batchSize) || 12));
  const includePhrases = Boolean(req.body?.includePhrases);
  const skipRebuild = Boolean(req.body?.skipRebuild);

  let manifest = (await readSpriteManifest()) || (await buildAudioSprite());
  const courseKeys = JSON.parse(await fs.readFile(path.join(AUDIO_DIR, 'course-keys.json'), 'utf8'));
  const pendingItems = [];
  for (const item of courseKeys) {
    if (item.lang !== lang) continue;
    const cached = await getRegalClip(item.key);
    if (cached) continue;
    const wordCount = item.text.trim().split(/\s+/).length;
    if (!includePhrases && wordCount > 2) continue;
    pendingItems.push(item);
    if (pendingItems.length >= batchSize) break;
  }

  if (!pendingItems.length) {
    if (!skipRebuild) manifest = await buildAudioSprite();
    return res.json({ added: 0, remaining: 0, manifest });
  }

  const sep = includePhrases ? ' ... ... ... ... ... ' : ' ... ... ... ... ';
  const joinedText = pendingItems
    .map((it) => it.text.replace(/[.!?։]+$/g, '') + '.')
    .join(sep);

  const style =
    lang === 'hy'
      ? 'Regal Monarch: poised, commanding, distinguished sovereign with deep resonance, crisp enunciation, and measured royal cadence speaking natural Eastern Armenian. Pause for two full seconds of complete silence after each item.'
      : 'Regal Monarch: poised, commanding, distinguished sovereign with deep resonance, crisp British diction, and measured royal cadence. Pause for two full seconds of complete silence after each item.';

  const modelsToTry = [TTS_MODEL, TTS_FALLBACK_MODEL].filter(
    (m, idx, arr) => arr.indexOf(m) === idx && (modelCooldownUntil.get(m) || 0) <= Date.now()
  );

  let interaction = null;
  let lastErr = null;
  for (const model of modelsToTry) {
    try {
      interaction = await ai.interactions.create({
        model,
        input: [{ type: 'text', text: joinedText, annotations: [{ type: 'speech_metadata', style }] }],
        response_format: { type: 'audio' },
        generation_config: { speech_config: [{ language: lang === 'hy' ? 'hy-AM' : 'en-GB', voice: 'Charon' }] },
      });
      modelCooldownUntil.delete(model);
      break;
    } catch (err) {
      lastErr = err;
      if (parseErrorStatus(err) === 429) {
        const delayMs = parseRetryDelayMs(err);
        modelCooldownUntil.set(model, Date.now() + delayMs);
        continue;
      }
      return res.status(parseErrorStatus(err)).json({ error: err?.message || 'Batch TTS failed.' });
    }
  }

  if (!interaction) {
    return res.status(429).json({
      error: lastErr?.message || 'Rate limit exceeded.',
      rateLimited: true,
      retryAfterSeconds: getRateLimitInfo().retryAfterSeconds || 60,
    });
  }

  const audioB64 = interaction.output_audio?.data;
  if (!audioB64) {
    return res.status(502).json({ error: 'No audio returned from model.' });
  }

  const tmpDir = path.join(AUDIO_DIR, `.tmp-batch-${process.pid}-${Date.now()}`);
  await fs.mkdir(tmpDir, { recursive: true });
  try {
    const batchWav = path.join(tmpDir, 'batch.wav');
    await fs.writeFile(batchWav, Buffer.from(audioB64, 'base64'));
    const { stdout: probeOut } = await execFileAsync('ffprobe', [
      '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', batchWav,
    ]);
    const totalDur = Number(probeOut.trim());
    const detected = await detectSpeechSegments(batchWav, totalDur, pendingItems.length);
    if (!detected.segments) {
      return res.status(422).json({
        error: 'Silence alignment count mismatch',
        expected: pendingItems.length,
        counts: detected.counts,
        items: pendingItems.map((x) => x.text),
      });
    }

    let added = 0;
    for (let i = 0; i < pendingItems.length; i++) {
      const [s, e] = detected.segments[i];
      const start = Math.max(0, s - 0.04);
      const end = Math.min(totalDur, e + 0.05);
      const segPath = path.join(tmpDir, `seg_${i}.wav`);
      await execFileAsync('ffmpeg', [
        '-y', '-loglevel', 'error',
        '-i', batchWav,
        '-ss', start.toFixed(4),
        '-to', end.toFixed(4),
        '-c:a', 'pcm_s16le',
        segPath,
      ]);
      const segBuf = await fs.readFile(segPath);
      const item = pendingItems[i];
      const b64 = segBuf.toString('base64');
      await cacheSet(item.key, item.lang, item.text, { audio: b64, mimeType: 'audio/wav' });
      added++;
    }

    if (!skipRebuild) {
      manifest = await buildAudioSprite();
    }
    return res.json({
      added,
      threshold: detected.threshold,
      items: pendingItems.map((x) => x.text),
      manifest: skipRebuild
        ? null
        : {
            totalClips: manifest.totalClips,
            regalCount: manifest.regalCount,
            totalDuration: manifest.totalDuration,
          },
    });
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
});

app.get('*', (_req, res) => {
  res.sendFile(path.join(__dirname, 'index.html'));
});

app.listen(PORT, '0.0.0.0', () => {
  console.log(`Lingua Village server listening on http://0.0.0.0:${PORT}`);
});
