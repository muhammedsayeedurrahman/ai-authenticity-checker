#!/usr/bin/env node
/**
 * Renders the ProofyX landing films from the Three.js instrument (no third-party footage).
 *
 *   npm run dev                              # in one terminal
 *   node scripts/render_media.mjs [clip...]  # in another; default: every clip
 *
 * Output: public/media/proofyx/rendered/<clip>.mp4 and rendered/posters/<clip>.jpg.
 * Env: DEV_URL (default http://localhost:5173), CHROME_BIN, CHROME_GL_ARGS (override GL flags).
 */
import { createServer } from 'node:http';
import { spawn, execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = join(ROOT, 'public/media/proofyx/rendered');
const DEV_URL = process.env.DEV_URL || 'http://localhost:5173';
const CHROME = process.env.CHROME_BIN || 'google-chrome-stable';
const GL_ARGS = (process.env.CHROME_GL_ARGS || '--use-angle=swiftshader --enable-unsafe-swiftshader --ignore-gpu-blocklist').split(' ');
const ALL = ['hero', 'exploded', 'decomposition', 'macro', 'profile'];
const FPS = 24;

const clips = process.argv.slice(2);
const todo = clips.length ? clips : ALL;
const bad = todo.filter((c) => !ALL.includes(c));
if (bad.length) {
  console.error(`unknown clip(s): ${bad.join(', ')}. valid: ${ALL.join(', ')}`);
  process.exit(1);
}

const work = mkdtempSync(join(tmpdir(), 'proofyx-render-'));
let onDone = () => {};

const server = createServer((req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  if (req.method === 'OPTIONS') return res.writeHead(204).end();
  const [, kind, clip, idx] = req.url.split('/');
  if (!ALL.includes(clip)) return res.writeHead(400).end();
  const chunks = [];
  req.on('data', (c) => chunks.push(c));
  req.on('end', () => {
    if (kind === 'frame') {
      const body = Buffer.concat(chunks).toString();
      const png = Buffer.from(body.replace(/^data:image\/png;base64,/, ''), 'base64');
      writeFileSync(join(work, clip, `${String(idx).padStart(4, '0')}.png`), png);
    } else if (kind === 'done') {
      onDone();
    }
    res.writeHead(200).end('ok');
  });
});

const renderClip = (clip) =>
  new Promise((resolve, reject) => {
    mkdirSync(join(work, clip), { recursive: true });
    const profile = mkdtempSync(join(work, 'chrome-'));
    const chrome = spawn(CHROME, [
      '--headless=new', '--window-size=1920,1080', '--force-device-scale-factor=1', '--hide-scrollbars',
      '--no-first-run', `--user-data-dir=${profile}`, ...GL_ARGS, `${DEV_URL}/__capture?clip=${clip}`,
    ], { stdio: 'ignore' });
    chrome.on('error', reject);
    onDone = () => { chrome.kill(); resolve(); };
    chrome.on('exit', (code) => code && reject(new Error(`chrome exited ${code} before ${clip} finished`)));
  });

const encode = (clip) => {
  mkdirSync(join(OUT, 'posters'), { recursive: true });
  const frames = join(work, clip, '%04d.png');
  execFileSync('ffmpeg', ['-y', '-v', 'error', '-framerate', String(FPS), '-i', frames,
    '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
    join(OUT, `${clip}.mp4`)]);
  execFileSync('ffmpeg', ['-y', '-v', 'error', '-i', join(work, clip, '0000.png'), '-q:v', '2',
    join(OUT, 'posters', `${clip}.jpg`)]);
};

server.listen(5198, '127.0.0.1', async () => {
  try {
    for (const clip of todo) {
      console.log(`rendering ${clip}…`);
      await renderClip(clip);
      encode(clip);
      console.log(`  -> ${join(OUT, `${clip}.mp4`)}`);
    }
  } catch (err) {
    console.error(err.message);
    process.exitCode = 1;
  } finally {
    server.close();
    rmSync(work, { recursive: true, force: true });
  }
});
