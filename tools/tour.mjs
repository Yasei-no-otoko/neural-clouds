// Render the canvas at exact frame times. Stream the pixels to FFmpeg without
// screenshots, intermediate files or wall-clock timing dependencies.
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { mkdir, rename } from 'node:fs/promises';
import { createServer } from 'node:http';
import { chromium } from 'playwright';
import { duration } from '../site/flight.js';
import { serveSite } from './site.mjs';

const width = 2160,
  height = 3840,
  fps = 60,
  samples = 24;
const frames = duration * fps;
const name = 'data/exports/fast-clouds-2160x3840-60';
await mkdir('data/exports', { recursive: true });
const encoder = spawn(
  'ffmpeg',
  [
    '-hide_banner',
    '-loglevel',
    'warning',
    '-y',
    '-f',
    'rawvideo',
    '-pix_fmt',
    'rgba',
    '-video_size',
    width + 'x' + height,
    '-framerate',
    String(fps),
    '-i',
    'pipe:0',
    '-vf',
    'vflip,scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p',
    '-an',
    '-c:v',
    'libx264',
    '-preset',
    'medium',
    '-crf',
    '14',
    '-profile:v',
    'high',
    '-level:v',
    '5.2',
    '-color_primaries',
    'bt709',
    '-colorspace',
    'bt709',
    '-color_trc',
    'bt709',
    '-movflags',
    '+faststart',
    name + '.part.mp4',
  ],
  { stdio: ['pipe', 'ignore', 'inherit'] }
);
await once(encoder, 'spawn');
const closed = once(encoder, 'close');
const token = '/frames/' + randomUUID();
let next = 0;
const started = performance.now();
const server = createServer((req, res) => {
  if (req.method !== 'POST') return serveSite(req, res);
  if (
    req.socket.remoteAddress !== '127.0.0.1' ||
    req.url !== token + '/' + next ||
    Number(req.headers['content-length']) !== width * height * 4 ||
    !encoder.stdin.writable
  )
    return res.writeHead(400).end();
  req.pipe(encoder.stdin, { end: false });
  req.on('end', () => {
    next++;
    if (next === 1 || next % fps === 0)
      console.log(
        next + '/' + frames + ' frames in ' + ((performance.now() - started) / 1000).toFixed(1) + ' s'
      );
    res.writeHead(204).end();
  });
});
encoder.stdin.on('error', () => server.closeAllConnections());
server.listen(0, '0.0.0.0');
await once(server, 'listening');
let browser;
try {
  browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: [
      '--js-flags=--expose-gc',
      '--enable-gpu',
      '--ignore-gpu-blocklist',
      '--use-gl=angle',
      '--use-angle=gl-egl',
      '--ozone-platform=headless',
    ],
  });
  const page = await browser.newPage();
  page.on('requestfailed', (req) => console.error(req.method(), req.failure()));
  page.on('console', (msg) => {
    if (msg.text().includes('ERR_')) console.error(msg.text());
  });
  await page.goto('http://127.0.0.1:' + server.address().port + '/network.glsl');
  await page.evaluate(
    async ({ width, height, fps, samples, frames, token }) => {
      const { createRenderer } = await import('./renderer.js');
      const { pathAt, divider } = await import('./flight.js');
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const { gl, resize, draw } = await createRenderer(canvas);
      if (gl.drawingBufferWidth !== width || gl.drawingBufferHeight !== height)
        throw Error('WebGL could not allocate a full-size canvas');
      resize(width, height);
      const pixels = new Uint8Array(width * height * 4);
      let pending;
      for (let i = 0; i < frames; i++) {
        // Promptly release the previous frames' 32 MiB Blobs in long renders.
        if (i % 12 === 0) window.gc?.();
        const time = i / fps;
        const pose = pathAt(time, width / height);
        const split = divider(time);
        // Reset each frame to prevent trails at the wipe and at camera cuts.
        for (let j = 0; j < samples; j++)
          draw(pose, {
            time,
            split,
            step: 0.38,
            still: true,
            reset: j === 0,
            resolve: j === samples - 1,
          });
        gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
        if (gl.isContextLost() || gl.getError()) throw Error('Readback failed at frame ' + i);
        // The Blob snapshots the pixels and keeps raw bytes out of the DevTools protocol.
        if (pending && !(await pending).ok) throw Error('Encoder stopped at frame ' + (i - 1));
        pending = fetch(token + '/' + i, { method: 'POST', body: new Blob([pixels]) });
      }
      if (!(await pending).ok) throw Error('Final frame failed');
    },
    { width, height, fps, samples, frames, token }
  );
  encoder.stdin.end();
  const [code] = await closed;
  if (code !== 0 || next !== frames) throw Error('Incomplete render');
  await rename(name + '.part.mp4', name + '.mp4');
  console.log('Saved ' + name + '.mp4');
} finally {
  encoder.stdin.destroy();
  server.close();
  await browser?.close();
}
