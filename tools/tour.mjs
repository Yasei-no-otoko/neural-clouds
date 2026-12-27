// Render the canvas at exact frame times. Stream the pixels to FFmpeg without
// screenshots, intermediate files or wall-clock timing dependencies.
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { mkdir, rename } from 'node:fs/promises';
import { createServer } from 'node:http';
import { launchBrowser, renderPage } from './headless.mjs';
import { openingFile, tourFile } from './assets.mjs';
import { duration, shots } from '../site/flight.js';
import { serveSite } from './site.mjs';

const width = 2160,
  height = 3840,
  fps = 60,
  samples = 24;
const opening = process.argv[2] === '--opening';
if (process.argv.length > (opening ? 3 : 2)) throw Error('Usage: npm run tour [-- --opening]');
const frames = (opening ? shots[0].end : duration) * fps;
const output = 'data/exports/' + (opening ? openingFile : tourFile);
const partial = output.replace('.mp4', '.part.mp4');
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
    partial,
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
// Limit the lifetime of each WebGL context without interrupting the encoder.
// All samples in one output frame use the same camera and simulation time.
async function renderFrames({ width, height, fps, samples, start, end, token }) {
  const { canvas, renderer, flight } = window.study;
  const { pathAt, divider } = flight;
  canvas.width = width;
  canvas.height = height;
  const { gl, resize, draw } = renderer;
  if (gl.drawingBufferWidth !== width || gl.drawingBufferHeight !== height)
    throw Error('WebGL could not allocate a full-size canvas');
  resize(width, height);
  const pixels = new Uint8Array(width * height * 4);
  let pending;
  for (let i = start; i < end; i++) {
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
    // Mark the lighting boundary on the resolved frame only. The white
    // rule never enters the bloom pass or the next frame's history.
    if (split > 0 && split < 1) {
      const half = Math.round(width / 720);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(Math.round(width * split) - half, 0, 2 * half, height);
      gl.clearBufferfv(gl.COLOR, 0, [1, 1, 1, 1]);
      gl.disable(gl.SCISSOR_TEST);
    }
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    if (gl.isContextLost() || gl.getError()) throw Error('Readback failed at frame ' + i);
    // The Blob snapshots the pixels and keeps raw bytes out of the DevTools protocol.
    if (pending && !(await pending).ok) throw Error('Encoder stopped at frame ' + (i - 1));
    pending = fetch(token + '/' + i, { method: 'POST', body: new Blob([pixels]) });
  }
  if (!(await pending).ok) throw Error('Final frame failed');
}
try {
  const address = 'http://127.0.0.1:' + server.address().port;
  const batch = 5 * fps;
  for (let start = 0; start < frames; start += batch) {
    const browser = await launchBrowser(['--js-flags=--expose-gc']);
    try {
      const page = await renderPage(browser, address);
      const end = Math.min(start + batch, frames);
      await page.evaluate(renderFrames, { width, height, fps, samples, start, end, token });
      if (next !== end) throw Error('Frame count mismatch at ' + end);
    } finally {
      await browser.close();
    }
  }
  encoder.stdin.end();
  const [code] = await closed;
  if (code !== 0 || next !== frames) throw Error('Incomplete render');
  await rename(partial, output);
  console.log('Saved ' + output);
} finally {
  encoder.stdin.destroy();
  server.close();
}
