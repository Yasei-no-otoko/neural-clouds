// Color the CUDA light integrals with the flight's actual sky, water, haze,
// tone curve and finish shader. Read display bytes before lossless encoding.
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';
const w = 1152,
  h = 648;
const dir = 'data/reference/';
const files = [];
function encode(pixels, name) {
  const target = dir + name + '.webp';
  execFileSync(
    'ffmpeg',
    [
      '-v',
      'error',
      '-y',
      '-f',
      'rawvideo',
      '-video_size',
      w + 'x' + h,
      '-pixel_format',
      'rgba',
      '-i',
      'pipe:0',
      '-vf',
      'vflip',
      '-frames:v',
      '1',
      '-c:v',
      'libwebp',
      '-lossless',
      '1',
      '-compression_level',
      '5',
      target,
    ],
    { input: pixels }
  );
  files.push(target);
}
function measure(a, b, field, depth, range = [0, 30000]) {
  const hist = new Uint32Array(256);
  let n = 0,
    abs = 0,
    bias = 0,
    squared = 0;
  for (let i = 0; i < w * h; i++) {
    const alpha = field[4 * i + 3],
      d = depth[4 * i + 3] / alpha;
    if (alpha < 0.5 || d < range[0] || d >= range[1]) continue;
    for (let k = 4 * i; k < 4 * i + 3; k++) {
      const v = a[k] - b[k];
      hist[Math.abs(v)]++;
      n++;
      abs += Math.abs(v);
      bias += v;
      squared += v * v;
    }
  }
  if (!n) return null;
  let p95 = 0,
    s = 0;
  while (s + hist[p95] < n * 0.95) s += hist[p95++];
  return { pixels: n / 3, mae: abs / n, bias: bias / n, rmse: Math.sqrt(squared / n), p95 };
}
export default async function compare(page, times) {
  const results = { width: w, height: h, shots: [] };
  for (const time of times) {
    const read = (suffix) => {
      const bytes = fs.readFileSync(dir + time + suffix + '.bin');
      if (bytes.length !== w * h * 16) throw Error('Unexpected reference size');
      return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    };
    const light = read(''),
      moments = read('-extra');
    for (const [key, values] of [
      ['light', light],
      ['moments', moments],
    ]) {
      const url = '__study/' + time + '/' + key;
      await page.route('**/' + url, (route) =>
        route.fulfill({
          contentType: 'application/octet-stream',
          body: Buffer.from(values.buffer, values.byteOffset, values.byteLength),
        })
      );
      await page.evaluate(
        async ({ url, w, h, key }) => {
          const { gl } = window.study.renderer;
          const pixels = new Float32Array(await (await fetch(url)).arrayBuffer());
          gl.activeTexture(key === 'light' ? gl.TEXTURE11 : gl.TEXTURE12);
          gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, pixels);
        },
        { url, w, h, key }
      );
    }
    const modes = [];
    for (let reference = 0; reference < 4; reference++) {
      const data = await page.evaluate(
        ({ time, reference, w, h }) => {
          const { canvas, renderer, flight } = window.study;
          const { gl } = renderer;
          if (canvas.width !== w || canvas.height !== h) {
            canvas.width = w;
            canvas.height = h;
            renderer.resize(w, h);
          }
          const pose = flight.pathAt(time, w / h);
          for (let i = 0; i < 40; i++)
            renderer.draw(pose, {
              time,
              reference,
              reset: i === 0,
              resolve: i === 39,
              still: true,
              step: 0.38,
            });
          const bytes = new Uint8Array(w * h * 4);
          gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
          if (gl.getError()) throw Error('Readback failed');
          let raw = '';
          for (let i = 0; i < bytes.length; i += 32768)
            raw += String.fromCharCode(...bytes.subarray(i, i + 32768));
          return btoa(raw);
        },
        { time, reference, w, h }
      );
      modes.push(Buffer.from(data, 'base64'));
    }
    const [live, full, hybrid, half] = modes;
    const id = 'shot-' + Math.round(10 * time);
    for (const [k, v] of Object.entries({ live, full, hybrid })) encode(v, id + '-' + k);
    const shot = {
      id,
      time,
      full: measure(live, full, light, moments),
      hybrid: measure(live, hybrid, light, moments),
      first: measure(hybrid, full, light, moments),
      noise: measure(half, full, light, moments),
      near: measure(live, full, light, moments, [0, 8000]),
      farHybrid: measure(live, hybrid, light, moments, [8000, 30000]),
      far: measure(live, full, light, moments, [8000, 30000]),
    };
    console.log(time, shot.full, shot.hybrid, shot.noise);
    results.shots.push(shot);
  }
  execFileSync('exiftool', [
    '-P',
    '-overwrite_original',
    '-gps:all=',
    '-xmp:geotag=',
    '-xmp:gps*=',
    ...files,
  ]);
  if (
    execFileSync('exiftool', ['-q', '-q', '-ee', '-a', '-G1', '-s', '-*gps*', '-*location*', ...files])
      .length
  )
    throw Error('Location metadata');
  for (const f of files) fs.copyFileSync(f, f.replace(dir, 'data/volumes/'));
  fs.writeFileSync(dir + 'measurements.json', JSON.stringify(results, null, 2) + '\n');
  if (times.length === 4) fs.copyFileSync(dir + 'measurements.json', 'site/process/comparison.json');
}
