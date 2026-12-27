// Run with Playwright installed and serve.mjs running. The first argument is
// the site address. The optional second argument selects stills, validate, compare or benchmark.
const { chromium } = require('playwright');
const fs = require('node:fs');
const address = process.argv[2];
const job = process.argv[3] || 'stills';
if (!address) throw Error('Specify a base URL for the running server.');
async function capture(page, file, time, split = 0, w = 1600, h = 904) {
  const data = await page.evaluate(
    ({ w, h, time, split }) => {
      const { canvas, renderer, flight } = window.study;
      canvas.width = w;
      canvas.height = h;
      renderer.resize(w, h);
      for (let i = 0; i < 40; i++) {
        renderer.draw(flight.pathAt(time, w / h), {
          step: 0.38,
          still: true,
          reset: i === 0,
          time,
          split,
        });
      }
      return canvas.toDataURL('image/webp', 0.947);
    },
    { w, h, time, split }
  );
  if (!data.startsWith('data:image/webp')) throw Error('WebP encoding unavailable');
  fs.writeFileSync('data/volumes/' + file + '.webp', Buffer.from(data.split(',')[1], 'base64'));
}
async function benchmark() {
  const { canvas, renderer, flight } = window.study;
  const { gl, draw } = renderer;
  const ext = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  if (!ext) throw Error('No WebGL GPU timers available');
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const gpu = debug && gl.getParameter(debug.UNMASKED_RENDERER_WEBGL);
  const w = 1280,
    h = 720,
    time = 12.5,
    step = 0.53;
  canvas.width = w;
  canvas.height = h;
  renderer.resize(w, h);
  const pose = flight.pathAt(time, w / h);
  const frame = (split, reset) => draw(pose, { time, step, split, reset });
  const wait = () => new Promise((r) => setTimeout(r, 8));
  for (let i = 0; i < 1200; i++) frame(i % 2, false);
  gl.finish();
  await wait();
  const measurements = [[], []];
  const samples = 80,
    frames = 50;
  for (let j = 0; j < samples; j++) {
    for (let i = 0; i < 2; i++) {
      const split = (j + i) % 2;
      gl.getParameter(ext.GPU_DISJOINT_EXT);
      const query = gl.createQuery();
      for (let k = 0; k < 5; k++) frame(split, k === 0);
      gl.beginQuery(ext.TIME_ELAPSED_EXT, query);
      for (let k = 0; k < frames; k++) frame(split, false);
      gl.endQuery(ext.TIME_ELAPSED_EXT);
      gl.flush();
      do {
        await wait();
      } while (!gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE));
      if (gl.getParameter(ext.GPU_DISJOINT_EXT)) throw Error('Disjoint GPU timer');
      const ns = gl.getQueryParameter(query, gl.QUERY_RESULT);
      measurements[split].push(ns / 1e6 / frames);
      gl.deleteQuery(query);
    }
  }
  function median(t) {
    const s = t.slice().sort((a, b) => a - b);
    return (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
  }
  const [neural, direct] = measurements.map(median);
  // Time a moving sun separately. Each query includes both shadow maps,
  // filtering, ray marching and resolve. Use a distinct light every frame.
  async function sunset(w, h) {
    canvas.width = w;
    canvas.height = h;
    renderer.resize(w, h);
    const render = (t) => draw(flight.pathAt(t, w / h), { time: t, step, split: 0 });
    for (let k = 0; k < 30; k++) render(20 + k / 30);
    const measurementMs = [];
    gl.getParameter(ext.GPU_DISJOINT_EXT);
    for (let i = 0; i < 360; i += 10) {
      const queries = [];
      for (let j = 0; j < 10; j++) {
        const query = gl.createQuery();
        queries.push(query);
        gl.beginQuery(ext.TIME_ELAPSED_EXT, query);
        render(20 + ((i + j) % 120) / 30);
        gl.endQuery(ext.TIME_ELAPSED_EXT);
      }
      gl.flush();
      do {
        await wait();
      } while (!gl.getQueryParameter(queries.at(-1), gl.QUERY_RESULT_AVAILABLE));
      if (gl.getParameter(ext.GPU_DISJOINT_EXT)) throw Error('Disjoint GPU timer');
      for (const query of queries) {
        measurementMs.push(gl.getQueryParameter(query, gl.QUERY_RESULT) / 1e6);
        gl.deleteQuery(query);
      }
    }
    if (gl.getError()) throw Error('WebGL error during sunset');
    return {
      w,
      h,
      step,
      sweeps: 3,
      median: median(measurementMs),
      p95: measurementMs.slice().sort((a, b) => a - b)[Math.ceil(0.95 * measurementMs.length) - 1],
      measurementMs,
    };
  }
  return {
    gpu,
    browser: navigator.userAgent.match(/Chrome\/[\d.]+/)[0],
    w,
    h,
    time,
    step,
    samples,
    frames,
    neural,
    direct,
    overhead: 100 * (neural / direct - 1),
    measurementMs: { neural: measurements[0], direct: measurements[1] },
    sunset: [await sunset(1920, 1080), await sunset(3840, 2160)],
  };
}
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: [
      '--enable-gpu',
      '--ignore-gpu-blocklist',
      '--use-gl=angle',
      '--use-angle=gl-egl',
      '--ozone-platform=headless',
    ],
  });
  try {
    const page = await browser.newPage();
    await page.goto(new URL('/network.glsl', address).href);
    await page.evaluate(async (offline) => {
      const canvas = document.createElement('canvas');
      const renderer = await (await import('./renderer.js')).createRenderer(canvas, offline);
      window.study = { canvas, renderer, flight: await import('./flight.js') };
    }, job === 'compare');
    if (job === 'compare') {
      const times = process.argv.slice(4).map(Number);
      await require('./compare.cjs')(page, times.length ? times : [14, 18.5, 23.8, 26.6]);
    } else if (job === 'stills') {
      await capture(page, 'passage', 0, 0, 1760, 1000);
      await capture(page, 'scatter', 12.5);
      await capture(page, 'single', 12.5, 1);
      await capture(page, 'water', 18, 0, 832, 468);
      await capture(page, 'silver', 22.95, 0, 832, 468);
      await capture(page, 'high-sun', 20, 0, 1120, 700);
      await capture(page, 'low-sun', 23.9, 0, 1120, 700);
      await capture(page, 'crest', 29);
    } else if (job === 'validate') {
      await require('./validate.cjs')(page);
    } else if (job === 'benchmark') {
      const timings = await page.evaluate(benchmark);
      fs.writeFileSync('site/process/benchmark.json', JSON.stringify(timings, null, 2) + '\n');
      console.log(timings);
    } else throw Error('Unknown job');
  } finally {
    await browser.close();
  }
})();
