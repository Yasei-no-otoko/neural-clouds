import { chromium } from 'playwright';

// The graphics tools share the same WebGL setup. CHROME may point to a
// system browser with hardware acceleration enabled.
export function launchBrowser(args = []) {
  const gpu = ['--enable-gpu', '--ignore-gpu-blocklist'];
  if (process.platform === 'linux')
    gpu.push('--use-gl=angle', '--use-angle=gl-egl', '--ozone-platform=headless');
  return chromium.launch({ executablePath: process.env.CHROME, args: [...gpu, ...args] });
}

export async function renderPage(browser, address, reference = false) {
  const page = await browser.newPage();
  // A source document supplies the real server origin and base path without
  // starting the interactive app or allocating a second WebGL context.
  await page.goto(new URL('/renderer.js', address).href);
  await page.evaluate(async (reference) => {
    const canvas = document.createElement('canvas');
    const { createRenderer } = await import('./renderer.js');
    const renderer = await createRenderer(canvas, reference);
    window.study = { canvas, renderer, flight: await import('./flight.js') };
  }, reference);
  return page;
}
