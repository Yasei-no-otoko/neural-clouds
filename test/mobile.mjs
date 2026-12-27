// Drive browser touch events and read the actual camera sent to the shader.
// Instrument WebGL only in this test, leaving the app's state private.
import assert from 'node:assert/strict';

export async function checkMobile(browser, base) {
  const page = await browser.newPage({
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
    deviceScaleFactor: 2,
  });
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message));
  await page.addInitScript(() => {
    const gl = WebGL2RenderingContext.prototype;
    const uniforms = new WeakMap();
    const get = gl.getUniformLocation;
    gl.getUniformLocation = function (program, name) {
      const id = get.call(this, program, name);
      if (id) uniforms.set(id, name);
      return id;
    };
    window.view = {};
    for (const method of ['uniform3fv', 'uniformMatrix3fv']) {
      const send = gl[method];
      gl[method] = function (...args) {
        const name = uniforms.get(args[0]);
        if (name === 'camera' || name === 'origin') window.view[name] = [...args.at(-1)];
        return send.apply(this, args);
      };
    }
  });
  await page.goto(base + '/?t=2&paused');
  await page.waitForFunction(() => window.view.camera);
  const session = await page.context().newCDPSession(page);
  async function touch(type, ...points) {
    await session.send('Input.dispatchTouchEvent', {
      type,
      touchPoints: points.map(([x, y, id]) => ({ x, y, id })),
    });
    await page.evaluate(
      () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))
    );
  }
  const view = () => page.evaluate(() => window.view);
  const delta = (a, b) => a.map((value, i) => value - b[i]);
  const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
  const start = await view();
  await touch('touchStart', [100, 300, 1]);
  await touch('touchMove', [140, 345, 1]);
  const turned = await view();
  assert.notDeepEqual(turned.camera, start.camera);
  assert.deepEqual(turned.origin, start.origin);

  await touch('touchStart', [140, 345, 1], [260, 345, 2]);
  await touch('touchMove', [165, 370, 1], [285, 370, 2]);
  const panned = await view();
  assert.deepEqual(panned.camera, turned.camera);
  const pan = delta(panned.origin, turned.origin);
  const forward = panned.camera.slice(6);
  assert.ok(dot(pan, panned.camera.slice(0, 3)) < -10);
  assert.ok(dot(pan, panned.camera.slice(3, 6)) > 10);
  assert.ok(Math.abs(dot(pan, forward)) < 0.01);

  await touch('touchMove', [115, 370, 1], [335, 370, 2]);
  const closer = await view();
  assert.ok(dot(delta(closer.origin, panned.origin), forward) > 200);
  assert.deepEqual(closer.camera, panned.camera);
  await touch('touchMove', [165, 370, 1], [285, 370, 2]);
  const back = await view();
  assert.ok(Math.hypot(...delta(back.origin, panned.origin)) < 0.01);
  assert.equal(await page.evaluate(() => visualViewport.scale), 1);

  // Release the first contact while the second remains on the glass.
  await touch('touchEnd', [165, 370, 1]);
  assert.deepEqual(await view(), back);
  await touch('touchMove', [255, 380, 2]);
  const resumed = await view();
  assert.notDeepEqual(resumed.camera, back.camera);
  assert.deepEqual(resumed.origin, back.origin);
  await touch('touchEnd');
  await page.locator('#recenter').tap();
  await page.waitForFunction(
    (start) => JSON.stringify(window.view.camera) === JSON.stringify(start.camera),
    start
  );
  assert.deepEqual(await view(), start);
  await page.locator('#settings').tap();
  assert.ok(await page.locator('.touch-guide').isVisible());
  assert.deepEqual(errors, []);
  await page.close();
  console.log(
    'Verified touch rotation, camera-relative pan, forward and reverse pinch, handoff and reset.'
  );
}
