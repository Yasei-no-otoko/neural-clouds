import assert from 'node:assert/strict';
import test from 'node:test';
import { divider, duration, pathAt, shotAt, shots } from '../site/flight.js';
import { basis, projectLight, sunlight } from '../site/renderer.js';

test('the portrait tour covers six shots at 60 fps without gaps', () => {
  const frames = shots.map(() => 0);
  for (let i = 0; i < duration * 60; i++) {
    const t = i / 60;
    const shot = shotAt(t);
    frames[shot]++;
    const pose = pathAt(t, 9 / 16);
    assert.ok([...pose.origin, ...basis(pose)].every(Number.isFinite));
    assert.ok(t >= shots[shot].start && t < shots[shot].end);
  }
  assert.deepEqual(frames, [300, 300, 300, 300, 240, 360]);
});

test('the opening tracks and pans left before cutting to the daylight passage', () => {
  const aspect = 9 / 16;
  const start = pathAt(0, aspect);
  const end = pathAt(299 / 60, aspect);
  assert.ok(end.origin[0] < start.origin[0] && end.yaw < start.yaw);
  assert.deepEqual(start.sun, end.sun);
  assert.equal(start.movingSun, false);
  assert.ok(start.sun[1] > 0 && start.sun[1] < sunlight[1][1]);
  for (const pose of [start, end]) {
    assert.equal(pose.dusk, 1);
    const [x, y] = projectLight(basis(pose), pose.sun, aspect);
    assert.ok(x > 0.4 && x < 0.5 && y > 0.46 && y < 0.5);
  }
  assert.deepEqual(projectLight(basis(end), [0, 0, -1], aspect), [-1, -1]);
  const passage = pathAt(5, aspect);
  assert.equal(passage.dusk, 0);
  assert.ok(pathAt(599 / 60, aspect).origin[2] - passage.origin[2] > 2000);
});

test('the lighting wipe runs right to left only in the third shot', () => {
  assert.equal(divider(9.99), 0);
  assert.equal(divider(10), 1);
  assert.equal(divider(11.15), 1);
  assert.ok(Math.abs(divider(12.475) - 0.5) < 1e-6);
  assert.equal(divider(13.8), 0);
  assert.equal(divider(15), 0);
});

test('sunset moves the light while holding the camera still', () => {
  const high = pathAt(20, 9 / 16),
    low = pathAt(23.99, 9 / 16);
  assert.deepEqual(high.origin, low.origin);
  assert.deepEqual(basis(high), basis(low));
  assert.equal(high.movingSun, true);
  assert.ok(high.sun[1] > low.sun[1]);
  assert.ok(high.warmth < low.warmth);
});
