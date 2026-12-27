import assert from 'node:assert/strict';
import test from 'node:test';
import { divider, duration, pathAt, shotAt, shots } from '../site/flight.js';
import { basis } from '../site/renderer.js';

test('the portrait tour covers five shots at 60 fps without gaps', () => {
  const frames = shots.map(() => 0);
  for (let i = 0; i < duration * 60; i++) {
    const t = i / 60;
    const shot = shotAt(t);
    frames[shot]++;
    const pose = pathAt(t, 9 / 16);
    assert.ok([...pose.origin, ...basis(pose)].every(Number.isFinite));
    assert.ok(t >= shots[shot].start && t < shots[shot].end);
  }
  assert.deepEqual(frames, [600, 300, 300, 240, 360]);
});

test('the lighting wipe runs right to left only in the second shot', () => {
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
  assert.ok(high.sun[1] > low.sun[1]);
  assert.ok(high.warmth < low.warmth);
});
