import test from 'node:test';
import assert from 'node:assert/strict';
import { adaptiveQuality, high } from '../site/quality.js';

test('30 fps stays stable and a single fast interval does not force a resize', () => {
  const quality = adaptiveQuality(false);
  const initial = quality.current(false);
  for (const fps of [30, 30, 31, 29, 100, 30, 30]) quality.sample(false, fps);
  assert.deepEqual(quality.current(false), initial);
  quality.sample(false, 60);
  quality.sample(false, 60);
  assert(quality.current(false).limit > initial.limit);
});

test('sunset budget adapts independently and recovers after sustained headroom', () => {
  const quality = adaptiveQuality(false);
  const day = quality.current(false);
  quality.sample(true, 20);
  const slow = quality.current(true);
  assert(slow.limit < day.limit);
  assert.deepEqual(quality.current(false), day);
  for (let i = 0; i < 20; i++) quality.sample(true, 60);
  assert.equal(quality.current(true).step, high.step);
  assert.deepEqual(quality.current(false), day);
});

test('mobile and software paths stay within bounded memory', () => {
  const quality = adaptiveQuality(true, true);
  for (let i = 0; i < 50; i++) quality.sample(false, 5);
  assert.equal(quality.current(false).limit, 78000);
  for (let i = 0; i < 50; i++) quality.sample(false, 100);
  assert.equal(quality.current(false).samples, 1);
  assert(quality.current(false).limit < 3000000);
});
