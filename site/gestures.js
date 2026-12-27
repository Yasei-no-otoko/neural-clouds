import { basis } from './renderer.js';

// A two-finger gesture has independent translation and scale. Measure both
// from the same starting positions so event order cannot accumulate drift.
export function contactFrame(contacts) {
  const [a, b] = contacts.values();
  if (!a || contacts.size > 2) return null;
  if (!b) return { x: a.x, y: a.y, span: 0 };
  return {
    x: (a.x + b.x) / 2,
    y: (a.y + b.y) / 2,
    span: Math.max(24, Math.hypot(b.x - a.x, b.y - a.y)),
  };
}

export function translateCamera(pose, start, current, height) {
  const axes = basis(pose);
  // The forward column includes the focal length. Pan against a plane
  // 1.8 km away, with the movement following the rotated camera axes.
  const focal = Math.hypot(axes[6], axes[7], axes[8]);
  const distance = 1800;
  const right = ((start.x - current.x) * distance) / height;
  const up = ((current.y - start.y) * distance) / height;
  // A pinch and its inverse travel the same distance in opposite directions.
  const forward = distance * Math.log(current.span / start.span);
  return [0, 1, 2].map((i) => (right * axes[i] + up * axes[i + 3] + forward * axes[i + 6]) / focal);
}
