// Durations in seconds. Each shot has its own camera path in the same volume.
export const shots = [
  { name: 'Cloud passage', start: 0, end: 10, image: 'passage' },
  { name: 'Light scattering', start: 10, end: 15, image: 'scatter' },
  { name: 'Open water', start: 15, end: 20, image: 'water' },
  { name: 'Silver lining', start: 20, end: 24, image: 'silver' },
  { name: 'Last light', start: 24, end: 30, image: 'crest' },
];
export const duration = shots.at(-1).end;
export const clamp = (v, l = 0, h = 1) => Math.min(h, Math.max(l, v));
export const shotAt = (t) =>
  Math.max(
    0,
    shots.findLastIndex((s) => s.start <= t)
  );
const smooth = (t) => t * t * (3 - 2 * t);
const mix = (a, b, t) => a + (b - a) * t;
export function divider(t) {
  if (t < 10 || t >= 15) return 0;
  return 1 - smooth(clamp((t - 11.15) / 2.65));
}
export function pathAt(t, aspect) {
  const i = shotAt(t),
    shot = shots[i];
  const u = (t - shot.start) / (shot.end - shot.start);
  const phone = 1 - smooth(clamp((aspect - 0.55) / 0.82));
  let x, y, z, yaw, pitch, fov;
  if (i === 0) {
    // Veer away from the lit tower, then thread the gap between banks.
    const arc = 1 - (1 - u) ** 1.83;
    x = mix(4980, 4060, arc);
    y = 1630 + u * 120 - 97 * Math.sin(u * Math.PI);
    z = 80 + u * (3510 + 1260 * u);
    yaw = mix(12 + 6 * phone, -1, smooth(clamp(1.33 * u)));
    pitch = 4.8 + 1.4 * phone + 0.8 * Math.sin(5 * u);
    fov = 52 + 3 * u;
  } else if (i === 1) {
    x = mix(4460, 4930, u);
    y = 1810 + 100 * u;
    z = 1070 + 410 * u;
    yaw = mix(23, 20, u);
    pitch = 6;
    fov = 56;
  } else if (i === 2) {
    x = mix(5200, 3980, u);
    y = 2580 + 200 * u;
    z = mix(10460, 10980, u);
    yaw = -63 + 3 * u;
    pitch = -28 + 19 * u;
    fov = 55;
  } else if (i === 3) {
    x = mix(6610, 5700, u);
    y = 1340 + 120 * u;
    z = 180 + 540 * u;
    yaw = 6 + 4 * u;
    pitch = 7;
    fov = 55;
  } else {
    x = 6160 - 408 * u;
    y = 2490 + 1170 * u;
    z = 3590 + 438 * u;
    yaw = 9;
    pitch = 14 - 9 * u;
    fov = 55;
  }
  return { origin: [x, y, z], yaw, pitch, fov: fov + phone * 15, dusk: i >= 3 ? 1 : 0 };
}
