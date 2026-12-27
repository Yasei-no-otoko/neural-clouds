// Only these files from the offline work directory belong in the demo.
import { readFileSync } from 'node:fs';
import { shots } from '../site/flight.js';

export const sources = new Map([
  ['bake.txt', 'bake.py'],
  ['tracer.txt', 'cloud.cu'],
  ['train.txt', 'train.py'],
  ['reference.txt', 'reference.cuh'],
]);

export const grids = new Map([
  ['cloud.bin', 384 * 128 * 384],
  ['detail.bin', 96 ** 3],
  ['probes0.bin', 192 * 64 * 192 * 4],
  ['probes1.bin', 192 * 64 * 192 * 4],
  ['shape.bin', 192 * 64 * 192 * 4],
  ['slice.bin', 800 * 400 * 2],
]);
const comparison = JSON.parse(readFileSync(new URL('../site/process/comparison.json', import.meta.url)));
export const images = new Set([
  ...shots.map(({ image }) => image + '.webp'),
  'early.webp',
  'edge-old.webp',
  'edge.webp',
  'revised.webp',
  'single.webp',
  'high-sun.webp',
  'low-sun.webp',
  ...comparison.shots.flatMap(({ id }) =>
    ['live', 'full', 'hybrid'].map((mode) => id + '-' + mode + '.webp')
  ),
]);

export const tourFile = 'neural-clouds-2160x3840-60.mp4';
export const openingFile = 'neural-clouds-first-light-2160x3840-60.mp4';
export const projectFile = 'neural-clouds.zip';
export const assetsFile = 'neural-clouds-assets.zip';
