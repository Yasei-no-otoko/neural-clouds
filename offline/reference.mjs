// Use the exact live camera projection. Samples are accumulated by CUDA or HIP.
// Arguments are resolution width, 2048-path batches, and optional shot times.
import { mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { pathAt } from '../site/flight.js';
import { basis, sunlight } from '../site/renderer.js';
const generator = process.env.NEURAL_CLOUDS_GENERATOR ?? (process.platform === 'win32' ? 'data/bin/cloud-hip.exe' : 'data/bin/cloud');
const [width = 1152, batches = 2, ...times] = process.argv.slice(2).map(Number);
const height = Math.round((width * 9) / 16);
mkdirSync('data/reference', { recursive: true });
for (const t of times.length ? times : [14, 18.5, 23.8, 26.6]) {
  const p = pathAt(t, width / height);
  console.time('render ' + t);
  execFileSync(
    generator,
    [
      'render',
      'data/reference/' + t,
      width,
      height,
      batches,
      ...p.origin,
      ...basis(p),
      ...(p.sun ?? sunlight[p.dusk]),
    ].map(String),
    { stdio: 'inherit' }
  );
  console.timeEnd('render ' + t);
}
