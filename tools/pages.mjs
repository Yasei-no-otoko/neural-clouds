// Build a fresh static site. Publish tracked client files, the four source
// listings and the runtime assets only. The working directory also holds
// training records and private exports.
import { execFileSync } from 'node:child_process';
import { copyFileSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { gzipSync } from 'node:zlib';
import { grids, images, sources } from './assets.mjs';

const out = mkdtempSync('data/pages-');
function copy(file, path, size) {
  const info = lstatSync(file);
  if (!info.isFile() || !info.size || (size && size !== info.size)) throw Error('Invalid file: ' + file);
  const target = join(out, path);
  mkdirSync(dirname(target), { recursive: true });
  copyFileSync(file, target);
  return target;
}

const files = execFileSync('git', ['ls-files', '-z', '--', 'site/'], { encoding: 'utf8' });
for (const file of files.split('\0').filter(Boolean)) {
  if (!/\.(html|css|js|glsl|svg|woff2|txt|json)$/.test(file))
    throw Error('Unexpected client file: ' + file);
  copy(file, relative('site', file));
}
for (const [name, file] of sources) copy('offline/' + file, 'process/' + name);
for (const name of images) copy('data/volumes/' + name, 'volumes/' + name);
for (const [name, bytes] of grids) {
  const target = copy('data/volumes/' + name, 'volumes/' + name, bytes);
  if (name !== 'slice.bin') writeFileSync(target + '.gz', gzipSync(readFileSync(target), { level: 9 }));
}
copy('LICENSE', 'LICENSE.txt');
console.log(out);
