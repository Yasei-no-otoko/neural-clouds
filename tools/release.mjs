// Bundle the tracked source and a specific set of demo assets. Never walk data/
// recursively because it also contains training records, renders and scratch files.
import { execFileSync } from 'node:child_process';
import { copyFileSync, lstatSync, mkdirSync, mkdtempSync, renameSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { assetsFile, grids, images, projectFile } from './assets.mjs';

const exportsDir = resolve('data/exports');
mkdirSync(exportsDir, { recursive: true });
const work = mkdtempSync(join(exportsDir, '.release-'));
const project = join(work, 'neural-clouds');
const data = join(project, 'data');
const volumes = join(data, 'volumes');

function copy(file, dest, expected) {
  const info = lstatSync(file);
  if (!info.isFile() || !info.size || (expected && info.size !== expected))
    throw Error('Invalid release input: ' + file);
  mkdirSync(dirname(dest), { recursive: true });
  copyFileSync(file, dest);
}

function archive(name, cwd, entries) {
  const target = join(work, name);
  execFileSync('zip', ['-qXr9', target, ...entries], { cwd });
  execFileSync('unzip', ['-tq', target]);
}

try {
  const files = execFileSync('git', ['ls-files', '-z'], { encoding: 'utf8' })
    .split('\0')
    .filter(Boolean);
  for (const path of files) copy(path, join(project, path));
  for (const [file, size] of grids) copy(join('data/volumes', file), join(volumes, file), size);
  const photos = [...images].map((file) => join(volumes, file));
  for (const file of images) copy(join('data/volumes', file), join(volumes, file));

  // Strip location metadata on the staged copies, then check every image.
  execFileSync('exiftool', [
    '-P',
    '-overwrite_original',
    '-gps:all=',
    '-xmp:geotag=',
    '-xmp:gps*=',
    ...photos,
  ]);
  const tags = execFileSync('exiftool', [
    '-q',
    '-q',
    '-ee',
    '-a',
    '-G1',
    '-s',
    '-*gps*',
    '-*location*',
    ...photos,
    join(project, 'site/assets/mark.svg'),
  ]);
  if (tags.length) throw Error('Found location metadata in release assets');

  archive(projectFile, work, ['neural-clouds']);
  copy('LICENSE', join(data, 'LICENSE'));
  archive(assetsFile, data, ['volumes', 'LICENSE']);
  for (const name of [projectFile, assetsFile]) {
    renameSync(join(work, name), join(exportsDir, name));
    console.log('Saved data/exports/' + name);
  }
} finally {
  rmSync(work, { recursive: true, force: true });
}
