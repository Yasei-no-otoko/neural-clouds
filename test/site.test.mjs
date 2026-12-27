import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { byteRange, serveSite } from '../tools/site.mjs';
import { sources } from '../tools/assets.mjs';

test('video seeking handles open, clipped and suffix ranges', () => {
  assert.deepEqual(byteRange('bytes=2-6', 10), { start: 2, end: 6 });
  assert.deepEqual(byteRange('bytes=8-', 10), { start: 8, end: 9 });
  assert.deepEqual(byteRange('bytes=1-50', 10), { start: 1, end: 9 });
  assert.deepEqual(byteRange('bytes=-3', 10), { start: 7, end: 9 });
  for (const request of ['bytes=10-', 'bytes=8-1', 'bytes=-', 'bytes=-0', 'bytes=1-3,5-6'])
    assert.equal(byteRange(request, 10), null);
});

test('the site serves all code listings without exposing the work directory', async (t) => {
  const server = createServer(serveSite).listen(0, '0.0.0.0');
  await once(server, 'listening');
  t.after(() => server.close());
  const base = 'http://127.0.0.1:' + server.address().port;
  const head = (path) => fetch(base + path, { method: 'HEAD' });
  for (const path of ['/', '/process/', '/compare/', '/shaders/cloud.glsl', '/shaders/network.glsl'])
    assert.equal((await head(path)).status, 200, path);
  const compare = await head('/compare?t=14');
  assert.equal(compare.url, base + '/compare/?t=14');
  for (const file of sources.keys()) {
    const res = await head('/process/' + file);
    assert.equal(res.status, 200, file);
    assert.equal(res.headers.get('content-type'), 'text/plain');
  }
  for (const path of [
    '/data/depth.bin',
    '/offline/cloud.cu',
    '/volumes/secret.bin',
    '/downloads/other.zip',
    '/.git/config',
    '/package.json',
    '/references/movie.mp4',
  ])
    assert.equal((await head(path)).status, 404, path);
});
