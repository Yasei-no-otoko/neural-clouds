// Static server for the flight and the offline tools. Expose only the runtime
// assets, four code listings and named exports outside the site directory.
import { createReadStream, existsSync, statSync } from 'node:fs';
import { extname } from 'node:path';
import { createGzip } from 'node:zlib';
import { assetsFile, grids, images, openingFile, projectFile, sources, tourFile } from './assets.mjs';

const root = new URL('../', import.meta.url);
const downloads = new Set([tourFile, openingFile, projectFile, assetsFile]);
// Keep previously shared links working where the original exports still exist.
for (const file of [...downloads]) downloads.add(file.replace(/^neural-clouds/, 'fast-clouds'));
const types = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css',
  '.js': 'text/javascript',
  '.svg': 'image/svg+xml',
  '.webp': 'image/webp',
  '.woff2': 'font/woff2',
  '.json': 'application/json',
  '.glsl': 'text/plain',
  '.bin': 'application/octet-stream',
  '.txt': 'text/plain',
  '.mp4': 'video/mp4',
  '.zip': 'application/zip',
};

function locate(path) {
  const name = path.slice(path.lastIndexOf('/') + 1);
  if (path.startsWith('/volumes/')) {
    if (!images.has(name) && !grids.has(name)) return;
    return new URL('data/volumes/' + name, root);
  }
  if (path.startsWith('/downloads/')) {
    if (!downloads.has(name)) return;
    return new URL('data/exports/' + name, root);
  }
  if (path === '/process/' + name && sources.has(name))
    return new URL('offline/' + sources.get(name), root);
  return new URL('site' + path, root);
}

// Byte ranges let a video player seek without downloading the full movie.
export function byteRange(header, size) {
  const match = /^bytes=(\d*)-(\d*)$/.exec(header);
  if (!match || (!match[1] && !match[2])) return null;
  const start = match[1] ? Number(match[1]) : Math.max(0, size - Number(match[2]));
  const end = !match[1] || !match[2] ? size - 1 : Math.min(size - 1, Number(match[2]));
  return start <= end ? { start, end } : null;
}

export function serveSite(req, res) {
  try {
    let path = req.url.split('?')[0];
    const archive = path.startsWith('/volumes/') && path.endsWith('.bin.gz');
    if (archive) path = path.slice(0, -3);
    if (path === '/process' || path === '/compare')
      return res.writeHead(301, { Location: path + '/' + req.url.slice(path.length) }).end();
    if (path.endsWith('/')) path += 'index.html';
    const ext = extname(path);
    if (!['GET', 'HEAD'].includes(req.method) || !/^\/[\w/-]+\.[\w]+$/.test(path) || !types[ext])
      throw Error();
    const file = locate(path);
    if (!file) throw Error();
    const gzip =
      archive ||
      (ext === '.bin' &&
        /\bgzip\b(?!\s*;\s*q=0(?:\.0*)?\s*(?:,|$))/i.test(req.headers['accept-encoding'] || ''));
    const compressed = new URL(file.href + '.gz');
    const useSidecar =
      gzip && existsSync(compressed) && statSync(compressed).mtimeMs >= statSync(file).mtimeMs;
    const source = useSidecar ? compressed : file;
    const { size, mtimeMs } = statSync(source);
    const tag = '"' + size + '-' + mtimeMs + (gzip ? '-gz' : '') + '"';
    res.setHeader('Content-Type', archive ? 'application/gzip' : types[ext]);
    res.setHeader('Cache-Control', 'no-cache');
    if (ext === '.bin') res.setHeader('Vary', 'Accept-Encoding');
    res.setHeader('ETag', tag);
    if (tag === req.headers['if-none-match']) return res.writeHead(304).end();
    let range;
    if (path.startsWith('/downloads/')) {
      res.setHeader('Accept-Ranges', 'bytes');
      if (req.headers.range) {
        range = byteRange(req.headers.range, size);
        if (!range) return res.writeHead(416, { 'Content-Range': 'bytes */' + size }).end();
        res.statusCode = 206;
        res.setHeader('Content-Range', 'bytes ' + range.start + '-' + range.end + '/' + size);
      }
    }
    if (gzip && !archive) res.setHeader('Content-Encoding', 'gzip');
    const encode = gzip && !useSidecar;
    if (!encode) res.setHeader('Content-Length', range ? range.end - range.start + 1 : size);
    if (req.method === 'HEAD') return res.end();
    const input = createReadStream(source, range).on('error', () => res.destroy());
    res.on('close', () => input.destroy());
    if (encode) input.pipe(createGzip({ level: 4 })).pipe(res);
    else input.pipe(res);
  } catch {
    res.writeHead(404).end('Not found');
  }
}
