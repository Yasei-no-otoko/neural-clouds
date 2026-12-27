// Static files only. Keep training data, source footage and .git outside the web root.
import { createServer } from 'node:http';
import { createReadStream, statSync } from 'node:fs';
import { extname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('./site/', import.meta.url));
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
};
createServer((req, res) => {
  try {
    let path = req.url.split('?')[0];
    if (path === '/process') return res.writeHead(301, { Location: '/process/' }).end();
    if (path.endsWith('/')) path += 'index.html';
    const ext = extname(path);
    if (!['GET', 'HEAD'].includes(req.method) || !/^\/[\w/-]+\.[\w]+$/.test(path) || !types[ext])
      throw Error();
    const gzip = ext === '.bin' && /\bgzip\b/.test(req.headers['accept-encoding'] || '');
    const file = root + path.substring(1) + (gzip ? '.gz' : '');
    const stats = statSync(file);
    const tag = '"' + stats.size + '-' + stats.mtimeMs + '"';
    res.setHeader('Content-Type', types[ext]);
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Vary', 'Accept-Encoding');
    res.setHeader('ETag', tag);
    if (tag === req.headers['if-none-match']) return res.writeHead(304).end();
    if (gzip) res.setHeader('Content-Encoding', 'gzip');
    res.setHeader('Content-Length', stats.size);
    if (req.method === 'HEAD') return res.end();
    createReadStream(file)
      .on('error', () => res.destroy())
      .pipe(res);
  } catch {
    res.writeHead(404).end('Not found');
  }
}).listen(Number(process.env.PORT || 8836), '0.0.0.0');
