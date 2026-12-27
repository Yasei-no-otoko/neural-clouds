import { existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { serveSite } from './tools/site.mjs';

if (!existsSync(new URL('./data/volumes/cloud.bin', import.meta.url))) {
  console.warn('Cloud volumes missing. Extract neural-clouds-assets.zip into data/ or run make volumes.');
}
const server = createServer(serveSite);
server.listen(Number(process.env.PORT || 8836), '0.0.0.0', () => {
  console.log('Neural Clouds is listening on port ' + server.address().port);
});
