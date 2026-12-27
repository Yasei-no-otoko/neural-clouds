import { createServer } from 'node:http';
import { serveSite } from './tools/site.mjs';

createServer(serveSite).listen(Number(process.env.PORT || 8836), '0.0.0.0');
