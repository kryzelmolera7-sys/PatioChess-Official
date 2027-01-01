import http from 'node:http';

const PORT = Number(process.env.PORT || 3000);
const HOST = '0.0.0.0';

const PAYLOAD = JSON.stringify({
  status: 'ok',
  engine: 'PatioChess 12',
  net: 'gen4_1024t_16b.nnue',
  usage: 'Run `npm run uci` or `./src/patiochess` for UCI, or `node uci-toolkit.js` for diagnostics.'
});

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  if (req.method === 'GET' && (urlPath === '/' || urlPath === '/health')) {
    res.writeHead(200, {
      'Content-Type': 'application/json; charset=utf-8',
      'Content-Length': Buffer.byteLength(PAYLOAD)
    });
    res.end(PAYLOAD);
    return;
  }
  res.writeHead(404, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify({ error: 'Not found' }));
});

server.listen(PORT, HOST, () => {
  console.log(`PatioChess 12 health listener running on http://${HOST}:${PORT}`);
});
