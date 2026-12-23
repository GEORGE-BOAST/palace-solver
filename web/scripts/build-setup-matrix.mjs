// Computes the data behind the Chart page (src/data/setup-matrix.json): for every pair of
// ranks, how much win chance it is worth to put one face-up and keep the other in hand.
// It runs the wasm engine in Node against the strategy tables in ../strategy.
//
//   node scripts/build-setup-matrix.mjs [--deals 1500] [--samples 150] [--players 2,3,4]
//
// Takes a few minutes per player count on one core. Re-run it after retraining the tables.
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const arg = (name, fallback) => {
  const i = process.argv.indexOf(name);
  return i > 0 ? process.argv[i + 1] : fallback;
};
const deals = Number(arg('--deals', '1500'));
const samples = Number(arg('--samples', '150'));
const playerCounts = arg('--players', '2,3,4').split(',').map(Number);
const BATCH = 25;
const NR = 13;

const wasm = fs.readFileSync(path.join(web, 'src/engine/generated/palace.wasm'));
const { instance } = await WebAssembly.instantiate(wasm, {});
const x = instance.exports;
const text = (len) =>
  new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.pal_out_ptr(), len));

const outFile = path.join(web, 'src/data/setup-matrix.json');
const out = fs.existsSync(outFile) ? JSON.parse(fs.readFileSync(outFile, 'utf8')) : { players: {} };

for (const players of playerCounts) {
  const bytes = fs.readFileSync(path.join(web, `../strategy/blueprint-${players}p.bin`));
  const p = x.pal_alloc(bytes.length);
  new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes);
  if (x.pal_load_table(players, p, bytes.length) === 0) throw new Error('bad strategy table');
  x.pal_free(p, bytes.length);

  const zero = () => Array.from({ length: NR }, () => Array.from({ length: NR }, () => 0));
  const acc = {
    sum: zero(),
    sq: zero(),
    n: zero(),
    held: Array(NR).fill(0),
    up: Array(NR).fill(0),
  };
  const t0 = Date.now();
  for (let done = 0; done < deals; done += BATCH) {
    const k = Math.min(BATCH, deals - done);
    const r = JSON.parse(text(x.pal_setup_matrix(players, k, samples, 7000 + done, players)));
    if (r.error) throw new Error(r.error);
    for (let a = 0; a < NR; a++) {
      acc.held[a] += r.held[a];
      acc.up[a] += r.up[a];
      for (let b = 0; b < NR; b++) {
        acc.sum[a][b] += r.sum[a][b];
        acc.sq[a][b] += r.sq[a][b];
        acc.n[a][b] += r.n[a][b];
      }
    }
    if ((done / BATCH) % 10 === 9) {
      console.log(
        `${players} players: ${done + k}/${deals} deals, ${((Date.now() - t0) / 1000).toFixed(0)}s`,
      );
    }
  }
  const round = (v) => Math.round(v * 100) / 100;
  const gain = zero();
  const se = zero();
  for (let a = 0; a < NR; a++) {
    for (let b = 0; b < NR; b++) {
      const n = acc.n[a][b];
      if (n === 0) continue;
      const mean = acc.sum[a][b] / n;
      gain[a][b] = round(mean);
      se[a][b] =
        n > 1 ? round(Math.sqrt(Math.max(0, acc.sq[a][b] / n - mean * mean) / (n - 1))) : 0;
    }
  }
  out.players[players] = {
    deals,
    samples,
    table: createHash('sha256').update(bytes).digest('hex').slice(0, 10),
    /** gain[x][y]: points of win chance gained by x face-up, y in hand, versus the reverse */
    gain,
    se,
    n: acc.n,
    held: acc.held,
    up: acc.up,
  };
  fs.writeFileSync(outFile, JSON.stringify(out) + '\n');
  console.log(`${players} players: done in ${((Date.now() - t0) / 1000).toFixed(0)}s`);
}
