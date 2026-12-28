// Runs the Study page's simulations ahead of time and saves the totals, so the page opens
// with results instead of starting from zero.
//   node scripts/bake-study.mjs [players ...] [--games N] [--spots N] [--fresh-spots]
// --fresh-spots throws away the saved in-play spot counts first (needed after a change to
// how they are counted) and keeps the face-up results.
// Writes public/study/study-Np.<table hash>.json. The file name carries the hash of the
// strategy table it was made from: when the solver's table changes, the old file no
// longer matches, the page falls back to simulating live, and this script starts afresh
// (and deletes the outdated file). Running it again adds games to a file that matches.
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { PalaceEngine } from '../src/engine/engine.ts';

const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(web, 'public/study');
const args = process.argv.slice(2);
const option = (name, fallback) => {
  const i = args.indexOf(name);
  return i < 0 ? fallback : Number(args.splice(i, 2)[1]);
};
const freshSpots = args.includes('--fresh-spots');
if (freshSpots) args.splice(args.indexOf('--fresh-spots'), 1);
const gamesTarget = option('--games', 10_000); // per face-up set
const spotsTarget = option('--spots', 40_000); // self-play games
const playerCounts = args.length ? args.map(Number) : [2, 3, 4];

const add = (a, b) => (a ? a.map((v, i) => v + b[i]) : b);
const seed = () => Math.floor(Math.random() * 2 ** 53);

const engine = await PalaceEngine.create(
  fs.readFileSync(path.join(web, 'src/engine/generated/palace.wasm')),
);
fs.mkdirSync(out, { recursive: true });

for (const players of playerCounts) {
  const bytes = fs.readFileSync(path.join(web, `../strategy/blueprint-${players}p.bin`));
  const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 10);
  const name = `study-${players}p.${hash}.json`;
  const file = path.join(out, name);
  for (const f of fs.readdirSync(out)) {
    if (f.startsWith(`study-${players}p.`) && f !== name) {
      fs.rmSync(path.join(out, f));
      console.log(`removed ${f} (made from an older strategy table)`);
    }
  }
  engine.loadTable(players, new Uint8Array(bytes));
  const snap = fs.existsSync(file)
    ? JSON.parse(fs.readFileSync(file, 'utf8'))
    : {
        table: hash,
        faceup: { games: 0, deals: 0 },
        spots: { games: 0 },
      };
  if (freshSpots) snap.spots = { games: 0 };
  const write = () => {
    const round = (v) => v.map((x) => Math.round(x * 100) / 100);
    snap.spots.freq &&= round(snap.spots.freq);
    snap.faceup.chosen &&= round(snap.faceup.chosen);
    snap.made = new Date().toISOString().slice(0, 10);
    fs.writeFileSync(file, JSON.stringify(snap) + '\n');
  };
  const started = Date.now();
  const note = (what, done, target) =>
    console.log(
      `${players} players, ${what}: ${done.toLocaleString()} / ${target.toLocaleString()}  (${Math.round((Date.now() - started) / 1000)} s)`,
    );

  const f = snap.faceup;
  while (f.games < gamesTarget) {
    const games = Math.min(100, gamesTarget - f.games);
    const b = engine.faceupBatch(players, games, seed());
    f.games += b.games;
    f.wins = add(f.wins, b.wins);
    f.draws = add(f.draws, b.draws);
    const c = engine.choiceBatch(players, 20_000, seed());
    f.deals += c.deals;
    f.avail = add(f.avail, c.avail);
    f.chosen = add(f.chosen, c.chosen);
    if (f.games % 500 === 0 || f.games >= gamesTarget) {
      write();
      note('games per face-up set', f.games, gamesTarget);
    }
  }
  const s = snap.spots;
  while (s.games < spotsTarget) {
    const b = engine.spotBatch(players, Math.min(2000, spotsTarget - s.games), seed());
    s.games += b.games;
    s.freq = add(s.freq, b.freq);
    s.avail = add(s.avail, b.avail);
    if (s.games % 10_000 === 0 || s.games >= spotsTarget) {
      write();
      note('self-play games for spots', s.games, spotsTarget);
    }
  }
  console.log(`wrote public/study/${name}`);
}
