// Builds the wasm engine and copies it and the strategy tables into the app.
//   src/engine/generated/palace.wasm      (imported by the worker, hashed by Vite)
//   public/strategy/blueprint-Np.<hash>.bin (content-hashed so they can be cached forever)
//   src/engine/generated/manifest.json     (which table file, and which saved Study results,
//                                           belong to which player count)
// Set SKIP_WASM_BUILD=1 to reuse an existing palace.wasm (for machines without Rust).
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const repo = path.resolve(web, '..');
const generated = path.join(web, 'src/engine/generated');
const publicStrategy = path.join(web, 'public/strategy');
fs.mkdirSync(generated, { recursive: true });

const wasmOut = path.join(generated, 'palace.wasm');
if (process.env.SKIP_WASM_BUILD === '1' && fs.existsSync(wasmOut)) {
  console.log('prepare-assets: reusing existing palace.wasm');
} else {
  const home = path.join(os.homedir(), '.cargo/bin');
  const env = { ...process.env, PATH: `${process.env.PATH}${path.delimiter}${home}` };
  try {
    execFileSync('cargo', ['build', '--release', '--target', 'wasm32-unknown-unknown'], {
      cwd: path.join(repo, 'wasm'),
      env,
      stdio: ['ignore', 'inherit', 'inherit'],
    });
  } catch (e) {
    console.error(
      '\nprepare-assets: building the wasm engine failed. Install Rust and run\n' +
        '  rustup target add wasm32-unknown-unknown\n',
    );
    throw e;
  }
  fs.copyFileSync(
    path.join(repo, 'wasm/target/wasm32-unknown-unknown/release/palace_wasm.wasm'),
    wasmOut,
  );
}

fs.rmSync(publicStrategy, { recursive: true, force: true });
fs.mkdirSync(publicStrategy, { recursive: true });
const tables = {};
const study = {};
for (const n of [2, 3, 4]) {
  const src = path.join(repo, `strategy/blueprint-${n}p.bin`);
  const bytes = fs.readFileSync(src);
  const hash = createHash('sha256').update(bytes).digest('hex').slice(0, 10);
  const name = `blueprint-${n}p.${hash}.bin`;
  fs.writeFileSync(path.join(publicStrategy, name), bytes);
  tables[n] = `strategy/${name}`;
  // saved Study results made from exactly this table (see scripts/bake-study.mjs)
  const saved = `study/study-${n}p.${hash}.json`;
  if (fs.existsSync(path.join(web, 'public', saved))) study[n] = saved;
}
fs.writeFileSync(
  path.join(generated, 'manifest.json'),
  JSON.stringify({ tables, study }, null, 2) + '\n',
);
console.log(
  `prepare-assets: palace.wasm (${(fs.statSync(wasmOut).size / 1024).toFixed(0)} kB) and ${Object.keys(tables).length} strategy tables ready`,
);
