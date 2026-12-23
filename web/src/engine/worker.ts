/// <reference lib="webworker" />
import { PalaceEngine } from './engine';
import wasmUrl from './generated/palace.wasm?url';
import { respond, type Request } from './protocol';

const engine = PalaceEngine.create(fetch(wasmUrl));

async function fetchBytes(url: string): Promise<Uint8Array> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not load ${url} (${r.status})`);
  return new Uint8Array(await r.arrayBuffer());
}

// requests are answered strictly in order, so game state never interleaves
let queue: Promise<void> = Promise.resolve();
self.addEventListener('message', (e: MessageEvent<Request>) => {
  queue = queue.then(async () => {
    self.postMessage(await respond(engine, fetchBytes, e.data));
  });
});
