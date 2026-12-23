import manifest from './generated/manifest.json';
import type { Api, Method, Request, Response } from './protocol';

type Pending = { resolve: (v: unknown) => void; reject: (e: Error) => void };

/** Promise-based access to the engine worker. One worker for the whole page. */
export class EngineClient {
  private readonly worker: Worker;
  private readonly pending = new Map<number, Pending>();
  private nextId = 1;

  constructor() {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    this.worker.addEventListener('message', (e: MessageEvent<Response>) => {
      const p = this.pending.get(e.data.id);
      if (!p) return;
      this.pending.delete(e.data.id);
      if (e.data.ok) p.resolve(e.data.result);
      else p.reject(new Error(e.data.error));
    });
    this.worker.addEventListener('error', (e) => {
      for (const p of this.pending.values()) p.reject(new Error(e.message || 'engine crashed'));
      this.pending.clear();
    });
  }

  call<M extends Method>(method: M, args: Api[M]['args']): Promise<Api[M]['result']> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject });
      this.worker.postMessage({ id, method, args } as Request);
    });
  }

  /** Fetch and load the strategy table for this player count (relative to the page). */
  loadTable(players: number): Promise<{ nodes: number }> {
    const rel = (manifest.tables as Record<string, string>)[String(players)];
    if (!rel) return Promise.reject(new Error(`no strategy table for ${players} players`));
    return this.call('loadTable', { players, url: new URL(rel, document.baseURI).href });
  }
}

/** Identifies the strategy table in use (its file name carries a content hash). */
export function tableId(players: number): string {
  return (manifest.tables as Record<string, string>)[String(players)] ?? '';
}

let shared: EngineClient | undefined;
export function engineClient(): EngineClient {
  shared ??= new EngineClient();
  return shared;
}

export function randomSeed(): number {
  const a = new Uint32Array(2);
  crypto.getRandomValues(a);
  // 53 random bits: exact as a JS number
  return (a[0]! & 0x1fffff) * 0x100000000 + a[1]!;
}
