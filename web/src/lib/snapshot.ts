import manifest from '../engine/generated/manifest.json';
import { queryClient } from './query';

/**
 * Study results simulated ahead of time by scripts/bake-study.mjs. A file belongs to one
 * exact strategy table (its name carries the table's hash), so results from an older
 * solver are never shown: without a matching file the page simply simulates from zero.
 */
export interface Snapshot {
  table: string;
  made?: string;
  faceup: {
    games: number;
    wins: number[];
    draws: number[];
    deals: number;
    avail: number[];
    chosen: number[];
  };
  spots: { games: number; freq: number[]; avail: number[] };
}

export function snapshot(players: number): Promise<Snapshot | null> {
  const rel = (manifest as { study?: Record<string, string> }).study?.[String(players)];
  if (!rel) return Promise.resolve(null);
  return queryClient
    .fetchQuery({
      queryKey: ['study-snapshot', rel],
      queryFn: async () => {
        const res = await fetch(new URL(rel, document.baseURI));
        if (!res.ok) throw new Error(`saved results: HTTP ${res.status}`);
        return (await res.json()) as Snapshot;
      },
      staleTime: Infinity,
      gcTime: Infinity,
    })
    .catch(() => null);
}
