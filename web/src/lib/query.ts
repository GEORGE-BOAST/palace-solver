import { QueryClient, queryOptions } from '@tanstack/react-query';
import { engineClient } from '../engine/client';

export const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
});

/** Downloads the strategy table for a player count into the engine (once per visit). */
export const tableQuery = (players: number) =>
  queryOptions({
    queryKey: ['strategy-table', players],
    queryFn: () => engineClient().loadTable(players),
    staleTime: Infinity,
    gcTime: Infinity,
  });
