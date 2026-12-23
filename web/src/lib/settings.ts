import { useSyncExternalStore } from 'react';
import type { PolicyId } from '../engine/types';

export type Pace = 'slow' | 'normal' | 'fast' | 'instant';
export const PACE_MS: Record<Pace, number> = { slow: 1300, normal: 700, fast: 250, instant: 0 };
/** Watch-mode delay between moves for each speed step. */
export const WATCH_DELAYS = [1600, 900, 450, 150, 0];

export interface Settings {
  players: number;
  opponent: Extract<PolicyId, 'search' | 'table' | 'casual'>;
  /** rollouts per move when grading (the terminal trainer's default is 600) */
  gradeSamples: number;
  pace: Pace;
  watchPlayers: number;
  watchPolicies: PolicyId[];
  watchSpeed: number;
  watchAuto: boolean;
}

const DEFAULTS: Settings = {
  players: 2,
  opponent: 'search',
  gradeSamples: 600,
  pace: 'normal',
  watchPlayers: 2,
  watchPolicies: ['search', 'casual', 'table', 'lowest'],
  watchSpeed: 2,
  watchAuto: false,
};

const KEY = 'palace.settings.v1';
const listeners = new Set<() => void>();

function read(): Settings {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) return { ...DEFAULTS, ...(JSON.parse(raw) as Partial<Settings>) };
  } catch {
    // unreadable or blocked storage: fall back to defaults
  }
  return DEFAULTS;
}

let current = read();

export function getSettings(): Settings {
  return current;
}

export function updateSettings(patch: Partial<Settings>): void {
  current = { ...current, ...patch };
  try {
    localStorage.setItem(KEY, JSON.stringify(current));
  } catch {
    // storage full or blocked: the setting still applies for this visit
  }
  listeners.forEach((l) => l());
}

function subscribe(l: () => void) {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function useSettings(): Settings {
  return useSyncExternalStore(subscribe, getSettings);
}
