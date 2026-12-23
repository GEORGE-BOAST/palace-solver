//! Sampled counterfactual-regret training by self-play.
//!
//! One iteration plays one game. A designated "traverser" seat explores (its actions are
//! drawn from a mix of its current strategy and uniform); the other seats follow their
//! current regret-matching strategy. At every traverser decision each candidate action is
//! valued by one rollout in which everybody follows the current strategy, and regrets are
//! updated with (value of action - value of current mix). Opponent decisions on the path
//! add the current strategy to the running average, which is the strategy that is kept.
//! With a lossless abstraction this is a Monte Carlo CFR variant (probing with unweighted
//! on-path sampling, in the style of ESCHER); it is validated against exact solutions on
//! the tiny game.
use crate::abs::Abstraction;
use crate::engine::*;
use crate::policy::heuristic_action;
use crate::table::{regret_match, Table};
use std::sync::atomic::{AtomicU64, Ordering};

pub struct TrainCfg {
    pub iters: u64,
    pub threads: usize,
    pub explore: f32,
    pub seed: u64,
    /// start unseen nodes from the casual heuristic instead of uniform
    pub heuristic_prior: bool,
    /// value-table trainer: deviate at most once per game and discard earlier decisions
    pub single_deviation: bool,
}

const PRIOR: f32 = 2.0;

#[inline]
fn current(ru: &Rules, table: &Table, s: &State, key: u64, m: &Moves, sig: &mut [f32], prior: bool) {
    if !table.current(key, sig) {
        default_strategy(ru, s, m, sig, prior);
    }
}

fn default_strategy(ru: &Rules, s: &State, m: &Moves, sig: &mut [f32], prior: bool) {
    let n = m.n;
    if prior {
        let h = heuristic_action(ru, s);
        if let Some(idx) = m.as_slice().iter().position(|&a| a == h) {
            for x in sig.iter_mut() {
                *x = 0.0;
            }
            sig[idx] = 1.0;
            return;
        }
    }
    for x in sig.iter_mut() {
        *x = 1.0 / n as f32;
    }
}

fn rollout<A: Abstraction>(ru: &Rules, abs: &A, table: &Table, s: &mut State, rng: &mut Rng, who: usize, prior: bool) -> f32 {
    let mut m = Moves::new();
    let mut sig = [0f32; 72];
    while !s.is_over() {
        let key = abs.key_actions(ru, s, &mut m);
        let a = if m.n == 1 {
            m.a[0]
        } else {
            current(ru, table, s, key, &m, &mut sig[..m.n], prior);
            m.a[rng.sample(&sig[..m.n])]
        };
        s.apply(ru, a, rng);
    }
    s.utility(ru, who)
}

fn iteration<A: Abstraction>(ru: &Rules, abs: &A, table: &Table, cfg: &TrainCfg, trav: usize, weight: f32, rng: &mut Rng) {
    let mut s = State::new(ru, rng);
    let mut m = Moves::new();
    let mut sig = [0f32; 72];
    let mut u = [0f32; 72];
    let prior = cfg.heuristic_prior;
    while !s.is_over() {
        let key = abs.key_actions(ru, &s, &mut m);
        let n = m.n;
        if n == 1 {
            s.apply(ru, m.a[0], rng);
            continue;
        }
        current(ru, table, &s, key, &m, &mut sig[..n], prior);
        let p = s.turn as usize;
        let a = if p == trav {
            let mut ev = 0.0;
            for i in 0..n {
                let mut t = s.clone();
                t.apply(ru, m.a[i], rng);
                u[i] = rollout(ru, abs, table, &mut t, rng, trav, prior);
                ev += sig[i] * u[i];
            }
            let hidx = if prior { m.as_slice().iter().position(|&a| a == heuristic_action(ru, &s)) } else { None };
            table.update(
                key,
                n,
                |r| {
                    if let Some(h) = hidx {
                        r[h] = PRIOR;
                    }
                },
                |v| {
                    for i in 0..n {
                        v[i] += u[i] - ev;
                    }
                },
            );
            if rng.f32() < cfg.explore {
                m.a[rng.below(n as u32) as usize]
            } else {
                m.a[rng.sample(&sig[..n])]
            }
        } else {
            let hidx = if prior { m.as_slice().iter().position(|&a| a == heuristic_action(ru, &s)) } else { None };
            table.update(
                key,
                n,
                |r| {
                    if let Some(h) = hidx {
                        r[h] = PRIOR;
                    }
                },
                |v| {
                    for i in 0..n {
                        v[n + i] += weight * sig[i];
                    }
                },
            );
            m.a[rng.sample(&sig[..n])]
        };
        s.apply(ru, a, rng);
    }
}

/// Run training; `progress(done_iterations)` is called from one thread now and then.
pub fn train<A: Abstraction, F: Fn(u64) + Sync>(ru: &Rules, abs: &A, table: &Table, cfg: &TrainCfg, progress: F) {
    let counter = AtomicU64::new(0);
    std::thread::scope(|sc| {
        for th in 0..cfg.threads {
            let counter = &counter;
            let progress = &progress;
            sc.spawn(move || {
                let mut rng = Rng::new(cfg.seed.wrapping_mul(1000).wrapping_add(th as u64));
                loop {
                    let t = counter.fetch_add(1, Ordering::Relaxed);
                    if t >= cfg.iters {
                        break;
                    }
                    let trav = (t % ru.n_players as u64) as usize;
                    // linear averaging: later iterations count more
                    let weight = 1.0 + 999.0 * (t as f32 / cfg.iters as f32);
                    iteration(ru, abs, table, cfg, trav, weight, &mut rng);
                    if th == 0 && t % 4096 < cfg.threads as u64 {
                        progress(t);
                    }
                }
            });
        }
    });
}

// ------------------------------------------------------------------ value-table trainer
//
// Same regret-matching self-play, but far cheaper per game: instead of a separate rollout
// for every candidate action, each information set keeps a running estimate Q(I, a) of the
// final result after taking a there (learned from the games that actually pass through),
// and regrets are updated with Q(I, a) - sum_b strategy(b) Q(I, b). One game therefore
// teaches every decision on its path. Needs `Table::with_blocks(4)`:
// node = [regret | strategy sum | Q | visit count].

const Q_MIN_STEP: f32 = 0.002;
const REGRET_FLOOR: f32 = -5.0;

fn q_iteration<A: Abstraction>(ru: &Rules, abs: &A, table: &Table, cfg: &TrainCfg, explorer: usize, weight: f32, rng: &mut Rng, path: &mut Vec<(u64, u8, u8, i8, u8)>) {
    let mut s = State::new(ru, rng);
    let mut m = Moves::new();
    let mut sig = [0f32; 72];
    let prior = cfg.heuristic_prior;
    path.clear();
    // The explorer deviates from its strategy at most once per game (a uniformly random
    // action). Decisions before the deviation are discarded, so every value estimate is
    // "take this action, then everybody follows the current strategy".
    let mut deviated = false;
    while !s.is_over() {
        let key = abs.key_actions(ru, &s, &mut m);
        let n = m.n;
        if n == 1 {
            s.apply(ru, m.a[0], rng);
            continue;
        }
        let found = table.current(key, &mut sig[..n]);
        let mut hidx: i8 = -1;
        if !found {
            default_strategy(ru, &s, &m, &mut sig[..n], prior);
            if prior {
                if let Some(h) = sig[..n].iter().position(|&x| x == 1.0) {
                    hidx = h as i8;
                }
            }
        }
        let p = s.turn as usize;
        let idx = if p == explorer {
            if !deviated && rng.f32() < cfg.explore {
                if cfg.single_deviation {
                    deviated = true;
                    path.clear();
                }
                rng.below(n as u32) as usize
            } else {
                rng.sample(&sig[..n])
            }
        } else {
            table.update(
                key,
                n,
                |r| {
                    if hidx >= 0 {
                        r[hidx as usize] = PRIOR;
                    }
                },
                |v| {
                    for i in 0..n {
                        v[n + i] += weight * sig[i];
                    }
                },
            );
            rng.sample(&sig[..n])
        };
        // every decision after the deviation (by any seat) is a clean sample of
        // "this action, then everyone follows the current strategy"
        path.push((key, n as u8, idx as u8, hidx, p as u8));
        s.apply(ru, m.a[idx], rng);
    }
    for &(key, n, idx, hidx, p) in path.iter() {
        let g = s.utility(ru, p as usize);
        let n = n as usize;
        let idx = idx as usize;
        table.update(
            key,
            n,
            |r| {
                if hidx >= 0 {
                    r[hidx as usize] = PRIOR;
                }
            },
            |v| {
                // value estimate of the action taken
                let c = v[3 * n + idx] + 1.0;
                v[3 * n + idx] = c;
                let step = (1.0 / c).max(Q_MIN_STEP);
                v[2 * n + idx] += step * (g - v[2 * n + idx]);
                // regret update against the current strategy, over actions tried so far
                let mut sg = [0f32; 72];
                regret_match(&v[..n], &mut sg[..n]);
                let (mut num, mut den) = (0.0, 0.0);
                for i in 0..n {
                    if v[3 * n + i] > 0.0 {
                        num += sg[i] * v[2 * n + i];
                        den += sg[i];
                    }
                }
                let base = if den > 0.0 { num / den } else { v[2 * n + idx] };
                for i in 0..n {
                    if v[3 * n + i] > 0.0 {
                        v[i] = (v[i] + v[2 * n + i] - base).max(REGRET_FLOOR);
                    }
                }
            },
        );
    }
}

/// Value-table training; `progress(done_iterations)` is called now and then.
pub fn train_q<A: Abstraction, F: Fn(u64) + Sync>(ru: &Rules, abs: &A, table: &Table, cfg: &TrainCfg, progress: F) {
    assert_eq!(table.blocks, 4);
    let counter = AtomicU64::new(0);
    std::thread::scope(|sc| {
        for th in 0..cfg.threads {
            let counter = &counter;
            let progress = &progress;
            sc.spawn(move || {
                let mut rng = Rng::new(cfg.seed.wrapping_mul(1000).wrapping_add(th as u64));
                let mut path = Vec::with_capacity(256);
                loop {
                    let t = counter.fetch_add(1, Ordering::Relaxed);
                    if t >= cfg.iters {
                        break;
                    }
                    let explorer = (t % ru.n_players as u64) as usize;
                    let weight = 1.0 + 999.0 * (t as f32 / cfg.iters as f32);
                    q_iteration(ru, abs, table, cfg, explorer, weight, &mut rng, &mut path);
                    if th == 0 && t % 4096 < cfg.threads as u64 {
                        progress(t);
                    }
                }
            });
        }
    });
}

pub fn strategy_into(v: &[f32], out: &mut [f32]) {
    regret_match(v, out)
}
