//! `palace nn-feat`: what the network's inputs and its training method can do in the
//! mini-game when a hash table keyed by the whole `Obs` stands in for the network, so
//! that no approximation error is involved (docs/neural-solver-spec.md, section 9 and
//! gate 2 of section 6).
//!
//! Two questions, both answered with the exact best response of `exact.rs`:
//!
//! 1. Feature floor. The existing table trainers run on `ObsAbs` keys. If `Obs` lost
//!    something a player needs, no trainer could get near zero on these keys.
//! 2. The method. [`Tab`] is the self-play of `nntrain::play_one` with tables: every
//!    seat plays the best-scoring move or, with probability epsilon, a random one; a
//!    value table is moved towards the game results (the stand-in for the Q network)
//!    and a count table records the best-scoring move at every decision (the stand-in
//!    for the PI network, which is trained on exactly those records).
use crate::engine::*;
use crate::exact::exploitability;
use crate::obs::{Obs, ObsAbs};
use crate::table::{Table, TablePolicy};
use crate::train::{train, train_q, TrainCfg};
use std::collections::HashMap;
use std::time::Instant;

/// One information set of the tabular learner.
struct Entry {
    /// running value of each legal move
    q: Vec<f32>,
    /// how often each move was played
    n: Vec<u32>,
    /// weighted count of the times each move was the best-scoring one
    avg: Vec<f64>,
}

/// Settings of the tabular learner.
#[derive(Clone, Copy, Debug)]
pub struct TabCfg {
    /// chance of a uniformly random move at each decision
    pub eps: f32,
    /// a value moves towards each new result by `max(1 / times played, step)`: a plain
    /// mean at first, a moving average of about the last `1 / step` results after that
    pub step: f32,
    /// weight of game number g in the average policy: g (true) or 1 (false)
    pub linear: bool,
    pub seed: u64,
}

/// Tabular stand-in for the Q and PI networks, keyed by `Obs::key`.
pub struct Tab {
    map: HashMap<u64, Entry>,
    pub cfg: TabCfg,
    pub games: u64,
    rng: Rng,
}

fn argmax(q: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..q.len() {
        if q[i] > q[b] {
            b = i;
        }
    }
    b
}

impl Tab {
    pub fn new(cfg: TabCfg) -> Tab {
        Tab { map: HashMap::new(), cfg, games: 0, rng: Rng::new(cfg.seed) }
    }

    pub fn infosets(&self) -> usize {
        self.map.len()
    }

    /// Play `n` more self-play games and learn from each.
    pub fn play(&mut self, ru: &Rules, n: u64) {
        let mut m = Moves::new();
        // (key, move played, seat)
        let mut path: Vec<(u64, usize, usize)> = Vec::new();
        for _ in 0..n {
            self.games += 1;
            let w = if self.cfg.linear { self.games as f64 } else { 1.0 };
            let mut s = State::new(ru, &mut self.rng);
            path.clear();
            while !s.is_over() {
                s.legal(ru, &mut m);
                if m.n == 1 {
                    s.apply(ru, m.a[0], &mut self.rng);
                    continue;
                }
                let me = s.turn as usize;
                let key = Obs::from_state(ru, &s, me).key();
                let e = self.map.entry(key).or_insert_with(|| Entry { q: vec![0.0; m.n], n: vec![0; m.n], avg: vec![0.0; m.n] });
                assert_eq!(e.q.len(), m.n, "two positions with one Obs key and different move counts");
                let best = argmax(&e.q);
                e.avg[best] += w;
                let taken = if self.rng.f32() < self.cfg.eps { self.rng.below(m.n as u32) as usize } else { best };
                path.push((key, taken, me));
                s.apply(ru, m.a[taken], &mut self.rng);
            }
            for &(key, taken, seat) in &path {
                let e = self.map.get_mut(&key).unwrap();
                e.n[taken] += 1;
                let step = (1.0 / e.n[taken] as f32).max(self.cfg.step);
                e.q[taken] += step * (s.utility(ru, seat) - e.q[taken]);
            }
        }
    }

    /// The best-scoring move with certainty (the first move where nothing was learned).
    pub fn greedy(&self, ru: &Rules, s: &State, m: &mut Moves, p: &mut [f32; 72]) {
        let o = Obs::from_state(ru, s, s.turn as usize);
        o.legal(ru, m);
        let best = self.map.get(&o.key()).map(|e| argmax(&e.q)).unwrap_or(0);
        for (i, x) in p[..m.n].iter_mut().enumerate() {
            *x = if i == best { 1.0 } else { 0.0 };
        }
    }

    /// The average of the best-scoring moves over the run (uniform where the run never
    /// came). Probabilities below `purify` are dropped, as `NnPolicy` does for PI.
    pub fn average(&self, ru: &Rules, s: &State, m: &mut Moves, p: &mut [f32; 72], purify: f32) {
        let o = Obs::from_state(ru, s, s.turn as usize);
        o.legal(ru, m);
        let n = m.n;
        match self.map.get(&o.key()) {
            Some(e) => {
                let sum: f64 = e.avg.iter().sum();
                for i in 0..n {
                    p[i] = (e.avg[i] / sum) as f32;
                }
            }
            None => {
                for x in p[..n].iter_mut() {
                    *x = 1.0 / n as f32;
                }
            }
        }
        if purify > 0.0 {
            let mx = p[..n].iter().cloned().fold(0.0, f32::max);
            let thr = purify.min(mx);
            let mut sum = 0.0;
            for x in p[..n].iter_mut() {
                if *x < thr {
                    *x = 0.0;
                }
                sum += *x;
            }
            for x in p[..n].iter_mut() {
                *x /= sum;
            }
        }
    }

    /// Exact exploitability of (average policy with purify 0.1, average policy raw,
    /// greedy value table).
    pub fn exploitability(&self, ru: &Rules) -> [f64; 3] {
        let a = exploitability(ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| self.average(ru, s, m, p, 0.1)).0;
        let b = exploitability(ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| self.average(ru, s, m, p, 0.0)).0;
        let c = exploitability(ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| self.greedy(ru, s, m, p)).0;
        [a, b, c]
    }
}

/// The whole report. `games` is the length of the tabular runs (checked at a quarter
/// of it too), `seeds` how many of them, `threads` is for the two table trainers.
/// Returns whether both parts of gate 2 hold.
pub fn report(games: u64, seeds: u64, threads: usize, eps: f32, step: f32) -> bool {
    let ru = Rules::tiny();
    let t0 = Instant::now();
    println!("nn-feat: mini-game, a table keyed by the whole Obs in place of the network; exact exploitability in game points");
    println!("reference (logs/exact.txt): exact CFR+ 0.0005, casual heuristic 0.107, uniform random 0.540; target 0.02");

    println!("1. feature floor: the existing table trainers on Obs keys ({} threads, so not repeatable to the last digit)", threads);
    let mut floor = f64::INFINITY;
    for (name, qt, total) in [("probe trainer", false, 4_000_000u64), ("value-table trainer (regret matching)", true, 16_000_000)] {
        let table = Table::with_blocks(if qt { 4 } else { 2 });
        let mut done = 0u64;
        for target in [total / 16, total / 4, total] {
            let cfg = TrainCfg { iters: target - done, threads, explore: if qt { 0.1 } else { 0.25 }, seed: target, heuristic_prior: false, single_deviation: false };
            if qt {
                train_q(&ru, &ObsAbs, &table, &cfg, |_| {});
            } else {
                train(&ru, &ObsAbs, &table, &cfg, |_| {});
            }
            done = target;
            let pol = TablePolicy { table: &table, abs: ObsAbs, purify: 0.0, label: String::new() };
            let (e, b0, b1) = exploitability(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| {
                pol.strategy(&ru, s, m, p);
            });
            println!("   {:<38} {:>9} games, {:>6} keys: {:.4} (BR {:+.4} / {:+.4})  {:.1?}", name, done, table.len(), e, b0, b1, t0.elapsed());
            if !qt && done == total {
                floor = e;
            }
        }
    }

    println!(
        "2. the method with tables: self-play as in nn-train (best-scoring move, epsilon {}), values moved towards results by max(1/n, {}), one thread",
        eps, step
    );
    println!("   columns: average of the best-scoring moves with purify 0.1 (the PI stand-in, headline), the same raw, greedy value table (the Q stand-in)");
    let marks = [games / 16, games / 4, games];
    let mut worst_end = 0f64;
    let mut all = Vec::new();
    for (name, linear) in [("linear weighting", true), ("uniform weighting", false)] {
        for seed in 1..=seeds {
            let mut tab = Tab::new(TabCfg { eps, step, linear, seed });
            let mut line = format!("   {:<17} seed {}:", name, seed);
            for &mark in &marks {
                tab.play(&ru, mark - tab.games);
                let r = tab.exploitability(&ru);
                line.push_str(&format!("  {:>8} games {:.4} ({:.4}) [{:.4}]", mark, r[0], r[1], r[2]));
                all.push((linear, mark, r));
                if linear && mark == games {
                    worst_end = worst_end.max(r[0]);
                }
            }
            println!("{}  {} keys  {:.1?}", line, tab.infosets(), t0.elapsed());
        }
    }
    let range = |linear: bool, mark: u64, k: usize| {
        let v: Vec<f64> = all.iter().filter(|x| x.0 == linear && x.1 == mark).map(|x| x.2[k]).collect();
        (v.iter().cloned().fold(f64::INFINITY, f64::min), v.iter().cloned().fold(0.0, f64::max))
    };
    for &mark in &marks {
        let (a, b, c, d) = (range(true, mark, 0), range(false, mark, 0), range(true, mark, 2), range(false, mark, 2));
        println!(
            "   at {:>8} games: average policy (purify 0.1) {:.4} to {:.4} linear, {:.4} to {:.4} uniform; greedy table {:.4} to {:.4} over all {} runs",
            mark,
            a.0,
            a.1,
            b.0,
            b.1,
            c.0.min(d.0),
            c.1.max(d.1),
            2 * seeds
        );
    }
    let (ok1, ok2) = (floor < 0.005, worst_end < 0.02);
    println!(
        "gate 2: feature floor (probe trainer, 4,000,000 games) {:.4}, needed below 0.005: {}; tabular average policy, linear weighting, purify 0.1, worst of {} seeds at {} games {:.4}, needed below 0.02: {}",
        floor,
        if ok1 { "met" } else { "NOT met" },
        seeds,
        games,
        worst_end,
        if ok2 { "met" } else { "NOT met" }
    );
    ok1 && ok2
}
