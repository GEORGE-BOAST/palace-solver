//! Exact tools for tiny games: full game tree, CFR+ and exact best response.
use crate::abs::{Abstraction, ExactAbs};
use crate::engine::*;
use std::collections::HashMap;

/// Chance source that follows a script and records the first unscripted branch point.
struct EnumChance {
    script: Vec<u8>,
    pos: usize,
    branch: Option<[u8; NR]>,
    prob: f64,
}
impl Chance for EnumChance {
    fn pick(&mut self, w: &[u8; NR]) -> usize {
        if self.pos < self.script.len() {
            let r = self.script[self.pos] as usize;
            self.pos += 1;
            let total: u32 = w.iter().map(|&c| c as u32).sum();
            self.prob *= w[r] as f64 / total as f64;
            r
        } else {
            if self.branch.is_none() {
                self.branch = Some(*w);
            }
            self.pos += 1;
            (0..NR).find(|&r| w[r] > 0).unwrap()
        }
    }
    fn pick_uniform(&mut self, _n: usize) -> usize {
        panic!("exact solver needs random_start = false")
    }
}

fn enumerate<F: Fn(&mut EnumChance) -> State>(f: F) -> Vec<(State, f64)> {
    let mut res: Vec<(State, f64)> = Vec::new();
    let mut stack: Vec<Vec<u8>> = vec![vec![]];
    while let Some(script) = stack.pop() {
        let mut c = EnumChance { script, pos: 0, branch: None, prob: 1.0 };
        let t = f(&mut c);
        if let Some(w) = c.branch {
            for r in 0..NR {
                if w[r] > 0 {
                    let mut sc = c.script.clone();
                    sc.push(r as u8);
                    stack.push(sc);
                }
            }
        } else if let Some(e) = res.iter_mut().find(|e| e.0 == t) {
            e.1 += c.prob;
        } else {
            res.push((t, c.prob));
        }
    }
    res
}

/// All distinct deals with their probabilities.
pub fn deals(ru: &Rules) -> Vec<(State, f64)> {
    enumerate(|c| State::new(ru, c))
}
/// All distinct results of an action with their probabilities.
pub fn outcomes(ru: &Rules, s: &State, a: Action) -> Vec<(State, f64)> {
    enumerate(|c| {
        let mut t = s.clone();
        t.apply(ru, a, c);
        t
    })
}

// ---------------------------------------------------------------- explicit tree + CFR+

struct TNode {
    /// player to act, or 255 for terminal
    player: u8,
    infoset: u32,
    /// index into `acts` of the first action; n actions
    first: u32,
    n: u8,
    util0: f32,
}

pub struct Tree {
    nodes: Vec<TNode>,
    /// per action: range into edges
    acts: Vec<(u32, u32)>,
    edges: Vec<(f32, u32)>,
    roots: Vec<(f32, u32)>,
    /// infoset -> (offset into regret arrays, n actions, key)
    infosets: Vec<(u32, u8, u64)>,
    index: HashMap<u64, u32>,
    regret: Vec<f64>,
    strat: Vec<f64>,
}

impl Tree {
    pub fn build(ru: &Rules) -> Tree {
        let mut t = Tree {
            nodes: Vec::new(),
            acts: Vec::new(),
            edges: Vec::new(),
            roots: Vec::new(),
            infosets: Vec::new(),
            index: HashMap::new(),
            regret: Vec::new(),
            strat: Vec::new(),
        };
        for (s, p) in deals(ru) {
            let id = t.add(ru, &s);
            t.roots.push((p as f32, id));
        }
        t
    }
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }
    pub fn n_infosets(&self) -> usize {
        self.infosets.len()
    }

    fn add(&mut self, ru: &Rules, s: &State) -> u32 {
        if s.is_over() {
            self.nodes.push(TNode { player: 255, infoset: 0, first: 0, n: 0, util0: s.utility(ru, 0) });
            return self.nodes.len() as u32 - 1;
        }
        let mut m = Moves::new();
        let key = ExactAbs.key_actions(ru, s, &mut m);
        let n = m.n;
        let iset = match self.index.get(&key) {
            Some(&i) => {
                assert_eq!(self.infosets[i as usize].1 as usize, n, "infoset action-count mismatch");
                i
            }
            None => {
                let i = self.infosets.len() as u32;
                self.infosets.push((self.regret.len() as u32, n as u8, key));
                self.regret.extend(std::iter::repeat(0.0).take(n));
                self.strat.extend(std::iter::repeat(0.0).take(n));
                self.index.insert(key, i);
                i
            }
        };
        // children first (post-order), then lay out this node's actions contiguously
        let mut per_action: Vec<Vec<(f32, u32)>> = Vec::with_capacity(n);
        for i in 0..n {
            let mut ch = Vec::new();
            for (c, p) in outcomes(ru, s, m.a[i]) {
                let id = self.add(ru, &c);
                ch.push((p as f32, id));
            }
            per_action.push(ch);
        }
        let first = self.acts.len() as u32;
        for ch in per_action {
            let a = self.edges.len() as u32;
            self.edges.extend(ch);
            self.acts.push((a, self.edges.len() as u32));
        }
        self.nodes.push(TNode { player: s.turn, infoset: iset, first, n: n as u8, util0: 0.0 });
        self.nodes.len() as u32 - 1
    }

    fn cfr(&mut self, node: u32, trav: u8, pi_i: f64, pi_o: f64, t: f64) -> f64 {
        let (player, iset, first, n, util0) = {
            let nd = &self.nodes[node as usize];
            (nd.player, nd.infoset, nd.first, nd.n as usize, nd.util0)
        };
        if player == 255 {
            return if trav == 0 { util0 as f64 } else { -util0 as f64 };
        }
        let off = self.infosets[iset as usize].0 as usize;
        let mut sig = [0f64; 72];
        let mut sum = 0.0;
        for i in 0..n {
            sum += self.regret[off + i].max(0.0);
        }
        for i in 0..n {
            sig[i] = if sum > 0.0 { self.regret[off + i].max(0.0) / sum } else { 1.0 / n as f64 };
        }
        let mut v = [0f64; 72];
        let mut ev = 0.0;
        for i in 0..n {
            let (a, b) = self.acts[first as usize + i];
            let mut x = 0.0;
            for e in a..b {
                let (p, child) = self.edges[e as usize];
                let p = p as f64;
                x += p * if player == trav {
                    self.cfr(child, trav, pi_i * sig[i], pi_o * p, t)
                } else {
                    self.cfr(child, trav, pi_i, pi_o * sig[i] * p, t)
                };
            }
            v[i] = x;
            ev += sig[i] * x;
        }
        if player == trav {
            for i in 0..n {
                // CFR+: regrets floored at zero, linearly weighted average strategy
                self.regret[off + i] = (self.regret[off + i] + pi_o * (v[i] - ev)).max(0.0);
                self.strat[off + i] += t * pi_i * sig[i];
            }
        }
        ev
    }

    /// One CFR+ iteration (both players, alternating).
    pub fn iterate(&mut self, t: u32) {
        for trav in 0..2u8 {
            for r in 0..self.roots.len() {
                let (p, id) = self.roots[r];
                self.cfr(id, trav, 1.0, p as f64, t as f64);
            }
        }
    }

    /// Average strategy as a map key -> probabilities.
    pub fn average(&self) -> HashMap<u64, Vec<f32>> {
        let mut out = HashMap::new();
        for &(off, n, key) in &self.infosets {
            let s = &self.strat[off as usize..off as usize + n as usize];
            let sum: f64 = s.iter().sum();
            let v: Vec<f32> = if sum > 0.0 { s.iter().map(|&x| (x / sum) as f32).collect() } else { vec![1.0 / n as f32; n as usize] };
            out.insert(key, v);
        }
        out
    }
}

// ---------------------------------------------------------------- exact best response

/// A fixed strategy: fills candidate actions and their probabilities for the player to move.
pub type StratFn<'a> = &'a (dyn Fn(&State, &mut Moves, &mut [f32; 72]) + Sync);

fn group(v: Vec<(State, f64)>, who: usize) -> Vec<Vec<(State, f64)>> {
    let mut idx: HashMap<u64, usize> = HashMap::new();
    let mut out: Vec<Vec<(State, f64)>> = Vec::new();
    for e in v {
        let k = e.0.obs[who];
        match idx.get(&k) {
            Some(&i) => out[i].push(e),
            None => {
                idx.insert(k, out.len());
                out.push(vec![e]);
            }
        }
    }
    out
}

/// Largest distance from 1 that the sum of a strategy's probabilities may have and
/// still count as a probability distribution (single precision over at most 72 moves
/// is good to about 1e-5).
pub const DIST_TOL: f32 = 1e-4;

/// Distance of the sum of `p` from 1, or infinity if an entry is not a finite number
/// or is negative. A strategy's answer is a probability distribution exactly when
/// this is at most [`DIST_TOL`].
pub fn dist_err(p: &[f32]) -> f32 {
    if p.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return f32::INFINITY;
    }
    (p.iter().sum::<f32>() - 1.0).abs()
}

/// Counters of one best-response walk.
#[derive(Default)]
struct BrStat {
    nodes: u64,
    /// answers of the fixed strategy that were not a probability distribution
    bad: u64,
}

/// States in `g` all share the responder's observation history; the weights are the
/// probabilities of reaching them (chance x opponent strategy). Returns the weighted
/// value the responder gets by playing perfectly from here.
fn br(ru: &Rules, g: Vec<(State, f64)>, who: usize, strat: StratFn, st: &mut BrStat) -> f64 {
    st.nodes += g.len() as u64;
    let s0 = &g[0].0;
    if s0.is_over() {
        return g.iter().map(|(s, p)| p * s.utility(ru, who) as f64).sum();
    }
    let mut m = Moves::new();
    if s0.turn as usize == who {
        s0.legal(ru, &mut m);
        let mut best = f64::NEG_INFINITY;
        for i in 0..m.n {
            let mut next = Vec::new();
            for (s, p) in &g {
                for (c, q) in outcomes(ru, s, m.a[i]) {
                    next.push((c, p * q));
                }
            }
            let v: f64 = group(next, who).into_iter().map(|gg| br(ru, gg, who, strat, st)).sum();
            if v > best {
                best = v;
            }
        }
        best
    } else {
        let mut probs = [0f32; 72];
        let mut next = Vec::new();
        for (s, p) in &g {
            strat(s, &mut m, &mut probs);
            // probability lost to a NaN or to a sum below 1 would silently drop lines
            // of play from the responder's value, so such an answer voids the result
            if !(dist_err(&probs[..m.n]) <= DIST_TOL) {
                st.bad += 1;
            }
            for i in 0..m.n {
                if probs[i] > 0.0 {
                    for (c, q) in outcomes(ru, s, m.a[i]) {
                        next.push((c, p * probs[i] as f64 * q));
                    }
                }
            }
        }
        group(next, who).into_iter().map(|gg| br(ru, gg, who, strat, st)).sum()
    }
}

/// Value of the best possible counter-strategy for seat `who` against `strat` played by
/// the other seat. The responder may use every legal move and remembers everything.
/// The value is NaN if `strat` gave, at any state reached, an answer that is not a
/// probability distribution (a NaN, a negative entry, or a sum further than
/// [`DIST_TOL`] from 1): no number would be a true best-response value then.
pub fn best_response_value(ru: &Rules, who: usize, strat: StratFn) -> (f64, u64) {
    assert!(ru.n_players == 2 && ru.track_obs && !ru.random_start);
    let mut st = BrStat::default();
    let v: f64 = group(deals(ru), who).into_iter().map(|g| br(ru, g, who, strat, &mut st)).sum();
    (if st.bad == 0 { v } else { f64::NAN }, st.nodes)
}

/// Exploitability of a strategy used in both seats: average of what a perfect opponent
/// gains in each seat. Zero means an exact Nash equilibrium. Units: game points
/// (+1 win, -1 loss), so 0.02 = one percentage point of win probability.
/// NaN if the strategy's answers are not probability distributions
/// (see [`best_response_value`]).
pub fn exploitability(ru: &Rules, strat: StratFn) -> (f64, f64, f64) {
    let (b0, _) = best_response_value(ru, 0, strat);
    let (b1, _) = best_response_value(ru, 1, strat);
    ((b0 + b1) / 2.0, b0, b1)
}

// ---------------------------------------------------------------- information-set check

/// Result of [`infoset_check`].
#[derive(Clone, Copy, Debug, Default)]
pub struct InfoCheck {
    /// decision nodes of the game tree visited (every line of play, not only the
    /// strategy's own)
    pub nodes: u64,
    /// distinct observation histories of the player to move among them
    pub infosets: u64,
    /// nodes where the strategy answered differently from an earlier node with the
    /// same observation history: it used something the mover cannot know
    pub mismatches: u64,
    /// largest difference in any probability at such a node
    pub max_diff: f32,
    /// nodes where the answer was not a probability distribution: a NaN or an
    /// infinity, a negative entry, or a sum further than [`DIST_TOL`] from 1
    pub bad_dists: u64,
    /// largest distance of a probability vector's sum from 1 (infinity if any answer
    /// held a NaN, an infinity or a negative entry)
    pub max_sum_err: f32,
}

impl InfoCheck {
    /// True when the strategy is a function of the mover's information set and every
    /// answer is a probability distribution. Only then is the figure that
    /// [`exploitability`] gives for the same strategy a true exploitability.
    pub fn ok(&self) -> bool {
        self.mismatches == 0 && self.bad_dists == 0
    }
}

/// Walks the whole game tree and checks that `strat` is a function of the mover's
/// information set: at every two nodes the mover cannot tell apart (same observation
/// history, `State::obs`) it must return the same moves with bit-identical
/// probabilities. [`exploitability`] calls `strat` on full states, so a strategy that
/// read hidden cards would get a wrong, flattering number there; `mismatches == 0`
/// here is what makes that number a true exploitability. It also counts the answers
/// that are not probability distributions (`bad_dists`); [`InfoCheck::ok`] needs both
/// counts to be zero.
pub fn infoset_check(ru: &Rules, strat: StratFn) -> InfoCheck {
    assert!(ru.n_players == 2 && ru.track_obs && !ru.random_start);
    let mut seen: HashMap<u64, (Vec<Action>, Vec<f32>)> = HashMap::new();
    let mut res = InfoCheck::default();
    let mut m = Moves::new();
    let mut p = [0f32; 72];
    let mut stack: Vec<State> = deals(ru).into_iter().map(|d| d.0).collect();
    while let Some(s) = stack.pop() {
        if s.is_over() {
            continue;
        }
        res.nodes += 1;
        strat(&s, &mut m, &mut p);
        let n = m.n;
        // `dist_err` is never NaN, so `f32::max` (which drops a NaN) cannot hide one
        let err = dist_err(&p[..n]);
        res.max_sum_err = res.max_sum_err.max(err);
        if !(err <= DIST_TOL) {
            res.bad_dists += 1;
        }
        match seen.get(&s.obs[s.turn as usize]) {
            Some((acts, probs)) => {
                let same_moves = acts.as_slice() == &m.a[..n];
                let diff = if same_moves { probs.iter().zip(&p[..n]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) } else { 1.0 };
                let same_bits = same_moves && probs.iter().zip(&p[..n]).all(|(a, b)| a.to_bits() == b.to_bits());
                if !same_bits {
                    res.mismatches += 1;
                    res.max_diff = res.max_diff.max(diff);
                }
            }
            None => {
                seen.insert(s.obs[s.turn as usize], (m.a[..n].to_vec(), p[..n].to_vec()));
            }
        }
        // follow every legal move, whatever the strategy would do
        let mut lm = Moves::new();
        s.legal(ru, &mut lm);
        for i in 0..lm.n {
            for (c, _) in outcomes(ru, &s, lm.a[i]) {
                stack.push(c);
            }
        }
    }
    res.infosets = seen.len() as u64;
    res
}
