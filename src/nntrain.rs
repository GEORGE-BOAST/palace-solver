//! Training the networks of `nn.rs` by self-play: backprop, Adam, the two sample
//! buffers, the round loop, checkpoints and a benchmark.
//! See docs/neural-solver-spec.md, section 5.
//!
//! One round: play games with the frozen Q network (best-scoring move, a random move
//! now and then), store every decision, then take gradient steps. The Q network learns
//! the final result of the game for the move that was played; the PI network learns to
//! imitate the best-scoring moves seen over the whole run.
//!
//! Buffers hold `Obs` records (what the player saw), never engine states, and positions
//! are re-encoded when they are trained on.
use crate::abs::{mixk, CoarseAbs};
use crate::engine::*;
use crate::eval::play_match;
use crate::exact::{exploitability, infoset_check, InfoCheck};
use crate::nn::*;
use crate::obs::*;
use crate::policy::{heuristic_action, HeuristicP, Policy};
use crate::table::{Table, TablePolicy};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// most threads any command here will use
pub const MAX_THREADS: usize = 6;
/// samples a thread claims at a time during a gradient step
const CHUNK: usize = 32;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;

/// One training sample. For a Q network `act` is the move that was played and `ret`
/// the final result for the player who moved; for a PI network `act` is the move to
/// imitate and `ret` is unused. `act` indexes `Obs::legal`.
#[derive(Clone, Copy, Debug)]
pub struct Rec {
    pub obs: Obs,
    pub act: u8,
    pub ret: f32,
}

/// Run `f(0..threads)` at the same time; index 0 runs on the calling thread, so one
/// thread means no thread is started.
pub fn par(threads: usize, f: &(dyn Fn(usize) + Sync)) {
    if threads <= 1 {
        f(0);
        return;
    }
    std::thread::scope(|sc| {
        for t in 1..threads {
            sc.spawn(move || f(t));
        }
        f(0);
    });
}

#[inline]
fn axpy(out: &mut [f32], a: f32, row: &[f32]) {
    for (o, &w) in out.iter_mut().zip(row) {
        *o = a.mul_add(w, *o);
    }
}

/// Dot product with 8 accumulators (the order of additions is fixed).
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let mut ac = a.chunks_exact(8);
    let mut bc = b.chunks_exact(8);
    for (x, y) in (&mut ac).zip(&mut bc) {
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    let mut tail = 0.0;
    for (x, y) in ac.remainder().iter().zip(bc.remainder()) {
        tail += x * y;
    }
    tail + ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// `sum relu(f) * w`, same accumulation as `dot`.
#[inline]
fn dot_relu(f: &[f32], w: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let mut fc = f.chunks_exact(8);
    let mut wc = w.chunks_exact(8);
    for (x, y) in (&mut fc).zip(&mut wc) {
        for j in 0..8 {
            acc[j] += x[j].max(0.0) * y[j];
        }
    }
    let mut tail = 0.0;
    for (x, y) in fc.remainder().iter().zip(wc.remainder()) {
        tail += x.max(0.0) * y;
    }
    tail + ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

fn zeros_like(net: &Net) -> Vec<Vec<f32>> {
    net.tensors().iter().map(|t| vec![0.0; t.len()]).collect()
}

/// Per-thread scratch space and gradient buffer (tensors in weight-file order).
pub struct Work {
    grad: Vec<Vec<f32>>,
    x: Vec<Vec<f32>>,
    d: Vec<Vec<f32>>,
    zs: Vec<f32>,
    dzs: Vec<f32>,
    f: Vec<f32>,
    df: Vec<f32>,
    sp: Sparse,
    acts: Vec<Sparse>,
    moves: Moves,
    loss: f64,
}

impl Work {
    pub fn new(net: &Net) -> Work {
        let h = net.head[0];
        Work {
            grad: zeros_like(net),
            x: net.trunk.iter().map(|&t| vec![0.0; t]).collect(),
            d: net.trunk.iter().map(|&t| vec![0.0; t]).collect(),
            zs: vec![0.0; h],
            dzs: vec![0.0; h],
            f: vec![0.0; 72 * h],
            df: vec![0.0; h],
            sp: Sparse::new(),
            acts: (0..72).map(|_| Sparse::new()).collect(),
            moves: Moves::new(),
            loss: 0.0,
        }
    }
    fn zero(&mut self) {
        for g in self.grad.iter_mut() {
            g.fill(0.0);
        }
        self.loss = 0.0;
    }
}

/// Loss of one sample; with `backward` its gradient is added to `w.grad`.
/// Q network: squared error of the played move's output against the result.
/// PI network: cross-entropy of the softmax over the legal moves against `act`.
fn sample(net: &Net, ru: &Rules, rec: &Rec, w: &mut Work, backward: bool) -> f64 {
    let nt = net.trunk.len();
    let h = net.head[0];
    let Work { grad, x, d, zs, dzs, f, df, sp, acts, moves, .. } = w;
    let o = &rec.obs;
    o.legal(ru, moves);
    let nm = moves.n;
    debug_assert!((rec.act as usize) < nm, "sample points at a move that is not legal");
    let act = (rec.act as usize).min(nm - 1);
    encode_state(ru, o, sp);

    // forward, trunk: x[l] holds pre-activations
    {
        let t0 = net.trunk[0];
        let x0 = &mut x[0];
        x0.copy_from_slice(&net.b[0]);
        for k in 0..sp.n {
            let i = sp.idx[k] as usize;
            axpy(x0, sp.val[k], &net.w[0][i * t0..(i + 1) * t0]);
        }
    }
    for l in 1..nt {
        let t = net.trunk[l];
        let (lo, hi) = x.split_at_mut(l);
        let xin = &lo[l - 1];
        let xo = &mut hi[0];
        xo.copy_from_slice(&net.b[l]);
        let wl = &net.w[l];
        for (i, &a) in xin.iter().enumerate() {
            if a > 0.0 {
                axpy(xo, a, &wl[i * t..(i + 1) * t]);
            }
        }
    }
    zs.copy_from_slice(&net.bz);
    for (i, &a) in x[nt - 1].iter().enumerate() {
        if a > 0.0 {
            axpy(zs, a, &net.wz[i * h..(i + 1) * h]);
        }
    }

    // forward, head: only the played move for Q, every legal move for PI
    let is_q = net.kind == KIND_Q;
    let (first, last) = if is_q { (act, act + 1) } else { (0, nm) };
    let mut out = [0f32; 72];
    for j in first..last {
        encode_action(ru, o, moves.a[j], &mut acts[j]);
        let fj = &mut f[j * h..(j + 1) * h];
        fj.copy_from_slice(zs);
        for k in 0..acts[j].n {
            let i = acts[j].idx[k] as usize;
            axpy(fj, acts[j].val[k], &net.wa[i * h..(i + 1) * h]);
        }
        out[j] = net.bo[0] + dot_relu(fj, &net.wo);
    }

    // loss and its derivative with respect to each output (left in `out`)
    let loss;
    if is_q {
        let e = out[act] - rec.ret;
        loss = e as f64 * e as f64;
        out[act] = 2.0 * e;
    } else {
        let mx = out[..nm].iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = out[..nm].iter().map(|&v| (v as f64 - mx).exp()).sum();
        let lse = mx + sum.ln();
        loss = lse - out[act] as f64;
        for v in out[..nm].iter_mut() {
            *v = (*v as f64 - lse).exp() as f32;
        }
        out[act] -= 1.0;
    }
    if !backward {
        return loss;
    }

    // backward, head
    let (i_wz, i_bz, i_wa, i_wo, i_bo) = (2 * nt, 2 * nt + 1, 2 * nt + 2, 2 * nt + 3, 2 * nt + 4);
    dzs.fill(0.0);
    for j in first..last {
        let dout = out[j];
        if dout == 0.0 {
            continue;
        }
        grad[i_bo][0] += dout;
        let fj = &f[j * h..(j + 1) * h];
        {
            let gwo = &mut grad[i_wo];
            for c in 0..h {
                if fj[c] > 0.0 {
                    gwo[c] += dout * fj[c];
                    df[c] = dout * net.wo[c];
                } else {
                    df[c] = 0.0;
                }
            }
        }
        let gwa = &mut grad[i_wa];
        for k in 0..acts[j].n {
            let i = acts[j].idx[k] as usize;
            axpy(&mut gwa[i * h..(i + 1) * h], acts[j].val[k], df);
        }
        axpy(dzs, 1.0, df);
    }
    axpy(&mut grad[i_bz], 1.0, dzs);
    {
        let gwz = &mut grad[i_wz];
        let dl = &mut d[nt - 1];
        for (i, &a) in x[nt - 1].iter().enumerate() {
            if a > 0.0 {
                axpy(&mut gwz[i * h..(i + 1) * h], a, dzs);
                dl[i] = dot(&net.wz[i * h..(i + 1) * h], dzs);
            } else {
                dl[i] = 0.0;
            }
        }
    }
    // backward, trunk
    for l in (1..nt).rev() {
        let t = net.trunk[l];
        let (dlo, dhi) = d.split_at_mut(l);
        let dprev = &mut dlo[l - 1];
        let dl = &dhi[0];
        axpy(&mut grad[2 * l + 1], 1.0, dl);
        let gw = &mut grad[2 * l];
        let wl = &net.w[l];
        for (i, &a) in x[l - 1].iter().enumerate() {
            if a > 0.0 {
                axpy(&mut gw[i * t..(i + 1) * t], a, dl);
                dprev[i] = dot(&wl[i * t..(i + 1) * t], dl);
            } else {
                dprev[i] = 0.0;
            }
        }
    }
    axpy(&mut grad[1], 1.0, &d[0]);
    let t0 = net.trunk[0];
    let gw0 = &mut grad[0];
    for k in 0..sp.n {
        let i = sp.idx[k] as usize;
        axpy(&mut gw0[i * t0..(i + 1) * t0], sp.val[k], &d[0]);
    }
    loss
}

/// One Adam update of a tensor; `t` is the step number, starting at 1.
pub fn adam_update(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], t: u64, lr: f32) {
    let c1 = 1.0 - BETA1.powi(t.min(1_000_000) as i32);
    let c2 = 1.0 - BETA2.powi(t.min(1_000_000) as i32);
    let step = lr * c2.sqrt() / c1;
    // eps is applied to the bias-corrected second moment, as in the usual formulation
    let eps = ADAM_EPS * c2.sqrt();
    for i in 0..p.len() {
        let gi = g[i];
        m[i] = BETA1 * m[i] + (1.0 - BETA1) * gi;
        v[i] = BETA2 * v[i] + (1.0 - BETA2) * gi * gi;
        p[i] -= step * m[i] / (v[i].sqrt() + eps);
    }
}

/// A network with its Adam state and per-thread gradient buffers.
pub struct Learner {
    pub net: Net,
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    /// Adam steps taken
    pub t: u64,
    /// steps skipped because the gradient was not finite
    pub skipped: u64,
    ws: Vec<Mutex<Work>>,
}

impl Learner {
    pub fn new(net: Net, threads: usize) -> Learner {
        let threads = threads.clamp(1, MAX_THREADS);
        let ws = (0..threads).map(|_| Mutex::new(Work::new(&net))).collect();
        Learner { m: zeros_like(&net), v: zeros_like(&net), t: 0, skipped: 0, ws, net }
    }

    /// Sum of the gradients of `recs[idx[..]]` into buffer 0; returns the summed loss.
    fn accumulate(&mut self, ru: &Rules, recs: &[Rec], idx: &[u32]) -> f64 {
        let threads = if idx.len() <= CHUNK { 1 } else { self.ws.len() };
        let next = AtomicUsize::new(0);
        let (net, ws) = (&self.net, &self.ws);
        par(threads, &|th| {
            let mut w = ws[th].lock().unwrap();
            w.zero();
            loop {
                let lo = next.fetch_add(1, Ordering::Relaxed) * CHUNK;
                if lo >= idx.len() {
                    break;
                }
                let hi = (lo + CHUNK).min(idx.len());
                for &i in &idx[lo..hi] {
                    let l = sample(net, ru, &recs[i as usize], &mut w, true);
                    w.loss += l;
                }
            }
        });
        let (first, rest) = self.ws.split_first_mut().unwrap();
        let w0 = first.get_mut().unwrap();
        for other in rest[..threads - 1].iter_mut() {
            let o = other.get_mut().unwrap();
            w0.loss += o.loss;
            for (a, b) in w0.grad.iter_mut().zip(&o.grad) {
                axpy(a, 1.0, b);
            }
        }
        w0.loss
    }

    /// Mean loss and mean gradient (tensors in weight-file order) over a batch. No update.
    pub fn gradient(&mut self, ru: &Rules, recs: &[Rec], idx: &[u32]) -> (f64, Vec<Vec<f32>>) {
        let loss = self.accumulate(ru, recs, idx);
        let n = idx.len() as f32;
        let g = self.ws[0].get_mut().unwrap().grad.iter().map(|t| t.iter().map(|x| x / n).collect()).collect();
        (loss / idx.len() as f64, g)
    }

    /// Mean loss over a batch, forward only.
    pub fn loss(&mut self, ru: &Rules, recs: &[Rec], idx: &[u32]) -> f64 {
        let w = self.ws[0].get_mut().unwrap();
        let mut sum = 0.0;
        for &i in idx {
            sum += sample(&self.net, ru, &recs[i as usize], w, false);
        }
        sum / idx.len() as f64
    }

    /// One gradient step on a batch: mean gradient, global-norm clip, Adam.
    /// Returns the mean loss before the step.
    pub fn step(&mut self, ru: &Rules, recs: &[Rec], idx: &[u32], lr: f32, clip: f32) -> f64 {
        let loss = self.accumulate(ru, recs, idx);
        let inv = 1.0 / idx.len() as f32;
        let w0 = self.ws[0].get_mut().unwrap();
        let mut sq = 0f64;
        for g in &w0.grad {
            for &x in g.iter() {
                sq += x as f64 * x as f64;
            }
        }
        let norm = sq.sqrt() * inv as f64;
        if !norm.is_finite() {
            self.skipped += 1;
            return loss / idx.len() as f64;
        }
        let scale = if clip > 0.0 && norm > clip as f64 { inv * (clip as f64 / norm) as f32 } else { inv };
        self.t += 1;
        let t = self.t;
        for (((p, g), m), v) in self.net.tensors_mut().into_iter().zip(w0.grad.iter_mut()).zip(self.m.iter_mut()).zip(self.v.iter_mut()) {
            for x in g.iter_mut() {
                *x *= scale;
            }
            adam_update(p, g, m, v, t, lr);
        }
        loss / idx.len() as f64
    }
}

/// Fixed-size sample of a stream. Until full every item is kept; afterwards the t-th
/// item offered replaces a random slot with probability `min(1, recency * cap / t)`.
/// `recency = 1` keeps a uniform sample of everything offered; `recency = 2` keeps items
/// in proportion to how late they arrived.
pub struct Reservoir<T> {
    pub items: Vec<T>,
    pub cap: usize,
    pub recency: f64,
    pub offered: u64,
}

impl<T> Reservoir<T> {
    pub fn new(cap: usize, recency: f64) -> Reservoir<T> {
        Reservoir { items: Vec::new(), cap: cap.max(1), recency, offered: 0 }
    }
    pub fn offer(&mut self, x: T, rng: &mut Rng) {
        self.offered += 1;
        if self.items.len() < self.cap {
            self.items.push(x);
            return;
        }
        let p = self.recency * self.cap as f64 / self.offered as f64;
        if p >= 1.0 || ((rng.next_u64() >> 11) as f64) < p * (1u64 << 53) as f64 {
            let slot = rng.below(self.cap as u32) as usize;
            self.items[slot] = x;
        }
    }
}

// ------------------------------------------------------------------------ self-play

/// One recorded decision: what the mover saw, the move played, the best-scoring move
/// and (filled in when the game ends) the final result for the mover.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub obs: Obs,
    pub taken: u8,
    pub best: u8,
    pub ret: f32,
}

pub struct Round {
    /// every decision with more than one legal move, in game order
    pub steps: Vec<Step>,
    pub games: u64,
    /// actions over all games, forced ones included
    pub plies: u64,
    pub draws: u64,
}

/// One self-play game, every seat played the same way. With a network: its
/// best-scoring move, or a uniformly random legal move with probability `eps`
/// (`eps_setup` for the face-up choice). Without one (warm start): the casual heuristic
/// with 25% random moves. Forced moves are played without a record. Returns the
/// number of actions and the winner (-1 for a draw).
pub fn play_one(ru: &Rules, q: Option<&Net>, eps: f32, eps_setup: f32, rng: &mut Rng, out: &mut Vec<Step>) -> (u16, i8) {
    play_one_vs(ru, q, eps, eps_setup, rng, out, None)
}

/// `play_one` with one seat handed to a fixed player (`guest`: the player and its
/// seat). The guest's moves are played as it chooses them and are not recorded, so
/// the network learns only from its own decisions. With `None` this is `play_one`,
/// random numbers included.
pub fn play_one_vs(ru: &Rules, q: Option<&Net>, eps: f32, eps_setup: f32, rng: &mut Rng, out: &mut Vec<Step>, guest: Option<(&dyn Policy, usize)>) -> (u16, i8) {
    let start = out.len();
    let mut s = State::new(ru, rng);
    let mut m = Moves::new();
    let mut sc = [0f32; 72];
    while !s.is_over() {
        s.legal(ru, &mut m);
        if m.n == 1 {
            s.apply(ru, m.a[0], rng);
            continue;
        }
        let me = s.turn as usize;
        if let Some((pol, seat)) = guest {
            if seat == me {
                let a = pol.choose(ru, &s, rng);
                s.apply(ru, a, rng);
                continue;
            }
        }
        let o = Obs::from_state(ru, &s, me);
        let (best, e) = match q {
            Some(net) => {
                net.scores(ru, &o, &m, &mut sc);
                let mut b = 0;
                for i in 1..m.n {
                    if sc[i] > sc[b] || sc[b].is_nan() {
                        b = i;
                    }
                }
                (b, if s.stage == SETUP { eps_setup } else { eps })
            }
            None => {
                let a = heuristic_action(ru, &s);
                (m.as_slice().iter().position(|&x| x == a).unwrap_or(0), 0.25)
            }
        };
        let taken = if rng.f32() < e { rng.below(m.n as u32) as usize } else { best };
        // `ret` carries the seat until the result is known
        out.push(Step { obs: o, taken: taken as u8, best: best as u8, ret: me as f32 });
        s.apply(ru, m.a[taken], rng);
    }
    for st in out[start..].iter_mut() {
        st.ret = s.utility(ru, st.ret as usize);
    }
    (s.ply, s.winner)
}

/// Play `n_games` games on `threads` threads. Game g is seeded from (seed, round, g),
/// and the records come back in game order, so the result does not depend on which
/// thread played which game.
pub fn play_round(ru: &Rules, q: Option<&Net>, n_games: u64, seed: u64, round: u64, eps: f32, eps_setup: f32, threads: usize) -> Round {
    play_round_vs(ru, q, n_games, seed, round, eps, eps_setup, threads, &[])
}

/// `play_round` in which a share of the games has one seat (chosen at random) played
/// by a fixed player: `guests` lists (share of games, player). The shares must sum to
/// at most 1; the rest of the games are plain self-play. Which games get a guest
/// depends on (seed, round, game number) only. With no guests this is `play_round`.
pub fn play_round_vs(ru: &Rules, q: Option<&Net>, n_games: u64, seed: u64, round: u64, eps: f32, eps_setup: f32, threads: usize, guests: &[(f32, &dyn Policy)]) -> Round {
    struct Out {
        steps: Vec<Step>,
        spans: Vec<(u64, usize, usize)>,
        plies: u64,
        draws: u64,
    }
    let threads = threads.clamp(1, MAX_THREADS);
    let outs: Vec<Mutex<Out>> = (0..threads).map(|_| Mutex::new(Out { steps: Vec::new(), spans: Vec::new(), plies: 0, draws: 0 })).collect();
    let next = AtomicU64::new(0);
    let base = mixk(mixk(seed, 0x6A3E_5EED), round);
    par(threads, &|th| {
        let mut guard = outs[th].lock().unwrap();
        let o = &mut *guard;
        loop {
            let g = next.fetch_add(1, Ordering::Relaxed);
            if g >= n_games {
                break;
            }
            let mut rng = Rng::new(mixk(base, g));
            let start = o.steps.len();
            let mut guest = None;
            if !guests.is_empty() {
                // a separate stream, so the game itself is dealt as it would be without guests
                let mut gr = Rng::new(mixk(mixk(base, g), 0x6775_6573_74));
                let mut u = gr.f32();
                for &(share, pol) in guests {
                    if u < share {
                        guest = Some((pol, gr.below(ru.n_players as u32) as usize));
                        break;
                    }
                    u -= share;
                }
            }
            let (plies, winner) = play_one_vs(ru, q, eps, eps_setup, &mut rng, &mut o.steps, guest);
            o.spans.push((g, start, o.steps.len()));
            o.plies += plies as u64;
            if winner < 0 {
                o.draws += 1;
            }
        }
    });
    let outs: Vec<Out> = outs.into_iter().map(|m| m.into_inner().unwrap()).collect();
    let mut order: Vec<(u64, usize, usize, usize)> = Vec::with_capacity(n_games as usize);
    for (th, o) in outs.iter().enumerate() {
        for &(g, a, b) in &o.spans {
            order.push((g, th, a, b));
        }
    }
    order.sort_unstable();
    let mut steps = Vec::with_capacity(outs.iter().map(|o| o.steps.len()).sum());
    for (_, th, a, b) in order {
        steps.extend_from_slice(&outs[th].steps[a..b]);
    }
    Round { steps, games: n_games, plies: outs.iter().map(|o| o.plies).sum(), draws: outs.iter().map(|o| o.draws).sum() }
}

// ------------------------------------------------------------------------- settings

#[derive(Clone, Debug)]
pub struct Cfg {
    /// the 8-card mini-game instead of the house rules
    pub tiny: bool,
    pub players: usize,
    /// stop after this many games ...
    pub games: u64,
    /// ... or after this many seconds, whichever comes first (0 = no time limit).
    /// Time already spent before a `--resume` counts.
    pub secs: f64,
    pub threads: usize,
    /// path prefix of every file the run writes
    pub out: String,
    pub resume: bool,
    pub seed: u64,
    pub trunk: Vec<usize>,
    pub head: usize,
    pub batch: usize,
    pub round_games: u64,
    pub ring: usize,
    pub reuse: f64,
    pub lr: f32,
    pub lr_end: f32,
    pub eps: f32,
    pub eps_end: f32,
    pub eps_setup: f32,
    pub eps_setup_end: f32,
    pub prior_heuristic: bool,
    pub warm_games: u64,
    /// after the warm start: share of games in which one seat is played by the casual
    /// heuristic (0 = plain self-play, the spec's method)
    pub vs_heuristic: f32,
    /// the same for the strategy table of this player count (full game only)
    pub vs_table: f32,
    pub pi_cap: usize,
    pub pi_ratio: f64,
    pub pi_recency: f64,
    pub final_pi_steps: u64,
    /// strength reading every this many games (0 = never)
    pub eval_every: u64,
    pub ckpt_secs: f64,
    pub log_secs: f64,
    pub clip: f32,
    pub quiet: bool,
}

const FLAGS: [&str; 35] = [
    "--rules", "--players", "--games", "--hours", "--secs", "--threads", "--out", "--resume", "--seed", "--trunk", "--head", "--batch",
    "--round-games", "--ring", "--reuse", "--lr", "--lr-end", "--eps", "--eps-end", "--eps-setup", "--eps-setup-end", "--prior",
    "--warm-games", "--pi-cap", "--pi-ratio", "--pi-recency", "--final-pi-steps", "--eval-every", "--ckpt-secs", "--log-secs", "--clip",
    "--quiet", "--bench-secs", "--vs-heuristic", "--vs-table",
];

fn find<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == name {
            return Some(args[i + 1].as_str());
        }
        i += 2;
    }
    None
}

fn set<T: std::str::FromStr>(args: &[String], name: &str, slot: &mut T) -> Result<(), String> {
    if let Some(v) = find(args, name) {
        *slot = v.parse().map_err(|_| format!("bad value for {}: {}", name, v))?;
    }
    Ok(())
}

fn widths(s: &str) -> Result<Vec<usize>, String> {
    let v: Result<Vec<usize>, _> = s.split(',').map(|x| x.trim().parse::<usize>()).collect();
    match v {
        Ok(v) if !v.is_empty() && v.iter().all(|&x| (1..=MAX_WIDTH).contains(&x)) => Ok(v),
        _ => Err(format!("bad layer widths: {} (comma-separated, each 1..={})", s, MAX_WIDTH)),
    }
}

impl Cfg {
    /// The defaults of spec section 5.1.
    pub fn defaults(tiny: bool, players: usize) -> Cfg {
        if tiny {
            Cfg {
                tiny: true,
                players: 2,
                games: 8_000_000,
                secs: 0.0,
                threads: MAX_THREADS,
                out: "strategy/nn/tiny".into(),
                resume: false,
                seed: 1,
                trunk: vec![128, 128],
                head: 64,
                batch: 512,
                round_games: 2000,
                ring: 200_000,
                reuse: 2.0,
                lr: 1e-3,
                lr_end: 1e-4,
                eps: 0.05,
                eps_end: 0.05,
                eps_setup: 0.05,
                eps_setup_end: 0.05,
                prior_heuristic: false,
                warm_games: 0,
                vs_heuristic: 0.0,
                vs_table: 0.0,
                pi_cap: 500_000,
                pi_ratio: 1.0,
                pi_recency: 2.0,
                final_pi_steps: 3000,
                eval_every: 1_000_000,
                ckpt_secs: 600.0,
                log_secs: 30.0,
                clip: 5.0,
                quiet: false,
            }
        } else {
            Cfg {
                tiny: false,
                players,
                games: u64::MAX,
                secs: 4.0 * 3600.0,
                threads: MAX_THREADS,
                out: format!("strategy/nn/{}p", players),
                resume: false,
                seed: 1,
                trunk: vec![256, 256],
                head: 128,
                batch: 1024,
                round_games: 256,
                ring: 1_000_000,
                reuse: 1.0,
                lr: 1e-3,
                lr_end: 1e-4,
                eps: 0.05,
                eps_end: 0.01,
                eps_setup: 0.15,
                eps_setup_end: 0.05,
                prior_heuristic: true,
                warm_games: 200_000,
                vs_heuristic: 0.0,
                vs_table: 0.0,
                pi_cap: 2_000_000,
                pi_ratio: 0.25,
                pi_recency: 2.0,
                final_pi_steps: 3000,
                eval_every: 250_000,
                ckpt_secs: 600.0,
                log_secs: 60.0,
                clip: 5.0,
                quiet: false,
            }
        }
    }

    pub fn rules(&self) -> Rules {
        if self.tiny {
            Rules::tiny()
        } else {
            Rules::house(self.players)
        }
    }

    /// Settings from `--flag value` pairs (the words after the command name). With
    /// `--resume PREFIX` the settings stored in `PREFIX.opt` are the base and flags on
    /// the command line override them.
    pub fn from_args(cli: &[String]) -> Result<Cfg, String> {
        check_flags(cli)?;
        let mut args: Vec<String> = cli.to_vec();
        let resume = find(cli, "--resume").map(|s| s.to_string());
        if let Some(prefix) = &resume {
            let opt = read_opt(&format!("{}.opt", prefix))?;
            args.extend(opt.args);
        }
        let args = &args[..];
        let tiny = match find(args, "--rules") {
            None | Some("house") => false,
            Some("tiny") => true,
            Some(x) => return Err(format!("--rules must be house or tiny, not {}", x)),
        };
        let mut players = 2usize;
        set(args, "--players", &mut players)?;
        if !(2..=MAXP).contains(&players) || (tiny && players != 2) {
            return Err("--players must be 2, 3 or 4 (the mini-game has 2)".into());
        }
        let mut c = Cfg::defaults(tiny, players);
        set(args, "--games", &mut c.games)?;
        // the first of --hours / --secs wins, so the command line beats a stored value
        let mut i = 0;
        while i + 1 < args.len() {
            if args[i] == "--hours" || args[i] == "--secs" {
                let v: f64 = args[i + 1].parse().map_err(|_| format!("bad value for {}: {}", args[i], args[i + 1]))?;
                c.secs = if args[i] == "--hours" { v * 3600.0 } else { v };
                break;
            }
            i += 2;
        }
        set(args, "--threads", &mut c.threads)?;
        set(args, "--out", &mut c.out)?;
        if let Some(prefix) = resume {
            c.out = prefix;
            c.resume = true;
        }
        set(args, "--seed", &mut c.seed)?;
        if let Some(v) = find(args, "--trunk") {
            c.trunk = widths(v)?;
        }
        if let Some(v) = find(args, "--head") {
            let h = widths(v)?;
            if h.len() != 1 {
                return Err("--head takes one width".into());
            }
            c.head = h[0];
        }
        set(args, "--batch", &mut c.batch)?;
        set(args, "--round-games", &mut c.round_games)?;
        set(args, "--ring", &mut c.ring)?;
        set(args, "--reuse", &mut c.reuse)?;
        set(args, "--lr", &mut c.lr)?;
        set(args, "--lr-end", &mut c.lr_end)?;
        set(args, "--eps", &mut c.eps)?;
        // a constant epsilon unless an end value is given
        if find(cli, "--eps").is_some() && find(args, "--eps-end").is_none() {
            c.eps_end = c.eps;
        }
        set(args, "--eps-end", &mut c.eps_end)?;
        set(args, "--eps-setup", &mut c.eps_setup)?;
        if find(cli, "--eps-setup").is_some() && find(args, "--eps-setup-end").is_none() {
            c.eps_setup_end = c.eps_setup;
        }
        set(args, "--eps-setup-end", &mut c.eps_setup_end)?;
        match find(args, "--prior") {
            None => {}
            Some("heuristic") => c.prior_heuristic = true,
            Some("none") => c.prior_heuristic = false,
            Some(x) => return Err(format!("--prior must be heuristic or none, not {}", x)),
        }
        if tiny && c.prior_heuristic {
            return Err("the mini-game is trained with --prior none only (its check must involve no hand-made play)".into());
        }
        set(args, "--warm-games", &mut c.warm_games)?;
        set(args, "--vs-heuristic", &mut c.vs_heuristic)?;
        set(args, "--vs-table", &mut c.vs_table)?;
        if !(c.vs_heuristic >= 0.0 && c.vs_table >= 0.0 && c.vs_heuristic + c.vs_table <= 1.0) {
            return Err("--vs-heuristic and --vs-table are shares of the games: each at least 0, together at most 1".into());
        }
        if tiny && (c.vs_heuristic > 0.0 || c.vs_table > 0.0) {
            return Err("the mini-game is trained by plain self-play only (its check must involve no hand-made play)".into());
        }
        set(args, "--pi-cap", &mut c.pi_cap)?;
        set(args, "--pi-ratio", &mut c.pi_ratio)?;
        set(args, "--pi-recency", &mut c.pi_recency)?;
        set(args, "--final-pi-steps", &mut c.final_pi_steps)?;
        set(args, "--eval-every", &mut c.eval_every)?;
        set(args, "--ckpt-secs", &mut c.ckpt_secs)?;
        set(args, "--log-secs", &mut c.log_secs)?;
        set(args, "--clip", &mut c.clip)?;
        let mut quiet = 0u8;
        set(args, "--quiet", &mut quiet)?;
        c.quiet = quiet != 0;
        if c.games == u64::MAX && !(c.secs > 0.0) {
            return Err("the run needs a budget: --games, --hours or --secs".into());
        }
        if c.threads == 0 || c.threads > MAX_THREADS {
            return Err(format!("--threads must be 1..={}", MAX_THREADS));
        }
        if c.batch == 0 || c.round_games == 0 || c.ring == 0 || c.pi_cap == 0 {
            return Err("--batch, --round-games, --ring and --pi-cap must be positive".into());
        }
        if c.ring > u32::MAX as usize || c.pi_cap > u32::MAX as usize {
            return Err("buffers are limited to 4 billion records".into());
        }
        if !(c.lr > 0.0 && c.lr_end > 0.0 && c.reuse > 0.0 && c.pi_ratio >= 0.0 && c.pi_recency > 0.0) {
            return Err("--lr, --lr-end, --reuse and --pi-recency must be positive".into());
        }
        Ok(c)
    }

    /// The settings as `--flag value` pairs, stored in the `.opt` file for `--resume`.
    fn to_args(&self) -> Vec<String> {
        let j = |v: &[usize]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        let pairs: Vec<(&str, String)> = vec![
            ("--rules", if self.tiny { "tiny".into() } else { "house".into() }),
            ("--players", self.players.to_string()),
            ("--games", self.games.to_string()),
            ("--secs", self.secs.to_string()),
            ("--threads", self.threads.to_string()),
            ("--seed", self.seed.to_string()),
            ("--trunk", j(&self.trunk)),
            ("--head", self.head.to_string()),
            ("--batch", self.batch.to_string()),
            ("--round-games", self.round_games.to_string()),
            ("--ring", self.ring.to_string()),
            ("--reuse", self.reuse.to_string()),
            ("--lr", self.lr.to_string()),
            ("--lr-end", self.lr_end.to_string()),
            ("--eps", self.eps.to_string()),
            ("--eps-end", self.eps_end.to_string()),
            ("--eps-setup", self.eps_setup.to_string()),
            ("--eps-setup-end", self.eps_setup_end.to_string()),
            ("--prior", if self.prior_heuristic { "heuristic".into() } else { "none".into() }),
            ("--warm-games", self.warm_games.to_string()),
            ("--vs-heuristic", self.vs_heuristic.to_string()),
            ("--vs-table", self.vs_table.to_string()),
            ("--pi-cap", self.pi_cap.to_string()),
            ("--pi-ratio", self.pi_ratio.to_string()),
            ("--pi-recency", self.pi_recency.to_string()),
            ("--final-pi-steps", self.final_pi_steps.to_string()),
            ("--eval-every", self.eval_every.to_string()),
            ("--ckpt-secs", self.ckpt_secs.to_string()),
            ("--log-secs", self.log_secs.to_string()),
            ("--clip", self.clip.to_string()),
        ];
        pairs.into_iter().flat_map(|(k, v)| [k.to_string(), v]).collect()
    }

    pub fn q_ckpt(&self) -> String {
        format!("{}.q.ckpt", self.out)
    }
    pub fn pi_ckpt(&self) -> String {
        format!("{}.pi.ckpt", self.out)
    }
    pub fn opt_path(&self) -> String {
        format!("{}.opt", self.out)
    }
    /// finished networks, half precision
    pub fn q_final(&self) -> String {
        format!("{}-q.pnn", self.out)
    }
    pub fn pi_final(&self) -> String {
        format!("{}-pi.pnn", self.out)
    }
}

fn check_flags(args: &[String]) -> Result<(), String> {
    let mut i = 0;
    while i < args.len() {
        if !FLAGS.contains(&args[i].as_str()) {
            return Err(format!("unknown option {}", args[i]));
        }
        if i + 1 >= args.len() {
            return Err(format!("{} needs a value", args[i]));
        }
        i += 2;
    }
    Ok(())
}

// ---------------------------------------------------------------------- checkpoints

/// Version 2 of the training state file: one file holds everything a run resumes
/// from, the two networks included, so a checkpoint is a single atomic rename.
const OPT_MAGIC: [u8; 8] = *b"PALOPT2\0";
/// Version 1 held no networks; they were read from the two `.ckpt` files beside it.
const OPT_MAGIC_V1: [u8; 8] = *b"PALOPT1\0";

fn fnv64(b: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &x in b {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Everything besides the weights that a run needs to carry on.
struct Opt {
    args: Vec<String>,
    games: u64,
    round: u64,
    q_steps: u64,
    pi_steps: u64,
    pi_offered: u64,
    elapsed: f64,
    pi_debt: f64,
    /// per network (Q, PI): Adam step count, first and second moments, flattened
    adam: Vec<(u64, Vec<f32>, Vec<f32>)>,
    /// the Q and the PI network as full-precision weight files (`Net::to_bytes`), taken
    /// at the same moment as everything above. Empty in a version 1 file.
    nets: Vec<Vec<u8>>,
}

fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    let tmp = format!("{}.tmp", path);
    std::fs::write(&tmp, bytes).map_err(|e| format!("{}: {}", tmp, e))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {}", path, e))
}

fn write_opt(path: &str, o: &Opt) -> Result<(), String> {
    let text = o.args.join("\n");
    let mut b = Vec::new();
    b.extend_from_slice(&OPT_MAGIC);
    b.extend_from_slice(&(text.len() as u32).to_le_bytes());
    b.extend_from_slice(text.as_bytes());
    for x in [o.games, o.round, o.q_steps, o.pi_steps, o.pi_offered] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b.extend_from_slice(&o.elapsed.to_le_bytes());
    b.extend_from_slice(&o.pi_debt.to_le_bytes());
    for (t, m, v) in &o.adam {
        b.extend_from_slice(&t.to_le_bytes());
        b.extend_from_slice(&(m.len() as u64).to_le_bytes());
        for x in m.iter().chain(v.iter()) {
            b.extend_from_slice(&x.to_le_bytes());
        }
    }
    for n in &o.nets {
        b.extend_from_slice(&(n.len() as u64).to_le_bytes());
        b.extend_from_slice(n);
    }
    let sum = fnv64(&b);
    b.extend_from_slice(&sum.to_le_bytes());
    write_atomic(path, &b)
}

fn read_opt(path: &str) -> Result<Opt, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {}", path, e))?;
    let bad = || format!("{}: not a valid training state file", path);
    if b.len() < 28 || (b[..8] != OPT_MAGIC && b[..8] != OPT_MAGIC_V1) {
        return Err(bad());
    }
    let with_nets = b[..8] == OPT_MAGIC;
    let body = &b[..b.len() - 8];
    let mut c = [0u8; 8];
    c.copy_from_slice(&b[b.len() - 8..]);
    if u64::from_le_bytes(c) != fnv64(body) {
        return Err(format!("{}: checksum mismatch", path));
    }
    let mut pos = 8usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        if pos + n > body.len() {
            return Err(bad());
        }
        let s = &body[pos..pos + n];
        pos += n;
        Ok(s)
    };
    let u64of = |s: &[u8]| {
        let mut c = [0u8; 8];
        c.copy_from_slice(s);
        u64::from_le_bytes(c)
    };
    let tl = take(4)?;
    let text_len = u32::from_le_bytes([tl[0], tl[1], tl[2], tl[3]]) as usize;
    let text = std::str::from_utf8(take(text_len)?).map_err(|_| bad())?;
    let args: Vec<String> = text.split('\n').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
    let games = u64of(take(8)?);
    let round = u64of(take(8)?);
    let q_steps = u64of(take(8)?);
    let pi_steps = u64of(take(8)?);
    let pi_offered = u64of(take(8)?);
    let elapsed = f64::from_bits(u64of(take(8)?));
    let pi_debt = f64::from_bits(u64of(take(8)?));
    let mut adam = Vec::new();
    for _ in 0..2 {
        let t = u64of(take(8)?);
        let n = u64of(take(8)?) as usize;
        if n > body.len() / 8 {
            return Err(bad());
        }
        let mut mv = Vec::with_capacity(2);
        for _ in 0..2 {
            let raw = take(4 * n)?;
            mv.push(raw.chunks_exact(4).map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])).collect::<Vec<f32>>());
        }
        let v = mv.pop().unwrap();
        let m = mv.pop().unwrap();
        adam.push((t, m, v));
    }
    let mut nets = Vec::new();
    if with_nets {
        for _ in 0..2 {
            let n = u64of(take(8)?) as usize;
            if n > body.len() {
                return Err(bad());
            }
            nets.push(take(n)?.to_vec());
        }
    }
    Ok(Opt { args, games, round, q_steps, pi_steps, pi_offered, elapsed, pi_debt, adam, nets })
}

fn flatten(v: &[Vec<f32>]) -> Vec<f32> {
    v.iter().flat_map(|t| t.iter().cloned()).collect()
}

fn unflatten(flat: &[f32], like: &mut [Vec<f32>]) -> bool {
    if flat.len() != like.iter().map(|t| t.len()).sum::<usize>() {
        return false;
    }
    let mut pos = 0;
    for t in like.iter_mut() {
        let n = t.len();
        t.copy_from_slice(&flat[pos..pos + n]);
        pos += n;
    }
    true
}

// ------------------------------------------------------------------------- the loop

/// What a run did, with the time split between playing and learning.
pub struct TrainOut {
    pub q: Net,
    pub pi: Net,
    /// games played over the whole run, earlier sessions included
    pub games: u64,
    /// games, decisions and seconds of this session only
    pub session_games: u64,
    pub decisions: u64,
    pub secs: f64,
    pub play_secs: f64,
    pub learn_secs: f64,
    pub q_steps: u64,
    pub pi_steps: u64,
    pub q_samples: u64,
    pub pi_samples: u64,
    /// mean losses over the last reporting window
    pub q_loss: f64,
    pub pi_loss: f64,
    pub skipped_steps: u64,
}

/// Exact mini-game exploitability of a PI network with `purify 0.1` (the pre-declared
/// headline), of the same network unpurified, and of a Q network played greedily.
pub fn tiny_exploitability(q: &Net, pi: &Net) -> [(f64, f64, f64); 3] {
    let ru = Rules::tiny();
    let pols = [NnPolicy { net: pi, purify: 0.1, label: String::new() }, NnPolicy { net: pi, purify: 0.0, label: String::new() }, NnPolicy { net: q, purify: 0.0, label: String::new() }];
    let mut res = [(0.0, 0.0, 0.0); 3];
    std::thread::scope(|sc| {
        let hs: Vec<_> = pols
            .iter()
            .map(|pol| {
                let ru = &ru;
                sc.spawn(move || exploitability(ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| pol.strategy(ru, s, m, p)))
            })
            .collect();
        for (i, h) in hs.into_iter().enumerate() {
            res[i] = h.join().unwrap();
        }
    });
    res
}

/// The same three policies as [`tiny_exploitability`], each checked over the whole
/// mini-game tree for use of hidden information (`exact::infoset_check`). The exact
/// exploitability figures are only true numbers if every `mismatches` is zero.
pub fn tiny_infoset_check(q: &Net, pi: &Net) -> [InfoCheck; 3] {
    let ru = Rules::tiny();
    let pols = [NnPolicy { net: pi, purify: 0.1, label: String::new() }, NnPolicy { net: pi, purify: 0.0, label: String::new() }, NnPolicy { net: q, purify: 0.0, label: String::new() }];
    let mut res = [InfoCheck::default(); 3];
    std::thread::scope(|sc| {
        let hs: Vec<_> = pols
            .iter()
            .map(|pol| {
                let ru = &ru;
                sc.spawn(move || infoset_check(ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| pol.strategy(ru, s, m, p)))
            })
            .collect();
        for (i, h) in hs.into_iter().enumerate() {
            res[i] = h.join().unwrap();
        }
    });
    res
}

/// One line saying what [`tiny_infoset_check`] found. It calls the exploitability
/// figures exact only if no policy used hidden information and every answer of every
/// policy was a probability distribution (`InfoCheck::ok`).
pub fn infoset_line(c: &[InfoCheck; 3]) -> String {
    let leak: u64 = c.iter().map(|x| x.mismatches).sum();
    let worst = c.iter().map(|x| x.max_sum_err).fold(0.0, f32::max);
    let verdict = if c.iter().all(|x| x.ok()) {
        format!(". The policies use no hidden information and every answer is a probability distribution (sums within {:.1e} of 1), so the exploitability figures are exact.", worst)
    } else if leak > 0 {
        ". HIDDEN INFORMATION IS BEING USED: the exploitability figures are NOT valid.".to_string()
    } else {
        ". SOME ANSWERS ARE NOT PROBABILITY DISTRIBUTIONS: the exploitability figures are NOT valid.".to_string()
    };
    format!(
        "information-set check: {} decision nodes, {} information sets; nodes where a policy's answer differed from another node the mover cannot tell apart: {} (PI purify 0.1), {} (PI raw), {} (greedy Q); answers that are not a probability distribution (NaN, negative, or not summing to 1): {}, {}, {}{}",
        c[0].nodes, c[0].infosets, c[0].mismatches, c[1].mismatches, c[2].mismatches, c[0].bad_dists, c[1].bad_dists, c[2].bad_dists, verdict
    )
}

fn strength(cfg: &Cfg, ru: &Rules, q: &Net, pi: &Net, table: Option<&Table>) -> String {
    if cfg.tiny {
        let t0 = Instant::now();
        let r = tiny_exploitability(q, pi);
        format!("exact exploitability: PI purify 0.1 {:.4}, PI raw {:.4}, greedy Q {:.4}  ({:.0?})", r[0].0, r[1].0, r[2].0, t0.elapsed())
    } else {
        // one reading per network: greedy Q (the head-to-head candidate) and the
        // averaged policy PI with purify 0.1; match seeds 101 to 104 are used nowhere else
        let cell = |m: crate::eval::MatchResult| {
            let (lo, hi) = m.ci();
            format!("{:.1}% ({:.1}-{:.1})", 100.0 * m.rate(), 100.0 * lo, 100.0 * hi)
        };
        let bp = table.map(|t| TablePolicy { table: t, abs: CoarseAbs, purify: 0.1, label: "table".into() });
        let mut s = String::from("4000 games each:");
        for (i, (name, hero)) in [("greedy Q", NnPolicy { net: q, purify: 0.0, label: "greedy Q".into() }), ("PI purify 0.1", NnPolicy { net: pi, purify: 0.1, label: "PI".into() })].iter().enumerate() {
            let a = play_match(ru, hero, &HeuristicP, 4000, cfg.threads, 101 + 2 * i as u64);
            s.push_str(&format!("{} {} vs casual heuristic {}", if i == 0 { "" } else { ";" }, name, cell(a)));
            match &bp {
                Some(bp) => {
                    let b = play_match(ru, hero, bp, 4000, cfg.threads, 102 + 2 * i as u64);
                    s.push_str(&format!(", vs table {}", cell(b)));
                }
                None => s.push_str(", no table file found"),
            }
        }
        s
    }
}

/// The training loop of spec section 5. A checkpoint is the one file `OUT.opt`
/// (settings, counters, optimiser state and both networks at full precision), replaced
/// by a single rename, so a run killed while saving resumes from the checkpoint before.
/// `OUT.q.ckpt` and `OUT.pi.ckpt` are copies of the two networks for the other
/// commands. At the end the finished networks go to `OUT-q.pnn` and `OUT-pi.pnn` in
/// half precision.
pub fn train(cfg: &Cfg) -> Result<TrainOut, String> {
    let ru = cfg.rules();
    let threads = cfg.threads.clamp(1, MAX_THREADS);
    let say = |s: String| {
        if !cfg.quiet {
            println!("{}", s);
        }
    };
    if let Some(dir) = std::path::Path::new(&cfg.out).parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {}", dir.display(), e))?;
        }
    }

    let mut games = 0u64;
    let mut round = 0u64;
    let mut pi_debt = 0f64;
    let mut elapsed0 = 0f64;
    let mut pi_offered = 0u64;
    let (mut ql, mut pl);
    let (mut q_steps, mut pi_steps) = (0u64, 0u64);
    if cfg.resume {
        let opt = read_opt(&cfg.opt_path())?;
        let (q, p) = if opt.nets.len() == 2 {
            // the state file is the whole checkpoint: weights, optimiser state and
            // counters were written by one rename, so they belong together
            let named = |e: String| format!("{}: {}", cfg.opt_path(), e);
            (Net::from_bytes_for(&opt.nets[0], &ru).map_err(named)?, Net::from_bytes_for(&opt.nets[1], &ru).map_err(named)?)
        } else {
            // version 1: three files written one after another. Refuse a set that a
            // kill between the writes left half old, half new.
            let q = Net::load_for(&cfg.q_ckpt(), &ru)?;
            let p = Net::load_for(&cfg.pi_ckpt(), &ru)?;
            if q.games != opt.games || p.games != opt.games {
                return Err(format!(
                    "{}: the checkpoint files do not belong together ({} holds {} games, {} holds {}, {} holds {}); the run was interrupted while saving and cannot be resumed",
                    cfg.out,
                    cfg.q_ckpt(),
                    q.games,
                    cfg.pi_ckpt(),
                    p.games,
                    cfg.opt_path(),
                    opt.games
                ));
            }
            (q, p)
        };
        if q.kind != KIND_Q || p.kind != KIND_PI || q.trunk != p.trunk || q.head != p.head {
            return Err("checkpoint files do not hold a Q and a PI network of the same shape".into());
        }
        ql = Learner::new(q, threads);
        pl = Learner::new(p, threads);
        for (l, (t, m, v)) in [&mut ql, &mut pl].into_iter().zip(&opt.adam) {
            l.t = *t;
            if !unflatten(m, &mut l.m) || !unflatten(v, &mut l.v) {
                return Err(format!("{}: optimiser state does not fit the networks", cfg.opt_path()));
            }
        }
        games = opt.games;
        round = opt.round;
        q_steps = opt.q_steps;
        pi_steps = opt.pi_steps;
        pi_offered = opt.pi_offered;
        elapsed0 = opt.elapsed;
        pi_debt = opt.pi_debt;
        say(format!(
            "resumed {} at {} games ({:.0} s used). The sample buffers start empty and refill, so the average behind PI restarts from the PI weights.",
            cfg.out, games, elapsed0
        ));
    } else {
        ql = Learner::new(Net::new(KIND_Q, &ru, &cfg.trunk, &[cfg.head], cfg.seed), threads);
        pl = Learner::new(Net::new(KIND_PI, &ru, &cfg.trunk, &[cfg.head], cfg.seed.wrapping_add(1)), threads);
    }
    let table = if cfg.tiny || (cfg.eval_every == 0 && cfg.vs_table == 0.0) { None } else { Table::load(&format!("strategy/blueprint-{}p.bin", cfg.players)).ok() };
    if cfg.vs_table > 0.0 && table.is_none() {
        return Err(format!("--vs-table needs strategy/blueprint-{}p.bin", cfg.players));
    }
    let guest_table = table.as_ref().map(|t| TablePolicy { table: t, abs: CoarseAbs, purify: 0.1, label: "table".into() });
    let mut guests: Vec<(f32, &dyn Policy)> = Vec::new();
    if cfg.vs_heuristic > 0.0 {
        guests.push((cfg.vs_heuristic, &HeuristicP));
    }
    if let (true, Some(t)) = (cfg.vs_table > 0.0, guest_table.as_ref()) {
        guests.push((cfg.vs_table, t));
    }
    say(format!(
        "nn-train: {} rules, {} players, trunk {:?}, head {}, {} weights per network, {} threads, seed {}",
        if cfg.tiny { "tiny" } else { "house" },
        ru.n_players,
        ql.net.trunk,
        ql.net.head[0],
        ql.net.n_weights(),
        threads,
        cfg.seed
    ));
    say(format!(
        "budget: {} games, {}; batch {}, round {} games, Q ring {}, PI reservoir {} (recency {}), reuse {}, pi-ratio {}, prior {}",
        if cfg.games == u64::MAX { "unlimited".to_string() } else { cfg.games.to_string() },
        if cfg.secs > 0.0 { format!("{:.0} s", cfg.secs) } else { "no time limit".into() },
        cfg.batch,
        cfg.round_games,
        cfg.ring,
        cfg.pi_cap,
        cfg.pi_recency,
        cfg.reuse,
        cfg.pi_ratio,
        if cfg.prior_heuristic { format!("heuristic for {} games", cfg.warm_games) } else { "none".into() }
    ));
    if !guests.is_empty() {
        say(format!(
            "NOT plain self-play: after the warm start one seat is played by the casual heuristic in {:.0}% of the games and by the strategy table in {:.0}%; only the network's own decisions are recorded",
            100.0 * cfg.vs_heuristic,
            100.0 * cfg.vs_table
        ));
    }

    let mut ring: Vec<Rec> = Vec::new();
    let mut ring_pos = 0usize;
    let mut res: Reservoir<Rec> = Reservoir::new(cfg.pi_cap, cfg.pi_recency);
    res.offered = pi_offered;
    let mut idx: Vec<u32> = vec![0; cfg.batch];

    let t0 = Instant::now();
    let (mut play_secs, mut learn_secs) = (0f64, 0f64);
    let (mut q_samples, mut pi_samples, mut decisions, mut session_games) = (0u64, 0u64, 0u64, 0u64);
    // reporting window
    let (mut w_ql, mut w_qn, mut w_pl, mut w_pn) = (0f64, 0u64, 0f64, 0u64);
    let (mut w_games, mut w_plies, mut w_draws) = (0u64, 0u64, 0u64);
    let mut w_t = Instant::now();
    let mut last_log = Instant::now();
    let mut last_ckpt = Instant::now();
    let (mut last_q_loss, mut last_pi_loss) = (f64::NAN, f64::NAN);
    let progress_at = |games: u64, elapsed: f64| -> f32 {
        let a = if cfg.games == u64::MAX || cfg.games == 0 { 0.0 } else { games as f64 / cfg.games as f64 };
        let b = if cfg.secs > 0.0 { elapsed / cfg.secs } else { 0.0 };
        a.max(b).clamp(0.0, 1.0) as f32
    };
    let lerp = |a: f32, b: f32, p: f32| a + (b - a) * p;

    macro_rules! checkpoint {
        () => {{
            ql.net.games = games;
            pl.net.games = games;
            let (qb, pb) = (ql.net.to_bytes(DTYPE_F32), pl.net.to_bytes(DTYPE_F32));
            // the two `.ckpt` files are copies for `palace eval --net` and `nn-exact`;
            // a resume reads the state file only
            write_atomic(&cfg.q_ckpt(), &qb)?;
            write_atomic(&cfg.pi_ckpt(), &pb)?;
            write_opt(
                &cfg.opt_path(),
                &Opt {
                    args: cfg.to_args(),
                    games,
                    round,
                    q_steps,
                    pi_steps,
                    pi_offered: res.offered,
                    elapsed: elapsed0 + t0.elapsed().as_secs_f64(),
                    pi_debt,
                    adam: vec![(ql.t, flatten(&ql.m), flatten(&ql.v)), (pl.t, flatten(&pl.m), flatten(&pl.v))],
                    nets: vec![qb, pb],
                },
            )?;
        }};
    }

    loop {
        let elapsed = elapsed0 + t0.elapsed().as_secs_f64();
        if games >= cfg.games || (cfg.secs > 0.0 && elapsed >= cfg.secs) {
            break;
        }
        let p = progress_at(games, elapsed);
        let lr = lerp(cfg.lr, cfg.lr_end, p);
        let eps = lerp(cfg.eps, cfg.eps_end, p);
        let eps_setup = lerp(cfg.eps_setup, cfg.eps_setup_end, p);
        let n_games = cfg.round_games.min(cfg.games - games);
        let warm = cfg.prior_heuristic && games < cfg.warm_games;

        // 1. play
        let tp = Instant::now();
        let r = play_round_vs(&ru, if warm { None } else { Some(&ql.net) }, n_games, cfg.seed, round, eps, eps_setup, threads, if warm { &[] } else { &guests });
        play_secs += tp.elapsed().as_secs_f64();

        // 2. store
        let mut rng = Rng::new(mixk(mixk(cfg.seed, 0x4C45_4152), round));
        for st in &r.steps {
            let rec = Rec { obs: st.obs, act: st.taken, ret: st.ret };
            if ring.len() < cfg.ring {
                ring.push(rec);
            } else {
                ring[ring_pos] = rec;
                ring_pos = (ring_pos + 1) % cfg.ring;
            }
            if !warm {
                res.offer(Rec { obs: st.obs, act: st.best, ret: 0.0 }, &mut rng);
            }
        }
        let new = r.steps.len();
        decisions += new as u64;

        // 3. learn
        let tl = Instant::now();
        let steps = if ring.is_empty() { 0 } else { (cfg.reuse * new as f64 / cfg.batch as f64).ceil() as u64 };
        for _ in 0..steps {
            for i in idx.iter_mut() {
                *i = rng.below(ring.len() as u32);
            }
            w_ql += ql.step(&ru, &ring, &idx, lr, cfg.clip);
            w_qn += 1;
        }
        q_steps += steps;
        q_samples += steps * cfg.batch as u64;
        if !res.items.is_empty() {
            pi_debt += cfg.pi_ratio * steps as f64;
            let n = pi_debt.floor() as u64;
            pi_debt -= n as f64;
            for _ in 0..n {
                for i in idx.iter_mut() {
                    *i = rng.below(res.items.len() as u32);
                }
                w_pl += pl.step(&ru, &res.items, &idx, lr, cfg.clip);
                w_pn += 1;
            }
            pi_steps += n;
            pi_samples += n * cfg.batch as u64;
        }
        learn_secs += tl.elapsed().as_secs_f64();

        let before = games;
        games += n_games;
        session_games += n_games;
        round += 1;
        w_games += r.games;
        w_plies += r.plies;
        w_draws += r.draws;

        // 4. report
        let eval_due = cfg.eval_every > 0 && games / cfg.eval_every > before / cfg.eval_every;
        if eval_due || (cfg.log_secs > 0.0 && last_log.elapsed().as_secs_f64() >= cfg.log_secs) {
            last_q_loss = if w_qn > 0 { w_ql / w_qn as f64 } else { f64::NAN };
            last_pi_loss = if w_pn > 0 { w_pl / w_pn as f64 } else { f64::NAN };
            say(format!(
                "{:>10} games  {:>6.0} s  {:>7.0} games/s  Q loss {:.4}  PI loss {:.4}  eps {:.3}/{:.3}  lr {:.2e}  {:.1} actions/game  {:.1}% drawn  ring {}/{}  reservoir {}/{}{}",
                games,
                elapsed0 + t0.elapsed().as_secs_f64(),
                w_games as f64 / w_t.elapsed().as_secs_f64(),
                last_q_loss,
                last_pi_loss,
                eps,
                eps_setup,
                lr,
                w_plies as f64 / w_games.max(1) as f64,
                100.0 * w_draws as f64 / w_games.max(1) as f64,
                ring.len(),
                cfg.ring,
                res.items.len(),
                cfg.pi_cap,
                if warm { "  (warm start: casual heuristic with 25% random moves)" } else { "" }
            ));
            if eval_due {
                say(format!("{:>10} games  {}", games, strength(cfg, &ru, &ql.net, &pl.net, table.as_ref())));
            }
            w_ql = 0.0;
            w_qn = 0;
            w_pl = 0.0;
            w_pn = 0;
            w_games = 0;
            w_plies = 0;
            w_draws = 0;
            w_t = Instant::now();
            last_log = Instant::now();
        }
        if cfg.ckpt_secs > 0.0 && last_ckpt.elapsed().as_secs_f64() >= cfg.ckpt_secs {
            checkpoint!();
            last_ckpt = Instant::now();
        }
    }
    if w_qn > 0 {
        last_q_loss = w_ql / w_qn as f64;
    }
    if w_pn > 0 {
        last_pi_loss = w_pl / w_pn as f64;
    }

    // 5. finish: extra PI steps on the reservoir, then save
    if !res.items.is_empty() && cfg.final_pi_steps > 0 {
        let tl = Instant::now();
        let mut rng = Rng::new(mixk(mixk(cfg.seed, 0x4C45_4152), u64::MAX));
        let mut sum = 0.0;
        for _ in 0..cfg.final_pi_steps {
            for i in idx.iter_mut() {
                *i = rng.below(res.items.len() as u32);
            }
            sum += pl.step(&ru, &res.items, &idx, cfg.lr_end, cfg.clip);
        }
        pi_steps += cfg.final_pi_steps;
        pi_samples += cfg.final_pi_steps * cfg.batch as u64;
        learn_secs += tl.elapsed().as_secs_f64();
        last_pi_loss = sum / cfg.final_pi_steps as f64;
        say(format!("{} final PI steps on {} stored records: mean loss {:.4}", cfg.final_pi_steps, res.items.len(), last_pi_loss));
    }
    checkpoint!();
    write_atomic(&cfg.q_final(), &ql.net.to_bytes(DTYPE_F16))?;
    write_atomic(&cfg.pi_final(), &pl.net.to_bytes(DTYPE_F16))?;
    let secs = t0.elapsed().as_secs_f64();
    say(format!(
        "done: {} games in total, {} this session in {:.0} s ({:.0} games/s; playing {:.0} s, learning {:.0} s). Saved {} and {}.",
        games,
        session_games,
        secs,
        session_games as f64 / secs.max(1e-9),
        play_secs,
        learn_secs,
        cfg.q_final(),
        cfg.pi_final()
    ));
    if eval_final(cfg) {
        // strength of the files as shipped (half precision)
        let qf = Net::load_for(&cfg.q_final(), &ru)?;
        let pf = Net::load_for(&cfg.pi_final(), &ru)?;
        say(format!("final (half-precision files)  {}", strength(cfg, &ru, &qf, &pf, table.as_ref())));
        if cfg.tiny {
            say(infoset_line(&tiny_infoset_check(&qf, &pf)));
        }
    }
    Ok(TrainOut {
        skipped_steps: ql.skipped + pl.skipped,
        q: ql.net,
        pi: pl.net,
        games,
        session_games,
        decisions,
        secs,
        play_secs,
        learn_secs,
        q_steps,
        pi_steps,
        q_samples,
        pi_samples,
        q_loss: last_q_loss,
        pi_loss: last_pi_loss,
    })
}

fn eval_final(cfg: &Cfg) -> bool {
    cfg.eval_every > 0 && !cfg.quiet
}

// ------------------------------------------------------------------------ benchmark

/// Resident memory of this process in MB, read from `ps` (None if that fails).
pub fn rss_mb() -> Option<f64> {
    let out = std::process::Command::new("ps").args(["-o", "rss=", "-p", &std::process::id().to_string()]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse::<f64>().ok().map(|kb| kb / 1024.0)
}

/// Speed of each part on this machine, for 1 thread and for `cfg.threads`: self-play
/// alone, the learner alone, the cost of starting threads for a step, and the whole
/// loop. `secs` is the time given to each measurement.
pub fn bench(cfg: &Cfg, secs: f64) -> Result<(), String> {
    let ru = cfg.rules();
    let t_max = cfg.threads.clamp(1, MAX_THREADS);
    let q = Net::new(KIND_Q, &ru, &cfg.trunk, &[cfg.head], cfg.seed);
    let pi = Net::new(KIND_PI, &ru, &cfg.trunk, &[cfg.head], cfg.seed + 1);
    println!(
        "nn-bench: {} rules, {} players, trunk {:?}, head {}, {} weights, batch {}; {:.0} s per measurement",
        if cfg.tiny { "tiny" } else { "house" },
        ru.n_players,
        cfg.trunk,
        cfg.head,
        q.n_weights(),
        cfg.batch,
        secs
    );
    let ths: Vec<usize> = if t_max > 1 { vec![1, t_max] } else { vec![1] };

    println!("self-play only (no learning):");
    let mut recs: Vec<Step> = Vec::new();
    let mut modes: Vec<(&str, Option<&Net>)> = vec![("untrained network, epsilon as at the start", Some(&q))];
    if cfg.prior_heuristic {
        modes.push(("warm start: casual heuristic, 25% random", None));
    }
    for (name, net) in &modes {
        for &th in &ths {
            let t0 = Instant::now();
            let (mut g, mut d, mut pl, mut dr, mut round) = (0u64, 0u64, 0u64, 0u64, 0u64);
            while t0.elapsed().as_secs_f64() < secs {
                let r = play_round(&ru, *net, cfg.round_games, cfg.seed, round, cfg.eps, cfg.eps_setup, th);
                g += r.games;
                d += r.steps.len() as u64;
                pl += r.plies;
                dr += r.draws;
                round += 1;
                if recs.len() < 200_000 {
                    recs.extend_from_slice(&r.steps);
                }
            }
            let s = t0.elapsed().as_secs_f64();
            println!(
                "  {:<44} {} thread(s): {:>8.0} games/s  {:>9.0} decisions/s  ({:.1} actions and {:.1} decisions per game, {:.1}% drawn)",
                name,
                th,
                g as f64 / s,
                d as f64 / s,
                pl as f64 / g as f64,
                d as f64 / g as f64,
                100.0 * dr as f64 / g as f64
            );
        }
    }

    println!("learner only, batch {} drawn from {} recorded decisions:", cfg.batch, recs.len());
    let qrecs: Vec<Rec> = recs.iter().map(|s| Rec { obs: s.obs, act: s.taken, ret: s.ret }).collect();
    let prec: Vec<Rec> = recs.iter().map(|s| Rec { obs: s.obs, act: s.best, ret: 0.0 }).collect();
    for (name, net, data) in [("Q ", &q, &qrecs), ("PI", &pi, &prec)] {
        for &th in &ths {
            let mut l = Learner::new(net.clone(), th);
            let mut rng = Rng::new(7);
            let mut idx = vec![0u32; cfg.batch];
            let t0 = Instant::now();
            let mut steps = 0u64;
            while t0.elapsed().as_secs_f64() < secs {
                for i in idx.iter_mut() {
                    *i = rng.below(data.len() as u32);
                }
                l.step(&ru, data, &idx, 1e-4, cfg.clip);
                steps += 1;
            }
            let s = t0.elapsed().as_secs_f64();
            println!("  {} {} thread(s): {:>9.0} samples/s  ({:.2} ms per step, Adam update included)", name, th, steps as f64 * cfg.batch as f64 / s, 1000.0 * s / steps as f64);
        }
    }

    if t_max > 1 {
        let t0 = Instant::now();
        let n = 2000;
        let sink = AtomicU64::new(0);
        for _ in 0..n {
            par(t_max, &|th| {
                sink.fetch_add(th as u64, Ordering::Relaxed);
            });
        }
        println!("starting and joining {} threads: {:.3} ms per step", t_max - 1, 1000.0 * t0.elapsed().as_secs_f64() / n as f64);
    }

    // the whole loop, as at the start of a run; under the house rules once inside the
    // heuristic warm start and once with the (untrained) network playing
    let mut variants: Vec<(&str, bool)> = vec![(if cfg.prior_heuristic { "heuristic warm start (Q steps only)" } else { "network self-play from scratch" }, cfg.prior_heuristic)];
    if cfg.prior_heuristic {
        variants.push(("network self-play from scratch, no warm start", false));
    }
    for (name, prior) in variants {
        println!("whole loop (self-play and learning), {} threads, {:.0} s, {}:", t_max, secs * 2.0, name);
        let dir = std::path::Path::new("target").join(format!("nn-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let mut c = cfg.clone();
        c.out = dir.join("bench").to_string_lossy().into_owned();
        c.resume = false;
        c.games = u64::MAX;
        c.secs = secs * 2.0;
        c.eval_every = 0;
        c.ckpt_secs = 0.0;
        c.log_secs = 0.0;
        c.final_pi_steps = 0;
        c.quiet = true;
        c.prior_heuristic = prior;
        let o = train(&c);
        std::fs::remove_dir_all(&dir).ok();
        let o = o?;
        println!(
            "  {:.0} games/s end to end ({} games, {:.1} decisions and {:.1} training samples per game)",
            o.session_games as f64 / o.secs,
            o.session_games,
            o.decisions as f64 / o.session_games.max(1) as f64,
            (o.q_samples + o.pi_samples) as f64 / o.session_games.max(1) as f64
        );
        println!("  playing {:.1} s: {:.0} games/s, {:.0} decisions/s while playing", o.play_secs, o.session_games as f64 / o.play_secs, o.decisions as f64 / o.play_secs);
        println!(
            "  learning {:.1} s: {:.0} samples/s while learning ({} Q steps, {} PI steps of {})",
            o.learn_secs,
            (o.q_samples + o.pi_samples) as f64 / o.learn_secs.max(1e-9),
            o.q_steps,
            o.pi_steps,
            c.batch
        );
    }
    match rss_mb() {
        Some(mb) => println!("resident memory now: {:.0} MB (for the peak run under `/usr/bin/time -l` and read 'peak memory footprint'; 'maximum resident set size' reads low when the machine is short of memory)", mb),
        None => println!("resident memory: could not read it from ps"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A state file of version 1 holds no networks: a resume reads them from the two
    /// `.ckpt` files, which were written before it one after another. It must still
    /// resume, and must refuse a set whose files come from different checkpoints.
    #[test]
    fn version_1_state_file_resumes_only_with_its_own_networks() {
        let dir = "target/nn-test-v1";
        std::fs::remove_dir_all(dir).ok();
        let cli: Vec<String> = format!("--rules tiny --games 4000 --threads 1 --final-pi-steps 5 --eval-every 0 --quiet 1 --out {}/run", dir).split_whitespace().map(|x| x.to_string()).collect();
        let c = Cfg::from_args(&cli).unwrap();
        let o = train(&c).unwrap();

        // rewrite the state file as version 1
        let mut opt = read_opt(&c.opt_path()).unwrap();
        assert_eq!(opt.nets.len(), 2);
        assert!(Net::from_bytes(&opt.nets[0]).unwrap() == o.q && Net::from_bytes(&opt.nets[1]).unwrap() == o.pi);
        opt.nets.clear();
        write_opt(&c.opt_path(), &opt).unwrap();
        let mut b = std::fs::read(c.opt_path()).unwrap();
        b[..8].copy_from_slice(&OPT_MAGIC_V1);
        let n = b.len() - 8;
        let sum = fnv64(&b[..n]);
        b[n..].copy_from_slice(&sum.to_le_bytes());
        std::fs::write(c.opt_path(), &b).unwrap();
        assert!(read_opt(&c.opt_path()).unwrap().nets.is_empty());

        let resume: Vec<String> = format!("--resume {}/run --quiet 1", dir).split_whitespace().map(|x| x.to_string()).collect();
        let r = Cfg::from_args(&resume).unwrap();
        let o2 = train(&r).unwrap();
        assert!(o2.games == 4000 && o2.session_games == 0 && o2.q == o.q && o2.pi == o.pi);
        // that run saved in the current format again
        assert_eq!(read_opt(&c.opt_path()).unwrap().nets.len(), 2);

        // version 1 again, with a Q file from another moment of the run
        std::fs::write(c.opt_path(), &b).unwrap();
        let mut q = o.q.clone();
        q.games += 2000;
        std::fs::write(c.q_ckpt(), q.to_bytes(DTYPE_F32)).unwrap();
        match train(&r) {
            Err(e) => assert!(e.contains("do not belong together"), "{}", e),
            Ok(_) => panic!("a torn version 1 checkpoint was accepted"),
        }
        std::fs::remove_dir_all(dir).ok();
    }
}
