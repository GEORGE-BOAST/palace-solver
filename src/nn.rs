//! The network: shape, forward pass, weight file and a player that uses it.
//! See docs/neural-solver-spec.md, section 4.
//!
//! ```text
//! h1 = relu(b1 + sum over active position inputs i of v_i * W1[i])
//! h2 = relu(b2 + h1 * W2)            (any number of trunk layers)
//! zs = bz + h_last * Wz              (once per decision)
//! for each legal move a:
//!     f   = relu(zs + sum over active move inputs k of v_k * Wa[k])
//!     out = bo + f . wo
//! ```
//!
//! A Q network's output is the predicted final result for the player to move; a PI
//! network's output is a logit over the legal moves. Every matrix is stored input-major
//! (`W[i]` is the row of outgoing weights of input i), so the forward pass is
//! `out += a_i * W[i]`, skipping inputs that are zero.
//!
//! No heap allocation per call and no `unsafe`; scratch space is on the stack. The
//! forward path compiles for wasm32 (`Net::from_bytes` is the entry point there).
use crate::engine::*;
use crate::obs::{encode_action, encode_state, state_dim, Obs, Sparse, ACT_DIM, FEAT_VERSION};
use crate::policy::Policy;

pub const KIND_Q: u8 = 0;
pub const KIND_PI: u8 = 1;
pub const DTYPE_F32: u8 = 0;
pub const DTYPE_F16: u8 = 1;
/// widest layer the stack scratch space allows
pub const MAX_WIDTH: usize = 512;
pub const FORMAT_VERSION: u16 = 1;
const MAGIC: [u8; 8] = *b"PALNN1\0\0";
const HEADER: usize = 36;

#[derive(Clone, Debug, PartialEq)]
pub struct Net {
    pub kind: u8,
    pub n_players: u8,
    pub rules_hash: u32,
    pub state_dim: usize,
    /// widths of the trunk layers
    pub trunk: Vec<usize>,
    /// widths of the head layers (exactly one in version 1)
    pub head: Vec<usize>,
    /// self-play games this network was trained on
    pub games: u64,
    /// trunk weights: `w[l]` is `[inputs of layer l][trunk[l]]`, row per input
    pub w: Vec<Vec<f32>>,
    /// trunk biases
    pub b: Vec<Vec<f32>>,
    /// `[last trunk width][head[0]]`
    pub wz: Vec<f32>,
    pub bz: Vec<f32>,
    /// `[ACT_DIM][head[0]]`
    pub wa: Vec<f32>,
    /// `[head[0]]`
    pub wo: Vec<f32>,
    /// one value
    pub bo: Vec<f32>,
}

/// FNV-1a (32-bit) over every `Rules` field except `track_obs`.
pub fn rules_hash(ru: &Rules) -> u32 {
    let mut bytes = [0u8; 32];
    let mut n = 0;
    let mut put = |x: u8| {
        bytes[n] = x;
        n += 1;
    };
    put(ru.n_players as u8);
    put(ru.hand_size);
    put(ru.n_up);
    put(ru.n_down);
    for r in 0..NR {
        put(ru.deck[r]);
    }
    for f in [ru.reset2, ru.invis3, ru.burn10, ru.seven_low, ru.four_burn, ru.voluntary_pickup, ru.swap, ru.last_up_with_hand] {
        put(f as u8);
    }
    put(ru.max_plies as u8);
    put((ru.max_plies >> 8) as u8);
    put(ru.random_start as u8);
    let mut h: u32 = 0x811C_9DC5;
    for &x in &bytes[..n] {
        h = (h ^ x as u32).wrapping_mul(0x0100_0193);
    }
    h
}

fn fnv64(b: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &x in b {
        h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// f32 to IEEE half, round to nearest even. Finite values too large for a half are
/// clamped to the largest finite half (never to infinity).
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 112;
    if e >= 31 {
        return sign | 0x7BFF;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let mut h = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && h & 1 == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    if h >= 0x7C00 {
        h = 0x7BFF;
    }
    sign | h as u16
}

/// IEEE half to f32 (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 31) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        // zero or subnormal: man * 2^-24, exact in f32
        (man as f32 * (1.0 / 16_777_216.0)).to_bits()
    } else if exp == 31 {
        0x7F80_0000 | (man << 13)
    } else {
        ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(sign | bits)
}

/// `out[j] += a * row[j]`
#[inline]
fn axpy(out: &mut [f32], a: f32, row: &[f32]) {
    for (o, &w) in out.iter_mut().zip(row) {
        *o += a * w;
    }
}

/// Softmax over `x` in place. If the inputs are not finite the result is 1 on the first
/// largest finite entry (or on entry 0).
pub fn softmax(x: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    let mut arg = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > mx {
            mx = v;
            arg = i;
        }
    }
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    if sum.is_finite() && sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    } else {
        for v in x.iter_mut() {
            *v = 0.0;
        }
        if !x.is_empty() {
            x[arg] = 1.0;
        }
    }
}

impl Net {
    /// A freshly initialised network for these rules: uniform +/- sqrt(6 / fan-in), with
    /// fan-in taken as 64 for the sparse first layer and 8 for the move inputs; the
    /// output weights are scaled by 0.1; biases are zero.
    pub fn new(kind: u8, ru: &Rules, trunk: &[usize], head: &[usize], seed: u64) -> Net {
        assert!(kind == KIND_Q || kind == KIND_PI, "unknown network kind");
        assert!((2..=MAXP).contains(&ru.n_players), "2 to 4 players");
        assert!(!trunk.is_empty() && trunk.len() <= 255, "at least one trunk layer");
        assert!(head.len() == 1, "version 1 has exactly one head layer");
        assert!(trunk.iter().chain(head).all(|&x| (1..=MAX_WIDTH).contains(&x)), "layer widths must be 1..={}", MAX_WIDTH);
        let sd = state_dim(ru.n_players);
        let mut rng = Rng::new(seed ^ 0x4E4E_5745_4947_4854);
        let mut uni = |n: usize, fan_in: f32, scale: f32| -> Vec<f32> {
            let lim = (6.0 / fan_in).sqrt() * scale;
            (0..n).map(|_| (rng.f32() * 2.0 - 1.0) * lim).collect()
        };
        let mut w = Vec::new();
        let mut b = Vec::new();
        let mut inp = sd;
        for (l, &t) in trunk.iter().enumerate() {
            let fan = if l == 0 { 64.0 } else { inp as f32 };
            w.push(uni(inp * t, fan, 1.0));
            b.push(vec![0.0; t]);
            inp = t;
        }
        let h = head[0];
        let wz = uni(inp * h, inp as f32, 1.0);
        let wa = uni(ACT_DIM * h, 8.0, 1.0);
        let wo = uni(h, h as f32, 0.1);
        Net {
            kind,
            n_players: ru.n_players as u8,
            rules_hash: rules_hash(ru),
            state_dim: sd,
            trunk: trunk.to_vec(),
            head: head.to_vec(),
            games: 0,
            w,
            b,
            wz,
            bz: vec![0.0; h],
            wa,
            wo,
            bo: vec![0.0; 1],
        }
    }

    /// Every tensor in file order: W1, b1, ..., WT, bT, Wz, bz, Wa, wo, bo.
    pub fn tensors(&self) -> Vec<&[f32]> {
        let mut v: Vec<&[f32]> = Vec::with_capacity(2 * self.w.len() + 5);
        for (w, b) in self.w.iter().zip(&self.b) {
            v.push(w);
            v.push(b);
        }
        v.push(&self.wz);
        v.push(&self.bz);
        v.push(&self.wa);
        v.push(&self.wo);
        v.push(&self.bo);
        v
    }

    /// The same list, writable (for the trainer).
    pub fn tensors_mut(&mut self) -> Vec<&mut [f32]> {
        let mut v: Vec<&mut [f32]> = Vec::with_capacity(2 * self.w.len() + 5);
        for (w, b) in self.w.iter_mut().zip(self.b.iter_mut()) {
            v.push(w);
            v.push(b);
        }
        v.push(&mut self.wz);
        v.push(&mut self.bz);
        v.push(&mut self.wa);
        v.push(&mut self.wo);
        v.push(&mut self.bo);
        v
    }

    pub fn n_weights(&self) -> usize {
        self.tensors().iter().map(|t| t.len()).sum()
    }

    /// Was this network made for these rules (rules hash and player count)?
    pub fn matches(&self, ru: &Rules) -> bool {
        self.n_players as usize == ru.n_players && self.rules_hash == rules_hash(ru)
    }

    /// The position part: runs the trunk on a sparse position vector and writes the
    /// head pre-activation `zs` (length `head[0]`). Done once per decision.
    pub fn trunk_forward(&self, sp: &Sparse, zs: &mut [f32]) {
        // `x` holds pre-activations; the ReLU is the `a > 0.0` test on the way out
        let mut bx = [0f32; MAX_WIDTH];
        let mut by = [0f32; MAX_WIDTH];
        let (mut x, mut y) = (&mut bx, &mut by);
        let t0 = self.trunk[0];
        x[..t0].copy_from_slice(&self.b[0]);
        for k in 0..sp.n {
            let i = sp.idx[k] as usize;
            axpy(&mut x[..t0], sp.val[k], &self.w[0][i * t0..(i + 1) * t0]);
        }
        let mut nin = t0;
        for l in 1..self.trunk.len() {
            let t = self.trunk[l];
            y[..t].copy_from_slice(&self.b[l]);
            let w = &self.w[l];
            for i in 0..nin {
                let a = x[i];
                if a > 0.0 {
                    axpy(&mut y[..t], a, &w[i * t..(i + 1) * t]);
                }
            }
            std::mem::swap(&mut x, &mut y);
            nin = t;
        }
        let h = self.head[0];
        let zs = &mut zs[..h];
        zs.copy_from_slice(&self.bz);
        for i in 0..nin {
            let a = x[i];
            if a > 0.0 {
                axpy(zs, a, &self.wz[i * h..(i + 1) * h]);
            }
        }
    }

    /// The move part: output for one move given `zs` from `trunk_forward`.
    #[inline]
    pub fn head_forward(&self, zs: &[f32], act: &Sparse) -> f32 {
        let h = self.head[0];
        let mut f = [0f32; MAX_WIDTH];
        let f = &mut f[..h];
        f.copy_from_slice(&zs[..h]);
        for k in 0..act.n {
            let i = act.idx[k] as usize;
            axpy(f, act.val[k], &self.wa[i * h..(i + 1) * h]);
        }
        let mut acc = [0f32; 8];
        let mut fc = f.chunks_exact(8);
        let mut wc = self.wo.chunks_exact(8);
        for (a, w) in (&mut fc).zip(&mut wc) {
            for j in 0..8 {
                acc[j] += a[j].max(0.0) * w[j];
            }
        }
        let mut out = self.bo[0];
        for (a, w) in fc.remainder().iter().zip(wc.remainder()) {
            out += a.max(0.0) * w;
        }
        out + ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
    }

    /// Raw output for each move in `m` (Q values or PI logits) into `out[..m.n]`.
    /// One trunk pass, one small head pass per move.
    pub fn scores(&self, ru: &Rules, o: &Obs, m: &Moves, out: &mut [f32; 72]) {
        assert!(o.n_players == self.n_players && ru.n_players == self.n_players as usize, "network is for a different number of players");
        let mut sp = Sparse::new();
        encode_state(ru, o, &mut sp);
        let mut zs = [0f32; MAX_WIDTH];
        self.trunk_forward(&sp, &mut zs);
        for (i, &a) in m.as_slice().iter().enumerate() {
            encode_action(ru, o, a, &mut sp);
            out[i] = self.head_forward(&zs, &sp);
        }
    }

    /// Serialise as a `PALNN1` file; `dtype` 0 = f32 (bit-exact), 1 = IEEE half.
    pub fn to_bytes(&self, dtype: u8) -> Vec<u8> {
        assert!(dtype == DTYPE_F32 || dtype == DTYPE_F16, "dtype must be 0 (f32) or 1 (f16)");
        let width = if dtype == DTYPE_F32 { 4 } else { 2 };
        let mut v = Vec::with_capacity(HEADER + 2 * (self.trunk.len() + self.head.len()) + width * self.n_weights() + 8);
        v.extend_from_slice(&MAGIC);
        v.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        v.extend_from_slice(&FEAT_VERSION.to_le_bytes());
        v.push(self.kind);
        v.push(self.n_players);
        v.push(dtype);
        v.push(self.trunk.len() as u8);
        v.push(self.head.len() as u8);
        v.extend_from_slice(&[0, 0, 0]);
        v.extend_from_slice(&self.rules_hash.to_le_bytes());
        v.extend_from_slice(&(self.state_dim as u16).to_le_bytes());
        v.extend_from_slice(&(ACT_DIM as u16).to_le_bytes());
        v.extend_from_slice(&self.games.to_le_bytes());
        for &x in self.trunk.iter().chain(&self.head) {
            v.extend_from_slice(&(x as u16).to_le_bytes());
        }
        for t in self.tensors() {
            for &x in t {
                if dtype == DTYPE_F32 {
                    v.extend_from_slice(&x.to_le_bytes());
                } else {
                    v.extend_from_slice(&f32_to_f16(x).to_le_bytes());
                }
            }
        }
        let sum = fnv64(&v);
        v.extend_from_slice(&sum.to_le_bytes());
        v
    }

    /// Parse a `PALNN1` file. Checks magic, versions, dimensions against the feature
    /// layout, exact length and checksum; returns `Err` (never panics) on bad input.
    /// It cannot check the rules: use `from_bytes_for` or `matches` for that.
    pub fn from_bytes(b: &[u8]) -> Result<Net, String> {
        if b.len() < HEADER + 8 {
            return Err("weight file too short".into());
        }
        if b[..8] != MAGIC {
            return Err("not a PALNN1 weight file".into());
        }
        let u16at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        if u16at(8) != FORMAT_VERSION {
            return Err(format!("weight file format version {} (this build reads {})", u16at(8), FORMAT_VERSION));
        }
        if u16at(10) != FEAT_VERSION {
            return Err(format!("feature layout version {} (this build uses {})", u16at(10), FEAT_VERSION));
        }
        let (kind, n_players, dtype, nt, nh) = (b[12], b[13], b[14], b[15] as usize, b[16] as usize);
        if kind != KIND_Q && kind != KIND_PI {
            return Err(format!("unknown network kind {}", kind));
        }
        if !(2..=MAXP as u8).contains(&n_players) {
            return Err(format!("bad player count {}", n_players));
        }
        if dtype != DTYPE_F32 && dtype != DTYPE_F16 {
            return Err(format!("unsupported weight type {}", dtype));
        }
        if nt == 0 || nh != 1 {
            return Err(format!("unsupported shape: {} trunk and {} head layers", nt, nh));
        }
        if b[17..20] != [0, 0, 0] {
            return Err("reserved header bytes are not zero".into());
        }
        let rules_hash = u32::from_le_bytes([b[20], b[21], b[22], b[23]]);
        let sd = u16at(24) as usize;
        if sd != state_dim(n_players as usize) {
            return Err(format!("position width {} does not fit {} players (expected {})", sd, n_players, state_dim(n_players as usize)));
        }
        if u16at(26) as usize != ACT_DIM {
            return Err(format!("move width {} (expected {})", u16at(26), ACT_DIM));
        }
        let mut g = [0u8; 8];
        g.copy_from_slice(&b[28..36]);
        let games = u64::from_le_bytes(g);
        let wend = HEADER + 2 * (nt + nh);
        if b.len() < wend + 8 {
            return Err("weight file truncated".into());
        }
        let mut widths = Vec::with_capacity(nt + nh);
        for k in 0..nt + nh {
            let x = u16at(HEADER + 2 * k) as usize;
            if x == 0 || x > MAX_WIDTH {
                return Err(format!("layer width {} out of range 1..={}", x, MAX_WIDTH));
            }
            widths.push(x);
        }
        let trunk = widths[..nt].to_vec();
        let head = widths[nt..].to_vec();
        let h = head[0];
        // tensor sizes in file order
        let mut sizes = Vec::with_capacity(2 * nt + 5);
        let mut inp = sd;
        for &t in &trunk {
            sizes.push(inp * t);
            sizes.push(t);
            inp = t;
        }
        sizes.extend_from_slice(&[inp * h, h, ACT_DIM * h, h, 1]);
        let width = if dtype == DTYPE_F32 { 4 } else { 2 };
        let n_weights: usize = sizes.iter().sum();
        let want = wend + width * n_weights + 8;
        if b.len() != want {
            return Err(format!("weight file is {} bytes, expected {}", b.len(), want));
        }
        let mut c = [0u8; 8];
        c.copy_from_slice(&b[want - 8..]);
        if u64::from_le_bytes(c) != fnv64(&b[..want - 8]) {
            return Err("weight file checksum mismatch".into());
        }
        let mut pos = wend;
        let mut ts: Vec<Vec<f32>> = Vec::with_capacity(sizes.len());
        for &n in &sizes {
            let mut t = Vec::with_capacity(n);
            if dtype == DTYPE_F32 {
                for ch in b[pos..pos + 4 * n].chunks_exact(4) {
                    t.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
            } else {
                for ch in b[pos..pos + 2 * n].chunks_exact(2) {
                    t.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
            pos += width * n;
            ts.push(t);
        }
        let mut it = ts.into_iter();
        let mut w = Vec::with_capacity(nt);
        let mut bs = Vec::with_capacity(nt);
        for _ in 0..nt {
            w.push(it.next().unwrap());
            bs.push(it.next().unwrap());
        }
        let wz = it.next().unwrap();
        let bz = it.next().unwrap();
        let wa = it.next().unwrap();
        let wo = it.next().unwrap();
        let bo = it.next().unwrap();
        Ok(Net { kind, n_players, rules_hash, state_dim: sd, trunk, head, games, w, b: bs, wz, bz, wa, wo, bo })
    }

    /// `from_bytes`, then refuse a network made for other rules or another player count.
    pub fn from_bytes_for(b: &[u8], ru: &Rules) -> Result<Net, String> {
        let net = Net::from_bytes(b)?;
        if net.n_players as usize != ru.n_players {
            return Err(format!("network is for {} players, the game has {}", net.n_players, ru.n_players));
        }
        if !net.matches(ru) {
            return Err("network was trained under different rules (rules hash mismatch)".into());
        }
        Ok(net)
    }

    pub fn load(path: &str) -> Result<Net, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {}", path, e))?;
        Net::from_bytes(&b).map_err(|e| format!("{}: {}", path, e))
    }

    pub fn load_for(path: &str, ru: &Rules) -> Result<Net, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {}", path, e))?;
        Net::from_bytes_for(&b, ru).map_err(|e| format!("{}: {}", path, e))
    }

    pub fn save(&self, path: &str, dtype: u8) -> std::io::Result<()> {
        std::fs::write(path, self.to_bytes(dtype))
    }
}

/// Plays from a network. A Q network plays its best-scoring move; a PI network samples
/// from its softmax after dropping probabilities below `purify`.
pub struct NnPolicy<'a> {
    pub net: &'a Net,
    pub purify: f32,
    pub label: String,
}

impl<'a> NnPolicy<'a> {
    /// Fills `m` with `State::legal` and `p[..m.n]` with the probability of each move
    /// (the same shape as `TablePolicy::strategy`). With one legal move the network is
    /// not called. Q net: 1 on the best-scoring move (lowest index on ties). PI net:
    /// softmax, then probabilities below min(purify, max) are set to zero and the rest
    /// renormalised.
    pub fn strategy(&self, ru: &Rules, s: &State, m: &mut Moves, p: &mut [f32; 72]) {
        s.legal(ru, m);
        let n = m.n;
        if n <= 1 {
            p[0] = 1.0;
            return;
        }
        let o = Obs::from_state(ru, s, s.turn as usize);
        self.net.scores(ru, &o, m, p);
        if self.net.kind == KIND_Q {
            let mut best = 0;
            for i in 1..n {
                if p[i] > p[best] || p[best].is_nan() {
                    best = i;
                }
            }
            for x in p[..n].iter_mut() {
                *x = 0.0;
            }
            p[best] = 1.0;
            return;
        }
        softmax(&mut p[..n]);
        if self.purify > 0.0 {
            let mx = p[..n].iter().cloned().fold(0.0, f32::max);
            let thr = self.purify.min(mx);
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
}

impl<'a> Policy for NnPolicy<'a> {
    fn choose(&self, ru: &Rules, s: &State, rng: &mut Rng) -> Action {
        let mut m = Moves::new();
        let mut p = [0f32; 72];
        self.strategy(ru, s, &mut m, &mut p);
        if m.n == 1 {
            return m.a[0];
        }
        if self.net.kind == KIND_Q {
            return m.a[p[..m.n].iter().position(|&x| x > 0.0).unwrap_or(0)];
        }
        m.a[rng.sample(&p[..m.n])]
    }
    fn name(&self) -> String {
        self.label.clone()
    }
}
