//! What one player can see, and how it is turned into network inputs.
//!
//! `Obs::from_state` is the only function in the neural code that reads `engine::State`.
//! Everything downstream (legal moves, feature encoders, the network, replay buffers)
//! works from `Obs`, so nothing the player cannot see can reach the network. The layout
//! is specified in docs/neural-solver-spec.md, section 3; any change to it must bump
//! `FEAT_VERSION`.
//!
//! This file must compile for wasm32: no threads, no clocks, no file access.
use crate::abs::{mixk, Abstraction};
use crate::engine::*;

pub const FEAT_VERSION: u16 = 1;
/// width of a move's feature vector
pub const ACT_DIM: usize = 106;
/// most non-zero entries a `Sparse` can hold (the encoders emit at most about 210)
pub const SPARSE_CAP: usize = 256;

const OWN_W: usize = 169;
const OPP_W: usize = 122;
const SHARED_W: usize = 187;

/// Width of the position feature vector: 478 / 600 / 722 for 2 / 3 / 4 players.
pub fn state_dim(n_players: usize) -> usize {
    OWN_W + OPP_W * (n_players - 1) + SHARED_W
}

/// Everything the player `me` can see at a decision. Card vectors are in
/// `engine::pack` format (4 bits per rank).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Obs {
    pub hand: u64,
    pub up: u64,
    /// own hand cards the others have seen
    pub known: u64,
    /// slot j-1 describes seat (me + j) % n
    pub opp_up: [u64; MAXP - 1],
    pub opp_known: [u64; MAXP - 1],
    pub pile: u64,
    pub burned: u64,
    /// `ru.max_plies - s.ply`
    pub plies_left: u16,
    pub opp_hand_n: [u8; MAXP - 1],
    pub opp_down_n: [u8; MAXP - 1],
    pub n_players: u8,
    pub setup: bool,
    pub down_n: u8,
    pub top: i8,
    pub eff: i8,
    pub run: u8,
    pub deck_n: u8,
    /// SETUP with a fixed starting seat: where the starter sits relative to me,
    /// `(0 - me) mod n`; otherwise -1
    pub start_rel: i8,
}

#[inline]
fn total(c: &[u8; NR]) -> u32 {
    c.iter().map(|&x| x as u32).sum()
}

impl Obs {
    /// The only reader of `State` in the neural code. Reads nothing `me` cannot see:
    /// never `pool`, never another player's `hand`, and in SETUP nothing about the
    /// other seats at all (their face-up choices are stored in `State` but not yet shown).
    pub fn from_state(ru: &Rules, s: &State, me: usize) -> Obs {
        let n = ru.n_players;
        let setup = s.stage == SETUP;
        let mut o = Obs {
            hand: pack(&s.hand[me]),
            up: pack(&s.up[me]),
            known: pack(&s.known[me]),
            opp_up: [0; MAXP - 1],
            opp_known: [0; MAXP - 1],
            pile: 0,
            burned: 0,
            plies_left: ru.max_plies.saturating_sub(s.ply),
            opp_hand_n: [0; MAXP - 1],
            opp_down_n: [0; MAXP - 1],
            n_players: n as u8,
            setup,
            down_n: s.down_n[me],
            top: -1,
            eff: -1,
            run: 0,
            deck_n: s.deck_n,
            start_rel: -1,
        };
        if setup {
            if !ru.random_start {
                o.start_rel = ((n - me % n) % n) as i8;
            }
            return o;
        }
        for j in 1..n {
            let q = (me + j) % n;
            o.opp_up[j - 1] = pack(&s.up[q]);
            o.opp_known[j - 1] = pack(&s.known[q]);
            o.opp_hand_n[j - 1] = s.hand_n[q];
            o.opp_down_n[j - 1] = s.down_n[q];
        }
        o.pile = pack(&s.pile);
        o.burned = pack(&s.burned);
        o.top = s.top;
        o.eff = s.eff;
        o.run = s.run;
        o
    }

    /// The `State::can_play` rule, from the rank to beat.
    #[inline]
    pub fn can_play(&self, ru: &Rules, r: usize) -> bool {
        if self.eff < 0 || ru.is_special(r) {
            return true;
        }
        let e = self.eff as usize;
        if ru.seven_low && e == R7 {
            r <= R7
        } else {
            r >= e
        }
    }

    /// The legal moves of the player this observation belongs to, who must be the
    /// player to move: the same list in the same order as `State::legal`.
    pub fn legal(&self, ru: &Rules, out: &mut Moves) {
        out.clear();
        let h = unpack(self.hand);
        if self.setup {
            let mut cur = [0u8; NR];
            gen_subsets(&h, 0, ru.n_up, &mut cur, out);
            return;
        }
        let hand_n = total(&h);
        let u = unpack(self.up);
        if hand_n > 0 {
            for r in 0..NR {
                if h[r] > 0 && self.can_play(ru, r) {
                    for n in 1..=h[r] {
                        out.push(Action::Play { rank: r as u8, n, up: 0 });
                    }
                    if ru.last_up_with_hand && self.deck_n == 0 && h[r] as u32 == hand_n {
                        for k in 1..=u[r] {
                            out.push(Action::Play { rank: r as u8, n: h[r], up: k });
                        }
                    }
                }
            }
            if self.pile != 0 && (ru.voluntary_pickup || out.n == 0) {
                out.push(Action::Pickup);
            }
        } else if self.up != 0 {
            for r in 0..NR {
                if u[r] > 0 && self.can_play(ru, r) {
                    for n in 1..=u[r] {
                        out.push(Action::Play { rank: r as u8, n: 0, up: n });
                    }
                }
            }
            if out.n == 0 {
                for r in 0..NR {
                    if u[r] > 0 {
                        out.push(Action::PickupTake(r as u8));
                    }
                }
            }
        } else if self.down_n > 0 {
            out.push(Action::Flip);
        }
    }

    /// Cards this player has not seen, per rank, from visible fields only: the deck
    /// minus own hand and face-up cards, everyone's face-up cards, the pile, the burned
    /// cards and the opponents' hand cards that were seen being picked up.
    pub fn unseen(&self, ru: &Rules) -> [u8; NR] {
        let mut seen = [0u8; NR];
        let mut add = |x: u64| {
            let c = unpack(x);
            for r in 0..NR {
                seen[r] += c[r];
            }
        };
        add(self.hand);
        add(self.up);
        add(self.pile);
        add(self.burned);
        for j in 0..MAXP - 1 {
            add(self.opp_up[j]);
            add(self.opp_known[j]);
        }
        let mut un = [0u8; NR];
        for r in 0..NR {
            un[r] = ru.deck[r].saturating_sub(seen[r]);
        }
        un
    }

    /// 64-bit hash of every field.
    pub fn key(&self) -> u64 {
        let mut h = mixk(0x0B5E_17AB, self.hand);
        h = mixk(h, self.up);
        h = mixk(h, self.known);
        for j in 0..MAXP - 1 {
            h = mixk(h, self.opp_up[j]);
            h = mixk(h, self.opp_known[j]);
            h = mixk(h, ((self.opp_hand_n[j] as u64) << 8) | self.opp_down_n[j] as u64);
        }
        h = mixk(h, self.pile);
        h = mixk(h, self.burned);
        h = mixk(h, ((self.plies_left as u64) << 16) | ((self.n_players as u64) << 8) | self.setup as u64);
        h = mixk(
            h,
            ((self.down_n as u64) << 40)
                | (((self.top as u8) as u64) << 32)
                | (((self.eff as u8) as u64) << 24)
                | ((self.run as u64) << 16)
                | ((self.deck_n as u64) << 8)
                | (self.start_rel as u8) as u64,
        );
        h
    }
}

/// All ways to choose `left` cards from `h[r..]` (the same order as the engine's set-up list).
fn gen_subsets(h: &[u8; NR], r: usize, left: u8, cur: &mut [u8; NR], out: &mut Moves) {
    if left == 0 {
        out.push(Action::SetUp(pack(cur)));
        return;
    }
    if r == NR {
        return;
    }
    let rest: u8 = h[r..].iter().sum();
    if rest < left {
        return;
    }
    for k in (0..=h[r].min(left)).rev() {
        cur[r] = k;
        gen_subsets(h, r + 1, left - k, cur, out);
    }
    cur[r] = 0;
}

/// Sparse feature vector: `n` entries, indices strictly increasing.
#[derive(Clone)]
pub struct Sparse {
    pub n: usize,
    pub idx: [u16; SPARSE_CAP],
    pub val: [f32; SPARSE_CAP],
}
impl Sparse {
    pub fn new() -> Sparse {
        Sparse { n: 0, idx: [0; SPARSE_CAP], val: [0.0; SPARSE_CAP] }
    }
    #[inline]
    pub fn clear(&mut self) {
        self.n = 0;
    }
    #[inline]
    fn push(&mut self, i: usize, v: f32) {
        self.idx[self.n] = i as u16;
        self.val[self.n] = v;
        self.n += 1;
    }
    #[inline]
    fn flag(&mut self, i: usize, on: bool) {
        if on {
            self.push(i, 1.0);
        }
    }
    /// Write the vector out in full (tests and debugging).
    pub fn to_dense(&self, dim: usize) -> Vec<f32> {
        let mut d = vec![0.0; dim];
        for k in 0..self.n {
            d[self.idx[k] as usize] = self.val[k];
        }
        d
    }
}

/// 52 values: index 4*r + k is 1 when c[r] > k.
#[inline]
fn t4(out: &mut Sparse, base: usize, c: &[u8; NR]) {
    for r in 0..NR {
        for k in 0..c[r].min(4) as usize {
            out.push(base + 4 * r + k, 1.0);
        }
    }
}

/// 7 values: x >= 1, 2, 3, 4, 6, 10 and min(x, 20) / 20.
#[inline]
fn size7(out: &mut Sparse, base: usize, x: u32) {
    for (k, t) in [1u32, 2, 3, 4, 6, 10].into_iter().enumerate() {
        out.flag(base + k, x >= t);
    }
    if x > 0 {
        out.push(base + 6, x.min(20) as f32 / 20.0);
    }
}

/// Position features (spec section 3.3). Indices come out strictly increasing.
pub fn encode_state(ru: &Rules, o: &Obs, out: &mut Sparse) {
    debug_assert!(ru.deck.iter().all(|&c| c <= 4), "the T4 encoding needs at most 4 copies of a rank");
    debug_assert_eq!(o.n_players as usize, ru.n_players);
    out.clear();
    let n = o.n_players as usize;
    let hand = unpack(o.hand);
    let up = unpack(o.up);
    let hand_n = total(&hand);

    // own block
    t4(out, 0, &hand);
    t4(out, 52, &up);
    t4(out, 104, &unpack(o.known));
    for k in 0..3 {
        out.flag(156 + k, o.down_n as usize > k);
    }
    size7(out, 159, hand_n);
    if o.setup || hand_n > 0 {
        out.push(166, 1.0);
    } else if o.up != 0 {
        out.push(167, 1.0);
    } else if o.down_n > 0 {
        out.push(168, 1.0);
    }

    // opponent blocks, in turn order after me; all zero in SETUP
    if !o.setup {
        for j in 0..n - 1 {
            let b = OWN_W + OPP_W * j;
            let known = unpack(o.opp_known[j]);
            let hn = o.opp_hand_n[j] as u32;
            t4(out, b, &unpack(o.opp_up[j]));
            t4(out, b + 52, &known);
            size7(out, b + 104, hn);
            let hid = hn.saturating_sub(total(&known));
            for k in 0..4 {
                out.flag(b + 111 + k, hid as usize > k);
            }
            if hid > 0 {
                out.push(b + 115, hid.min(12) as f32 / 12.0);
            }
            for k in 0..3 {
                out.flag(b + 116 + k, o.opp_down_n[j] as usize > k);
            }
            if hn > 0 {
                out.push(b + 119, 1.0);
            } else if o.opp_up[j] != 0 {
                out.push(b + 120, 1.0);
            } else if o.opp_down_n[j] > 0 {
                out.push(b + 121, 1.0);
            }
        }
    }

    // shared block
    let b = OWN_W + OPP_W * (n - 1);
    let unseen = o.unseen(ru);
    t4(out, b, &unseen);
    let un = total(&unseen);
    if un > 0 {
        out.push(b + 52, un as f32 / ru.deck_total().max(1) as f32);
    }
    let pile = unpack(o.pile);
    t4(out, b + 53, &pile);
    size7(out, b + 105, total(&pile));
    out.push(b + 112 + (o.eff + 1) as usize, 1.0);
    out.push(b + 126 + (o.top + 1) as usize, 1.0);
    for k in 0..3 {
        out.flag(b + 140 + k, o.run as usize > k);
    }
    for r in 0..NR {
        out.flag(b + 143 + r, o.can_play(ru, r));
    }
    for (k, t) in [1u8, 2, 3, 4, 7, 13, 26].into_iter().enumerate() {
        out.flag(b + 156 + k, o.deck_n >= t);
    }
    if o.deck_n > 0 {
        let per = (ru.hand_size + ru.n_up + ru.n_down) as u32 * ru.n_players as u32;
        let deck0 = ru.deck_total().saturating_sub(per).max(o.deck_n as u32);
        out.push(b + 163, o.deck_n as f32 / deck0 as f32);
    }
    out.flag(b + 164, o.setup);
    if o.plies_left > 0 {
        out.push(b + 165, (o.plies_left as f32 / ru.max_plies.max(1) as f32).min(1.0));
    }
    out.push(b + 166 + o.plies_left.min(16) as usize, 1.0);
    if o.start_rel >= 0 {
        out.push(b + 183 + (o.start_rel as usize).min(3), 1.0);
    }
    debug_assert!(b + SHARED_W == state_dim(n));
}

/// Move features (spec section 3.4). Indices come out strictly increasing. `a` must be
/// a legal move of the player the observation belongs to. `Flip` (always forced, never
/// scored) encodes as all zeros.
pub fn encode_action(ru: &Rules, o: &Obs, a: Action, out: &mut Sparse) {
    out.clear();
    match a {
        Action::SetUp(x) => {
            out.push(0, 1.0);
            let c = unpack(x);
            let h = unpack(o.hand);
            for r in 0..NR {
                for k in 0..c[r].min(3) as usize {
                    out.push(28 + 3 * r + k, 1.0);
                }
            }
            for r in 0..NR {
                for k in 0..h[r].saturating_sub(c[r]).min(3) as usize {
                    out.push(67 + 3 * r + k, 1.0);
                }
            }
        }
        Action::Play { rank, n, up } => {
            let r = rank as usize;
            let h = unpack(o.hand);
            let cnt = (n + up) as usize;
            out.push(1, 1.0);
            out.push(4 + r, 1.0);
            for k in 0..cnt.min(4) {
                out.push(17 + k, 1.0);
            }
            for k in 0..(up as usize).min(3) {
                out.push(21 + k, 1.0);
            }
            out.flag(24, n == 0);
            let on_top = if o.top == rank as i8 { o.run as usize } else { 0 };
            out.flag(25, (ru.burn10 && r == R10) || (ru.four_burn && on_top + cnt >= 4));
            out.flag(26, n > 0 && n as u32 == total(&h));
            out.flag(27, h[r] > n);
        }
        Action::Pickup => out.push(2, 1.0),
        Action::PickupTake(rank) => {
            out.push(3, 1.0);
            out.push(4 + rank as usize, 1.0);
        }
        Action::Flip => {}
    }
}

/// Abstraction whose key is the whole `Obs` and whose candidates are every legal move.
/// With the existing table trainers it measures what the network inputs can express at
/// best (the "feature floor"). Only sensible for tiny games: the table grows with every
/// distinct observation.
pub struct ObsAbs;
impl Abstraction for ObsAbs {
    fn key_actions(&self, ru: &Rules, s: &State, out: &mut Moves) -> u64 {
        let o = Obs::from_state(ru, s, s.turn as usize);
        o.legal(ru, out);
        o.key()
    }
}
