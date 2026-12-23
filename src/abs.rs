//! Information-set abstractions: what a player's decision is allowed to depend on,
//! and which candidate actions the solver considers.
use crate::engine::*;

pub trait Abstraction: Sync {
    /// Fill `out` with the candidate actions for the player to move and return the
    /// information-set key. The candidate list must be a function of the key.
    fn key_actions(&self, ru: &Rules, s: &State, out: &mut Moves) -> u64;
}

#[inline]
pub fn mixk(h: u64, x: u64) -> u64 {
    let mut z = (h ^ x).wrapping_mul(0x9E3779B97F4A7C15);
    z ^= z >> 29;
    z = z.wrapping_mul(0xBF58476D1CE4E5B9);
    z ^ (z >> 32)
}

/// Lossless: the key is the player's entire observation history, every legal move is a
/// candidate. Only usable on tiny games (requires `Rules::track_obs`).
pub struct ExactAbs;
impl Abstraction for ExactAbs {
    fn key_actions(&self, ru: &Rules, s: &State, out: &mut Moves) -> u64 {
        debug_assert!(ru.track_obs);
        s.legal(ru, out);
        mixk(s.obs[s.turn as usize], 0xE4AC7)
    }
}

/// Card classes used for the face-up selection decision.
pub fn card_class(ru: &Rules, r: usize) -> usize {
    if ru.reset2 && r == R2 {
        0
    } else if ru.invis3 && r == R3 {
        1
    } else if ru.burn10 && r == R10 {
        2
    } else if ru.seven_low && r == R7 {
        3
    } else if r >= 12 {
        4
    } else if r == 11 {
        5
    } else if r >= 9 {
        6
    } else if r >= 6 {
        7
    } else {
        8
    }
}
pub const CLASS_NAMES: [&str; 9] = ["2", "3", "10", "7", "A", "K", "Q/J", "8/9", "4-6"];

/// Hand-crafted abstraction for the real game (2-4 players).
pub struct CoarseAbs;

pub const C_LOW_ALL: u64 = 1;
pub const C_LOW_ONE: u64 = 2;
pub const C_HIGH: u64 = 8;
pub const C_BURN4: u64 = 16;
pub const C_TWO: u64 = 32;
pub const C_THREE: u64 = 64;
pub const C_TEN: u64 = 128;
pub const C_PICKUP: u64 = 256;

fn opp_status(s: &State, q: usize) -> u64 {
    match s.zone(q) {
        Zone::Hand => match s.hand_n[q] {
            0..=2 => 0,
            3 => 1,
            4..=7 => 2,
            _ => 3,
        },
        Zone::Up => 4,
        _ => 5,
    }
}

fn table_context(ru: &Rules, s: &State, p: usize) -> u64 {
    let n = ru.n_players;
    let pile_b: u64 = match s.pile_n {
        0 => 0,
        1..=3 => 1,
        4..=8 => 2,
        _ => 3,
    };
    let good = pile_goodies(ru, s) > 0;
    let mut k = pile_b * 2 + good as u64;
    k = k * 8 + opp_status(s, (p + 1) % n);
    if n > 2 {
        let mut danger = 0;
        for d in 2..n {
            let q = (p + d) % n;
            danger = danger.max(match s.zone(q) {
                Zone::Hand => 0,
                Zone::Up => 1,
                _ => 2,
            });
        }
        k = k * 4 + danger;
    }
    k
}

/// What the pile demands, bucketed: nothing, "7 or lower", up to a queen, king/ace.
fn req_bucket(ru: &Rules, s: &State) -> u64 {
    if s.eff < 0 || (ru.reset2 && s.eff as usize == R2) {
        0
    } else if ru.seven_low && s.eff as usize == R7 {
        1
    } else if s.eff <= 10 {
        2
    } else {
        3
    }
}

pub fn pile_goodies(ru: &Rules, s: &State) -> u8 {
    let mut g = 0;
    for r in [R2, R3, R10] {
        if ru.is_special(r) {
            g += s.pile[r];
        }
    }
    g
}

impl Abstraction for CoarseAbs {
    fn key_actions(&self, ru: &Rules, s: &State, out: &mut Moves) -> u64 {
        out.clear();
        let p = s.turn as usize;
        if s.stage == SETUP {
            // candidates: one representative per distinct multiset of card classes
            let mut all = Moves::new();
            s.legal(ru, &mut all);
            let mut reps: [(u64, i32, Action); 72] = [(0, 0, Action::Flip); 72];
            let mut nr = 0;
            for &a in all.as_slice() {
                if let Action::SetUp(x) = a {
                    let c = unpack(x);
                    let mut sig = 0u64;
                    let mut sum = 0i32;
                    for r in 0..NR {
                        sig += (c[r] as u64) << (4 * card_class(ru, r));
                        sum += c[r] as i32 * r as i32;
                    }
                    match reps[..nr].iter_mut().find(|e| e.0 == sig) {
                        Some(e) => {
                            if sum > e.1 {
                                e.1 = sum;
                                e.2 = a;
                            }
                        }
                        None => {
                            reps[nr] = (sig, sum, a);
                            nr += 1;
                        }
                    }
                }
            }
            reps[..nr].sort_by_key(|e| e.0);
            for e in &reps[..nr] {
                out.push(e.2);
            }
            let mut hk = 0u64;
            for r in 0..NR {
                hk += (s.hand[p][r] as u64) << (4 * card_class(ru, r));
            }
            return mixk(mixk(0x5E7, hk), ru.n_players as u64);
        }
        match s.zone(p) {
            Zone::Hand => {
                let h = &s.hand[p];
                let (mut low, mut high) = (None, None);
                for r in 0..NR {
                    if h[r] > 0 && !ru.is_special(r) && s.can_play(ru, r) {
                        if low.is_none() {
                            low = Some(r);
                        }
                        high = Some(r);
                    }
                }
                let all = |r: usize| -> Action {
                    let up = if ru.last_up_with_hand && s.deck_n == 0 && h[r] == s.hand_n[p] { s.up[p][r] } else { 0 };
                    Action::Play { rank: r as u8, n: h[r], up }
                };
                let mut mask = 0u64;
                if let Some(l) = low {
                    out.push(all(l));
                    mask |= C_LOW_ALL;
                    if h[l] >= 2 {
                        out.push(Action::Play { rank: l as u8, n: 1, up: 0 });
                        mask |= C_LOW_ONE;
                    }
                    // a blocking play: the highest ordinary card, if it is a king or an ace
                    let hi = high.unwrap();
                    if hi != l && hi >= 11 {
                        out.push(all(hi));
                        mask |= C_HIGH;
                    }
                    if ru.four_burn {
                        for r in (l + 1)..NR {
                            if h[r] > 0 && !ru.is_special(r) && s.can_play(ru, r) {
                                let on_top = if s.top == r as i8 { s.run } else { 0 };
                                if h[r] + on_top >= 4 {
                                    if out.push_unique(all(r)) {
                                        mask |= C_BURN4;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
                for (r, bit) in [(R2, C_TWO), (R3, C_THREE), (R10, C_TEN)] {
                    if ru.is_special(r) && h[r] > 0 {
                        out.push(Action::Play { rank: r as u8, n: 1, up: 0 });
                        mask |= bit;
                    }
                }
                let good = pile_goodies(ru, s) > 0;
                let want_pickup = low.is_none() || good || low.map_or(false, |l| l >= 10);
                if s.pile_n > 0 && (out.n == 0 || (ru.voluntary_pickup && want_pickup)) {
                    out.push(Action::Pickup);
                    mask |= C_PICKUP;
                }
                let hand_b: u64 = match s.hand_n[p] {
                    1 => 0,
                    2 => 1,
                    3 => 2,
                    4..=6 => 3,
                    _ => 4,
                };
                let deck_b: u64 = match s.deck_n {
                    0 => 0,
                    1..=8 => 1,
                    9..=20 => 2,
                    _ => 3,
                };
                let mut k = mixk(0x4A2D, mask);
                k = mixk(k, low.map_or(0, |l| l as u64 + 1));
                k = mixk(k, (s.eff + 1) as u64);
                k = mixk(k, hand_b * 4 + deck_b);
                mixk(k, table_context(ru, s, p))
            }
            Zone::Up => {
                let u = &s.up[p];
                for r in 0..NR {
                    if u[r] > 0 && s.can_play(ru, r) {
                        out.push(Action::Play { rank: r as u8, n: 0, up: u[r] });
                    }
                }
                if out.n == 0 {
                    for r in 0..NR {
                        if u[r] > 0 {
                            out.push(Action::PickupTake(r as u8));
                        }
                    }
                }
                // key: classes of the candidate cards (in order), what the pile demands, context
                let mut k = mixk(0x0B9, out.n as u64);
                for &a in out.as_slice() {
                    k = mixk(k, match a {
                        Action::Play { rank, up, .. } => 16 * card_class(ru, rank as usize) as u64 + up as u64,
                        Action::PickupTake(r) => 512 + card_class(ru, r as usize) as u64,
                        _ => 0,
                    });
                }
                k = mixk(k, req_bucket(ru, s));
                mixk(k, table_context(ru, s, p))
            }
            _ => {
                out.push(Action::Flip);
                1
            }
        }
    }
}
