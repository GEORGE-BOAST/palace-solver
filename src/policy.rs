//! Baseline players.
use crate::engine::*;

pub trait Policy: Sync {
    fn choose(&self, ru: &Rules, s: &State, rng: &mut Rng) -> Action;
    fn name(&self) -> String;
}

/// Uniformly random legal move.
pub struct RandomP;
impl Policy for RandomP {
    fn choose(&self, ru: &Rules, s: &State, rng: &mut Rng) -> Action {
        let mut m = Moves::new();
        s.legal(ru, &mut m);
        m.a[rng.below(m.n as u32) as usize]
    }
    fn name(&self) -> String {
        "random".into()
    }
}

/// Always plays the lowest-valued legal card (all copies), never picks up by choice,
/// random face-up selection. Specials are just cards to it (a 2 is its lowest card).
pub struct LowestP;
impl Policy for LowestP {
    fn choose(&self, ru: &Rules, s: &State, rng: &mut Rng) -> Action {
        let mut m = Moves::new();
        s.legal(ru, &mut m);
        if s.stage == SETUP {
            return m.a[rng.below(m.n as u32) as usize];
        }
        let mut best: Option<Action> = None;
        for &a in m.as_slice() {
            if let Action::Play { rank, n, up } = a {
                let better = match best {
                    Some(Action::Play { rank: br, n: bn, up: bu }) => rank < br || (rank == br && n + up > bn + bu),
                    _ => true,
                };
                if better {
                    best = Some(a);
                }
            }
        }
        best.unwrap_or(m.a[0])
    }
    fn name(&self) -> String {
        "lowest-card".into()
    }
}

/// How a sensible casual player plays: best cards face-up (10, 2, 3, then high cards),
/// play the lowest ordinary card (all copies), keep 2/3/10 until nothing else works,
/// finish a four-of-a-kind when possible, never pick up by choice.
pub struct HeuristicP;

/// desirability of a rank as a face-up card for the casual heuristic
fn up_value(ru: &Rules, r: usize) -> i32 {
    if ru.burn10 && r == R10 {
        100
    } else if ru.reset2 && r == R2 {
        99
    } else if ru.invis3 && r == R3 {
        98
    } else {
        r as i32
    }
}

pub fn heuristic_action(ru: &Rules, s: &State) -> Action {
    let mut m = Moves::new();
    s.legal(ru, &mut m);
    let p = s.turn as usize;
    if s.stage == SETUP {
        let mut best = m.a[0];
        let mut bv = i32::MIN;
        for &a in m.as_slice() {
            if let Action::SetUp(x) = a {
                let c = unpack(x);
                let v: i32 = (0..NR).map(|r| c[r] as i32 * up_value(ru, r)).sum();
                if v > bv {
                    bv = v;
                    best = a;
                }
            }
        }
        return best;
    }
    // completing four of a kind
    let mut best: Option<(i32, Action)> = None;
    for &a in m.as_slice() {
        let score = match a {
            Action::Play { rank, n, up } => {
                let r = rank as usize;
                let cnt = (n + up) as i32;
                let on_top = if s.top == r as i8 { s.run as i32 } else { 0 };
                if ru.four_burn && cnt + on_top >= 4 && !ru.is_special(r) {
                    1000 + cnt
                } else if ru.is_special(r) {
                    // specials last; prefer 3, then 2, then 10 (10 first if the pile is big)
                    let base = if ru.burn10 && r == R10 {
                        if s.pile_n >= 6 { 3 } else { 0 }
                    } else if ru.invis3 && r == R3 {
                        2
                    } else {
                        1
                    };
                    base * 10 - cnt // one special at a time
                } else {
                    // ordinary: lowest rank, as many as possible
                    500 - 10 * r as i32 + cnt
                }
            }
            Action::Pickup => -100,
            Action::PickupTake(r) => -100 - up_value(ru, r as usize),
            Action::Flip => 0,
            Action::SetUp(_) => 0,
        };
        if best.map_or(true, |(b, _)| score > b) {
            best = Some((score, a));
        }
    }
    let _ = p;
    best.unwrap().1
}

impl Policy for HeuristicP {
    fn choose(&self, ru: &Rules, s: &State, _rng: &mut Rng) -> Action {
        heuristic_action(ru, s)
    }
    fn name(&self) -> String {
        "casual-heuristic".into()
    }
}

/// Play one game; `players[i]` controls seat i. Returns winner (-1 = draw) and plies.
pub fn play_game(ru: &Rules, players: &[&dyn Policy], rng: &mut Rng) -> (i8, u16) {
    let mut s = State::new(ru, rng);
    while !s.is_over() {
        let a = players[s.turn as usize].choose(ru, &s, rng);
        s.apply(ru, a, rng);
    }
    (s.winner, s.ply)
}
