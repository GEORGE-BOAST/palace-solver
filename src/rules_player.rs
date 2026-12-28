//! A player made only of rules a person can follow at the table. Each rule can be
//! switched on separately so its worth can be measured.
use crate::abs::{card_class, pile_goodies};
use crate::engine::*;
use crate::policy::Policy;

#[derive(Clone, Debug)]
pub struct RuleSet {
    pub label: String,
    /// face-up priority by card class (see abs::CLASS_NAMES), best first
    pub up_order: [usize; 9],
    /// with a pair/trips as the lowest playable card, play just one copy when the rank is
    /// at least this (index; 99 = never) and the deck has at least `split_min_deck` cards
    pub split_min_rank: usize,
    pub split_min_deck: u8,
    /// no ordinary play: pick up instead of spending a special when the pile has at most
    /// this many cards and the deck at least `save_min_deck` (0 = never)
    pub save_special_max_pile: u8,
    pub save_min_deck: u8,
    /// voluntary pick-up with an ordinary play available: when the lowest playable rank is
    /// at least this (99 = never), pile at most `vol_max_pile`, deck at least `vol_min_deck`
    pub vol_min_rank: usize,
    pub vol_max_pile: u8,
    pub vol_min_deck: u8,
    /// ... or whenever the pile holds a 2/3/10 and has at most this many cards (0 = never)
    pub vol_goodie_max_pile: u8,
    pub vol_goodie_min_deck: u8,
    /// forced to use a special: preference order of ranks (first = use first)
    pub special_order: [usize; 3],
    /// use the 10 before other specials once the pile has this many cards
    pub ten_first_pile: u8,
    /// with an ordinary play available, burn with a 10 anyway once the pile is this big (99 = never)
    pub ten_early_pile: u8,
    /// when the next opponent is on face-up/face-down cards or has <=2 cards with no deck,
    /// play the highest ordinary card instead of the lowest
    pub block_when_opp_close: bool,
    /// if the only ordinary play is an ace (or better than this rank index; 99 = off),
    /// spend a 2 or 3 instead and keep the ace
    pub special_over_rank: usize,
    /// only a 10 to play, deck not empty, pile at most this big: pick up instead (0 = never)
    pub keep_ten_max_pile: u8,
    /// when the whole hand is one special rank (deck empty), play all of them together
    /// (with matching face-up cards) instead of one at a time
    pub dump_last_specials: bool,
    /// The four endgame rules below apply only once the deck is empty, with an ordinary
    /// play available, and look at the next opponent.
    /// Opponent is flipping face-down cards: play the highest ordinary card.
    pub end_high_vs_blind: bool,
    /// The opponent's cards are all in view (a face-up row, or a hand made only of cards
    /// seen being picked up) and they can answer the lowest card: play the lowest
    /// ordinary card they cannot answer at all.
    pub end_force_pickup: bool,
    /// Same, when no card forces a pick-up and they can answer the lowest card with an
    /// ordinary one: play the lowest card they can answer only with a 2, 3 or 10.
    pub end_force_special: bool,
    /// Lowest playable card is below a 7 and a 7 is in hand: play the 7.
    pub end_seven_first: bool,
    /// The endgame rules play one copy of their card, not all copies.
    pub end_one_copy: bool,
    /// `end_high_vs_blind` uses the highest card of at most this rank (RA = any).
    pub end_blind_max_rank: usize,
}

impl RuleSet {
    /// Same behaviour as policy::HeuristicP.
    pub fn casual() -> RuleSet {
        RuleSet {
            label: "casual".into(),
            up_order: [2, 0, 1, 4, 5, 6, 7, 3, 8],
            split_min_rank: 99,
            split_min_deck: 0,
            save_special_max_pile: 0,
            save_min_deck: 0,
            vol_min_rank: 99,
            vol_max_pile: 0,
            vol_min_deck: 0,
            vol_goodie_max_pile: 0,
            vol_goodie_min_deck: 0,
            special_order: [R3, R2, R10],
            ten_first_pile: 6,
            ten_early_pile: 99,
            block_when_opp_close: false,
            special_over_rank: 99,
            keep_ten_max_pile: 0,
            dump_last_specials: false,
            end_high_vs_blind: false,
            end_force_pickup: false,
            end_force_special: false,
            end_seven_first: false,
            end_one_copy: false,
            end_blind_max_rank: RA,
        }
    }
}

pub struct RulesPlayer(pub RuleSet);

impl Policy for RulesPlayer {
    fn choose(&self, ru: &Rules, s: &State, _rng: &mut Rng) -> Action {
        let c = &self.0;
        let p = s.turn as usize;
        let mut m = Moves::new();
        s.legal(ru, &mut m);
        if s.stage == SETUP {
            let mut hc = [0u8; 9];
            for r in 0..NR {
                hc[card_class(ru, r)] += s.hand[p][r];
            }
            let mut want = [0u8; 9];
            let mut left = ru.n_up;
            for &cl in &c.up_order {
                let k = hc[cl].min(left);
                want[cl] = k;
                left -= k;
            }
            // among choices with that class mix, the highest ranks
            let mut best = m.a[0];
            let mut bv = -1i32;
            for &a in m.as_slice() {
                if let Action::SetUp(x) = a {
                    let u = unpack(x);
                    let mut sig = [0u8; 9];
                    let mut sum = 0;
                    for r in 0..NR {
                        sig[card_class(ru, r)] += u[r];
                        sum += u[r] as i32 * r as i32;
                    }
                    if sig == want && sum > bv {
                        bv = sum;
                        best = a;
                    }
                }
            }
            return best;
        }
        match s.zone(p) {
            Zone::Hand => {
                let h = &s.hand[p];
                let up_extra = |r: usize| if ru.last_up_with_hand && s.deck_n == 0 && h[r] == s.hand_n[p] { s.up[p][r] } else { 0 };
                let all = |r: usize| Action::Play { rank: r as u8, n: h[r], up: up_extra(r) };
                let (mut low, mut high) = (None, None);
                for r in 0..NR {
                    if h[r] > 0 && !ru.is_special(r) && s.can_play(ru, r) {
                        if low.is_none() {
                            low = Some(r);
                        }
                        high = Some(r);
                    }
                }
                let can_pick = s.pile_n > 0 && ru.voluntary_pickup;
                if let Some(l) = low {
                    // complete four of a kind whenever possible
                    if ru.four_burn {
                        for r in l..NR {
                            if h[r] > 0 && !ru.is_special(r) && s.can_play(ru, r) {
                                let on_top = if s.top == r as i8 { s.run } else { 0 };
                                if h[r] + on_top >= 4 {
                                    return all(r);
                                }
                            }
                        }
                    }
                    if ru.burn10 && h[R10] > 0 && s.pile_n >= c.ten_early_pile {
                        return Action::Play { rank: R10 as u8, n: 1, up: 0 };
                    }
                    if can_pick {
                        if l >= c.vol_min_rank && s.pile_n <= c.vol_max_pile && s.deck_n >= c.vol_min_deck {
                            return Action::Pickup;
                        }
                        if pile_goodies(ru, s) > 0 && s.pile_n <= c.vol_goodie_max_pile && s.deck_n >= c.vol_goodie_min_deck {
                            return Action::Pickup;
                        }
                    }
                    if s.deck_n == 0 {
                        if let Some(a) = endgame_rule(c, ru, s, l, high.unwrap()) {
                            return a;
                        }
                    }
                    if c.block_when_opp_close {
                        let o = (p + 1) % ru.n_players;
                        let close = s.zone(o) != Zone::Hand || (s.deck_n == 0 && s.hand_n[o] <= 2);
                        if close {
                            return all(high.unwrap());
                        }
                    }
                    if l >= c.special_over_rank {
                        for r in [R2, R3] {
                            if ru.is_special(r) && h[r] > 0 {
                                return Action::Play { rank: r as u8, n: 1, up: 0 };
                            }
                        }
                    }
                    if h[l] >= 2 && l >= c.split_min_rank && s.deck_n >= c.split_min_deck {
                        return Action::Play { rank: l as u8, n: 1, up: 0 };
                    }
                    return all(l);
                }
                // no ordinary play
                let has_special = [R2, R3, R10].iter().any(|&r| ru.is_special(r) && h[r] > 0);
                if !has_special {
                    return Action::Pickup;
                }
                if can_pick && s.pile_n <= c.save_special_max_pile && s.deck_n >= c.save_min_deck {
                    return Action::Pickup;
                }
                let only_ten = ru.burn10 && h[R10] > 0 && !(ru.reset2 && h[R2] > 0) && !(ru.invis3 && h[R3] > 0);
                if can_pick && only_ten && s.deck_n > 0 && s.pile_n <= c.keep_ten_max_pile {
                    return Action::Pickup;
                }
                if ru.burn10 && h[R10] > 0 && s.pile_n >= c.ten_first_pile {
                    return Action::Play { rank: R10 as u8, n: 1, up: 0 };
                }
                for &r in &c.special_order {
                    if ru.is_special(r) && h[r] > 0 {
                        let only = c.dump_last_specials && h[r] == s.hand_n[p];
                        return Action::Play { rank: r as u8, n: if only { h[r] } else { 1 }, up: if only { up_extra(r) } else { 0 } };
                    }
                }
                unreachable!()
            }
            Zone::Up => {
                // lowest ordinary legal card (all copies), else a special, else take the worst card
                let u = &s.up[p];
                for r in 0..NR {
                    if u[r] > 0 && !ru.is_special(r) && s.can_play(ru, r) {
                        return Action::Play { rank: r as u8, n: 0, up: u[r] };
                    }
                }
                if ru.burn10 && u[R10] > 0 && s.pile_n >= c.ten_first_pile {
                    return Action::Play { rank: R10 as u8, n: 0, up: 1 };
                }
                for &r in &c.special_order {
                    if ru.is_special(r) && u[r] > 0 {
                        return Action::Play { rank: r as u8, n: 0, up: 1 };
                    }
                }
                let r = (0..NR).find(|&r| u[r] > 0 && !ru.is_special(r)).or((0..NR).find(|&r| u[r] > 0)).unwrap();
                Action::PickupTake(r as u8)
            }
            _ => m.a[0],
        }
    }
    fn name(&self) -> String {
        self.0.label.clone()
    }
}

/// The endgame rules of `RuleSet` (deck empty, `l`/`high` = lowest/highest playable
/// ordinary rank in hand, `high > l` for any of them to apply). Uses only what the
/// player can see.
fn endgame_rule(c: &RuleSet, ru: &Rules, s: &State, l: usize, high: usize) -> Option<Action> {
    if high == l {
        return None;
    }
    let p = s.turn as usize;
    let o = (p + 1) % ru.n_players;
    let h = &s.hand[p];
    let play = |r: usize| Some(Action::Play { rank: r as u8, n: if c.end_one_copy { 1 } else { h[r] }, up: 0 });
    let playable = |r: usize| h[r] > 0 && !ru.is_special(r) && s.can_play(ru, r);
    match s.zone(o) {
        Zone::Down if c.end_high_vs_blind => {
            if let Some(r) = ((l + 1)..=high.min(c.end_blind_max_rank)).rev().find(|&r| playable(r)) {
                return play(r);
            }
        }
        Zone::Hand | Zone::Up if c.end_force_pickup || c.end_force_special => {
            // the opponent's cards, if every one of them is in view
            let seen: Option<&[u8; NR]> = match s.zone(o) {
                Zone::Up => Some(&s.up[o]),
                _ if s.known[o].iter().sum::<u8>() >= s.hand_n[o] => Some(&s.known[o]),
                _ => None,
            };
            if let Some(cards) = seen {
                let special = (0..NR).any(|q| ru.is_special(q) && cards[q] > 0);
                // can they put an ordinary card on rank r?
                let ordinary = |r: usize| (0..NR).any(|q| cards[q] > 0 && !ru.is_special(q) && if ru.seven_low && r == R7 { q <= R7 } else { q >= r });
                if ordinary(l) || special {
                    if c.end_force_pickup && !special {
                        if let Some(r) = ((l + 1)..NR).find(|&r| playable(r) && !ordinary(r)) {
                            return play(r);
                        }
                    }
                    if c.end_force_special && special && ordinary(l) {
                        if let Some(r) = ((l + 1)..NR).find(|&r| playable(r) && !ordinary(r)) {
                            return play(r);
                        }
                    }
                }
            }
        }
        _ => {}
    }
    if c.end_seven_first && ru.seven_low && l < R7 && playable(R7) {
        return play(R7);
    }
    None
}
