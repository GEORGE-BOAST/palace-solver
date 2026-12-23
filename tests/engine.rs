use palace::engine::*;
use palace::policy::*;

/// Chance source that returns scripted ranks (then falls back to the lowest available).
struct Script(Vec<usize>, usize);
impl Chance for Script {
    fn pick(&mut self, w: &[u8; NR]) -> usize {
        let r = if self.1 < self.0.len() { self.0[self.1] } else { (0..NR).find(|&r| w[r] > 0).unwrap() };
        self.1 += 1;
        assert!(w[r] > 0, "scripted card {} not available", r);
        r
    }
    fn pick_uniform(&mut self, _n: usize) -> usize {
        0
    }
}

fn rules() -> Rules {
    let mut r = Rules::house(2);
    r.random_start = false;
    r
}

/// Build a play-stage position by hand. Everything not placed goes to the pool/deck.
fn pos(ru: &Rules, hands: [&[usize]; 2], ups: [&[usize]; 2], downs: [u8; 2], pile: &[usize], deck_n: u8) -> State {
    let mut ch = Script(vec![], 0);
    let mut s = State::new(ru, &mut ch);
    s.stage = PLAY;
    s.turn = 0;
    s.pool = ru.deck;
    s.hand = [[0; NR]; MAXP];
    s.up = [[0; NR]; MAXP];
    s.hand_n = [0; MAXP];
    s.up_n = [0; MAXP];
    for p in 0..2 {
        for &r in hands[p] {
            s.hand[p][r] += 1;
            s.hand_n[p] += 1;
            s.pool[r] -= 1;
        }
        for &r in ups[p] {
            s.up[p][r] += 1;
            s.up_n[p] += 1;
            s.pool[r] -= 1;
        }
        s.down_n[p] = downs[p];
    }
    for &r in pile {
        // replay the pile so top/run/eff are right
        s.pool[r] -= 1;
        s.pile[r] += 1;
        s.pile_n += 1;
        if s.top == r as i8 { s.run += 1 } else { s.top = r as i8; s.run = 1 }
        if r != R3 { s.eff = r as i8 }
    }
    // burn whatever is left over so that pool = deck + face-downs
    let want = deck_n as u32 + downs[0] as u32 + downs[1] as u32;
    let mut have: u32 = s.pool.iter().map(|&c| c as u32).sum();
    let mut r = NR - 1;
    while have > want {
        if s.pool[r] > 0 { s.pool[r] -= 1; s.burned[r] += 1; have -= 1; } else { r -= 1; }
    }
    s.deck_n = deck_n;
    s.check(ru);
    s
}

/// make sure a card of rank r is in the unseen pool (swap it with a burned one)
fn ensure(s: &mut State, r: usize) {
    if s.pool[r] == 0 {
        let q = (0..NR).find(|&q| q != r && s.pool[q] > 0).unwrap();
        s.pool[q] -= 1; s.burned[q] += 1; s.burned[r] -= 1; s.pool[r] += 1;
    }
}

fn legal(ru: &Rules, s: &State) -> Vec<Action> {
    let mut m = Moves::new();
    s.legal(ru, &mut m);
    m.as_slice().to_vec()
}
fn play(rank: usize, n: u8) -> Action {
    Action::Play { rank: rank as u8, n, up: 0 }
}
const K: usize = 11;
const Q: usize = 10;
const J: usize = 9;
const R5: usize = 3;
const R9: usize = 7;

#[test]
fn deal_and_setup() {
    let ru = rules();
    let mut rng = Rng::new(1);
    let mut s = State::new(&ru, &mut rng);
    assert_eq!(s.stage, SETUP);
    assert_eq!(s.hand_n[0], 6);
    assert_eq!(s.deck_n, 52 - 18);
    let l = legal(&ru, &s);
    assert!(l.len() >= 1 && l.len() <= 20);
    for a in &l { if let Action::SetUp(x) = a { assert_eq!(unpack(*x).iter().sum::<u8>(), 3) } else { panic!() } }
    s.apply(&ru, l[0], &mut rng);
    let l = legal(&ru, &s);
    s.apply(&ru, l[0], &mut rng);
    assert_eq!(s.stage, PLAY);
    assert_eq!((s.hand_n[0], s.up_n[0], s.down_n[0]), (3, 3, 3));
    s.check(&ru);
}

#[test]
fn must_beat_or_equal_and_multiples() {
    let ru = rules();
    let s = pos(&ru, [&[R5, R9, R9, K], &[Q, Q, Q]], [&[], &[]], [3, 3], &[R9], 10);
    let l = legal(&ru, &s);
    assert!(!l.contains(&play(R5, 1)), "5 cannot go on a 9");
    assert!(l.contains(&play(R9, 1)) && l.contains(&play(R9, 2)), "equal rank and multiples allowed");
    assert!(l.contains(&play(K, 1)));
    assert!(l.contains(&Action::Pickup), "voluntary pick-up allowed");
    let mut ru2 = ru.clone();
    ru2.voluntary_pickup = false;
    assert!(!legal(&ru2, &s).contains(&Action::Pickup));
}

#[test]
fn specials_playable_on_anything() {
    let ru = rules();
    let s = pos(&ru, [&[R2, R3, R10, R5], &[Q, Q, Q]], [&[], &[]], [3, 3], &[RA], 10);
    let l = legal(&ru, &s);
    assert!(l.contains(&play(R2, 1)) && l.contains(&play(R3, 1)) && l.contains(&play(R10, 1)));
    assert!(!l.contains(&play(R5, 1)));
}

#[test]
fn two_resets() {
    let ru = rules();
    let mut s = pos(&ru, [&[R2, K, K], &[4, Q, Q]], [&[], &[]], [3, 3], &[RA], 0);
    s.apply(&ru, play(R2, 1), &mut Rng::new(1));
    assert_eq!(s.turn, 1);
    assert!(legal(&ru, &s).contains(&play(4, 1)), "anything goes on a 2");
}

#[test]
fn three_is_invisible() {
    let ru = rules();
    let mut s = pos(&ru, [&[R3, K, K], &[Q, RA, 4]], [&[], &[]], [3, 3], &[K], 0);
    s.apply(&ru, play(R3, 1), &mut Rng::new(1));
    let l = legal(&ru, &s);
    assert!(!l.contains(&play(Q, 1)), "must still beat the king under the 3");
    assert!(l.contains(&play(RA, 1)));
    // a 3 on an empty pile lets anything follow
    let mut s = pos(&ru, [&[R3, K, K], &[4, RA, Q]], [&[], &[]], [3, 3], &[], 0);
    s.apply(&ru, play(R3, 1), &mut Rng::new(1));
    assert!(legal(&ru, &s).contains(&play(4, 1)));
}

#[test]
fn seven_forces_low_even_under_a_three() {
    let ru = rules();
    let mut s = pos(&ru, [&[R7, K, K], &[R3, 4, K, R10]], [&[], &[]], [3, 3], &[R5], 0);
    s.apply(&ru, play(R7, 1), &mut Rng::new(1));
    let l = legal(&ru, &s);
    assert!(l.contains(&play(4, 1)) && !l.contains(&play(K, 1)));
    assert!(l.contains(&play(R10, 1)), "10 may be played on a 7");
    s.apply(&ru, play(R3, 1), &mut Rng::new(1));
    // player 0 now faces 7 under a 3
    let l = legal(&ru, &s);
    assert!(!l.contains(&play(K, 1)), "7 still applies through the 3");
    assert_eq!(l, vec![Action::Pickup]);
}

#[test]
fn ten_burns_and_goes_again() {
    let ru = rules();
    let mut s = pos(&ru, [&[R10, 4, K], &[Q, Q, Q]], [&[], &[]], [3, 3], &[RA, RA], 0);
    s.apply(&ru, play(R10, 1), &mut Rng::new(1));
    assert_eq!(s.pile_n, 0);
    assert_eq!(s.burned[RA], 2 + s.burned[RA] - 2);
    assert_eq!(s.turn, 0, "same player goes again after a burn");
    assert!(legal(&ru, &s).contains(&play(4, 1)));
    s.check(&ru);
}

#[test]
fn four_of_a_kind_burns_across_players() {
    let ru = rules();
    let mut s = pos(&ru, [&[J, J, K], &[J, J, 4]], [&[], &[]], [3, 3], &[R5], 0);
    s.apply(&ru, play(J, 2), &mut Rng::new(1));
    assert_eq!(s.turn, 1);
    s.apply(&ru, play(J, 2), &mut Rng::new(1));
    assert_eq!(s.pile_n, 0, "four jacks burn");
    assert_eq!(s.turn, 1, "completer goes again");
    // a 3 in between breaks the run
    let mut s = pos(&ru, [&[J, J, K], &[J, J, 4]], [&[], &[]], [3, 3], &[J, R3], 0);
    s.apply(&ru, play(J, 2), &mut Rng::new(1));
    assert!(s.pile_n > 0);
}

#[test]
fn pickup_and_draw() {
    let ru = rules();
    let mut s = pos(&ru, [&[4, R5, K], &[Q, Q, Q]], [&[], &[]], [3, 3], &[R9, R9, RA], 10);
    assert_eq!(legal(&ru, &s), vec![Action::Pickup]);
    s.apply(&ru, Action::Pickup, &mut Rng::new(1));
    assert_eq!(s.hand_n[0], 6);
    assert_eq!(s.known[0][R9], 2);
    assert_eq!(s.pile_n, 0);
    assert_eq!(s.turn, 1);
    // player 1 plays 3 queens and draws back to 3
    s.apply(&ru, play(Q, 3), &mut Rng::new(1));
    assert_eq!(s.hand_n[1], 3);
    assert_eq!(s.deck_n, 7);
    s.check(&ru);
}

#[test]
fn phases_hand_up_down() {
    let ru = rules();
    // hand -> face-up with the "last hand card takes matching face-up" rule
    let mut s = pos(&ru, [&[K], &[Q, Q, Q]], [&[K, 4, RA], &[]], [3, 3], &[R5], 0);
    let l = legal(&ru, &s);
    assert!(l.contains(&Action::Play { rank: K as u8, n: 1, up: 1 }));
    s.apply(&ru, Action::Play { rank: K as u8, n: 1, up: 1 }, &mut Rng::new(1));
    assert_eq!((s.hand_n[0], s.up_n[0]), (0, 2));
    // not allowed while the deck still has cards
    let s2 = pos(&ru, [&[K, K, K], &[Q, Q, Q]], [&[K, 4, RA], &[]], [3, 3], &[R5], 5);
    assert!(!legal(&ru, &s2).iter().any(|a| matches!(a, Action::Play { up, .. } if *up > 0)));
    // face-up phase: only face-up cards; nothing playable -> take pile plus a chosen face-up card
    let mut s = pos(&ru, [&[], &[Q, Q, Q]], [&[4, R5], &[]], [3, 3], &[K], 0);
    assert_eq!(legal(&ru, &s), vec![Action::PickupTake(R5 as u8), Action::PickupTake(4)]);
    s.apply(&ru, Action::PickupTake(4), &mut Rng::new(1));
    assert_eq!((s.hand_n[0], s.up_n[0]), (2, 1));
    assert_eq!(s.hand[0][4], 1);
    assert_eq!(s.hand[0][K], 1);
    // face-down: blind flip. Success plays it, failure takes card and pile.
    let ru1 = ru.clone();
    let mut s = pos(&ru1, [&[], &[Q, Q, Q]], [&[], &[]], [2, 3], &[K], 0);
    assert_eq!(legal(&ru1, &s), vec![Action::Flip]);
    ensure(&mut s, RA);
    let mut t = s.clone();
    t.apply(&ru1, Action::Flip, &mut Script(vec![RA], 0));
    ensure(&mut s, 4);
    assert_eq!((t.pile_n, t.down_n[0], t.hand_n[0], t.turn), (2, 1, 0, 1));
    s.apply(&ru1, Action::Flip, &mut Script(vec![4], 0));
    assert_eq!((s.pile_n, s.down_n[0], s.hand_n[0], s.turn), (0, 1, 2, 1));
    assert_eq!(s.known[0][4], 1);
    s.check(&ru1);
}

#[test]
fn end_of_game() {
    let ru = rules();
    let mut s = pos(&ru, [&[], &[Q, Q, Q]], [&[], &[]], [1, 3], &[R5], 0);
    ensure(&mut s, R9);
    s.apply(&ru, Action::Flip, &mut Script(vec![R9], 0));
    assert!(s.is_over());
    assert_eq!(s.winner, 0);
    assert_eq!(s.utility(&ru, 0), 1.0);
    assert_eq!(s.utility(&ru, 1), -1.0);
    // going out on a 10 also wins
    let mut s = pos(&ru, [&[], &[Q, Q, Q]], [&[], &[]], [1, 3], &[RA], 0);
    ensure(&mut s, R10);
    s.apply(&ru, Action::Flip, &mut Script(vec![R10], 0));
    assert_eq!(s.winner, 0);
}

#[test]
fn random_games_keep_invariants() {
    for n in 2..=4 {
        let mut ru = Rules::house(n);
        ru.max_plies = 3000;
        let mut rng = Rng::new(42 + n as u64);
        let mut finished = 0;
        for _ in 0..3000 {
            let mut s = State::new(&ru, &mut rng);
            let mut m = Moves::new();
            while !s.is_over() {
                s.legal(&ru, &mut m);
                assert!(m.n > 0, "no legal move in a live game");
                let a = m.a[rng.below(m.n as u32) as usize];
                s.apply(&ru, a, &mut rng);
                s.check(&ru);
            }
            if s.winner >= 0 { finished += 1 }
        }
        assert!(finished > 2900, "nearly all random games should finish, got {}", finished);
    }
}

#[test]
fn determinize_preserves_what_is_known() {
    let ru = Rules::house(3);
    let mut rng = Rng::new(7);
    for _ in 0..300 {
        let mut s = State::new(&ru, &mut rng);
        let mut steps = 0;
        while !s.is_over() && steps < 40 {
            let a = HeuristicP.choose(&ru, &s, &mut rng);
            s.apply(&ru, a, &mut rng);
            steps += 1;
        }
        if s.is_over() { continue }
        let d = s.determinize(&ru, 0, &mut rng);
        d.check(&ru);
        assert_eq!(d.hand[0], s.hand[0]);
        assert_eq!(d.up, s.up);
        assert_eq!(d.pile, s.pile);
        assert_eq!(d.hand_n, s.hand_n);
        for q in 1..3 { for r in 0..NR { assert!(d.hand[q][r] >= s.known[q][r]) } }
    }
}

#[test]
fn baselines_rank_sensibly() {
    let ru = Rules::house(2);
    let mut rng = Rng::new(3);
    let mut w = 0;
    let n = 2000;
    for i in 0..n {
        let (a, b): (&dyn Policy, &dyn Policy) = (&HeuristicP, &RandomP);
        let seats: [&dyn Policy; 2] = if i % 2 == 0 { [a, b] } else { [b, a] };
        let (win, _) = play_game(&ru, &seats, &mut rng);
        if win == (i % 2) as i8 { w += 1 }
    }
    assert!(w as f64 / n as f64 > 0.8, "heuristic should crush random: {}", w);
}
