//! Tests for the observation encoder (src/obs.rs) and the network (src/nn.rs).
//! Numbering follows docs/neural-solver-spec.md, section 8.
use palace::abs::Abstraction;
use palace::engine::*;
use palace::exact::{deals, outcomes};
use palace::nn::*;
use palace::obs::*;
use palace::policy::Policy;
use std::collections::{HashMap, HashSet};

fn all_rules() -> Vec<Rules> {
    vec![Rules::house(2), Rules::house(3), Rules::house(4), Rules::tiny()]
}

/// Play `games` games with uniformly random moves, calling `f` at every decision.
fn random_games<F: FnMut(&State, &Moves, &mut Rng)>(ru: &Rules, games: usize, seed: u64, mut f: F) {
    let mut rng = Rng::new(seed);
    let mut m = Moves::new();
    for _ in 0..games {
        let mut s = State::new(ru, &mut rng);
        while !s.is_over() {
            s.legal(ru, &mut m);
            f(&s, &m, &mut rng);
            let a = m.a[rng.below(m.n as u32) as usize];
            s.apply(ru, a, &mut rng);
        }
    }
}

fn entries(sp: &Sparse) -> Vec<(u16, u32)> {
    (0..sp.n).map(|k| (sp.idx[k], sp.val[k].to_bits())).collect()
}

fn enc_state(ru: &Rules, o: &Obs) -> Vec<(u16, u32)> {
    let mut sp = Sparse::new();
    encode_state(ru, o, &mut sp);
    entries(&sp)
}

fn enc_action(ru: &Rules, o: &Obs, a: Action) -> Vec<(u16, u32)> {
    let mut sp = Sparse::new();
    encode_action(ru, o, a, &mut sp);
    entries(&sp)
}

// ------------------------------------------------------------------ 1. no leak, PLAY

#[test]
fn obs_ignores_hidden_cards_in_play() {
    for ru in all_rules() {
        let mut checked = 0u64;
        random_games(&ru, 60, 11, |s, m, rng| {
            if s.stage != PLAY {
                return;
            }
            for me in 0..ru.n_players {
                let o = Obs::from_state(&ru, s, me);
                let e = enc_state(&ru, &o);
                for _ in 0..8 {
                    let d = s.determinize(&ru, me, rng);
                    let od = Obs::from_state(&ru, &d, me);
                    assert_eq!(o, od, "Obs depends on cards player {} cannot see", me);
                    assert_eq!(e, enc_state(&ru, &od));
                    if me == s.turn as usize {
                        for &a in m.as_slice() {
                            assert_eq!(enc_action(&ru, &o, a), enc_action(&ru, &od, a));
                        }
                    }
                    checked += 1;
                }
            }
        });
        assert!(checked > 1000, "too few positions checked: {}", checked);
    }
}

/// The resampling really does change the hidden cards (otherwise the test above is empty).
#[test]
fn determinize_changes_hidden_cards() {
    let ru = Rules::house(2);
    let mut changed = 0;
    let mut total = 0;
    random_games(&ru, 20, 5, |s, _m, rng| {
        if s.stage != PLAY {
            return;
        }
        let me = s.turn as usize;
        let d = s.determinize(&ru, me, rng);
        assert_eq!(d.hand[me], s.hand[me]);
        total += 1;
        if d.hand != s.hand || d.pool != s.pool {
            changed += 1;
        }
    });
    println!("determinize changed {} of {} positions", changed, total);
    assert!(changed * 5 > total, "determinize changed {} of {} positions", changed, total);
}

// ------------------------------------------------------------------ 2. no leak, SETUP

#[test]
fn obs_ignores_other_seats_in_setup() {
    for ru in all_rules() {
        let n = ru.n_players;
        let mut rng = Rng::new(21);
        let mut m = Moves::new();
        let mut differing = 0;
        for _ in 0..300 {
            let mut s = State::new(&ru, &mut rng);
            while s.stage == SETUP {
                let me = s.turn as usize;
                let o = Obs::from_state(&ru, &s, me);
                for _ in 0..8 {
                    // re-deal every other seat from the cards `me` has not seen, and let
                    // the earlier seats choose their face-up cards afresh
                    let mut d = s.clone();
                    let mut unseen = d.pool;
                    for q in 0..n {
                        if q == me {
                            continue;
                        }
                        for r in 0..NR {
                            unseen[r] += d.hand[q][r] + d.up[q][r];
                        }
                        d.hand[q] = [0; NR];
                        d.up[q] = [0; NR];
                        d.up_n[q] = 0;
                        d.hand_n[q] = ru.hand_size + ru.n_up;
                    }
                    for q in 0..n {
                        if q == me {
                            continue;
                        }
                        for _ in 0..d.hand_n[q] {
                            let r = rng.pick(&unseen);
                            unseen[r] -= 1;
                            d.hand[q][r] += 1;
                        }
                    }
                    d.pool = unseen;
                    d.ply = 0;
                    for q in 0..me {
                        d.turn = q as u8;
                        d.legal(&ru, &mut m);
                        let a = m.a[rng.below(m.n as u32) as usize];
                        d.apply(&ru, a, &mut rng);
                    }
                    assert_eq!(d.turn as usize, me);
                    assert_eq!(d.stage, SETUP);
                    d.check(&ru);
                    if d.up != s.up || d.hand != s.hand {
                        differing += 1;
                    }
                    let od = Obs::from_state(&ru, &d, me);
                    assert_eq!(o, od, "SETUP Obs of seat {} depends on other seats", me);
                    assert_eq!(enc_state(&ru, &o), enc_state(&ru, &od));
                }
                // in SETUP nothing about the opponents is visible
                assert_eq!(o.opp_up, [0; MAXP - 1]);
                assert_eq!(o.opp_hand_n, [0; MAXP - 1]);
                assert!(o.pile == 0 && o.burned == 0 && o.top == -1 && o.eff == -1 && o.run == 0);
                s.legal(&ru, &mut m);
                let a = m.a[rng.below(m.n as u32) as usize];
                s.apply(&ru, a, &mut rng);
            }
        }
        assert!(differing > 300, "re-deals rarely differed: {}", differing);
    }
}

// ------------------------------------------------------------------ 3. whole mini-game

/// Every state of the mini-game that the mover cannot tell apart from another (same
/// observation history) must give the same `Obs`. This is what makes the exact
/// exploitability of a network policy a true number.
#[test]
fn tiny_game_obs_is_a_function_of_the_information_set() {
    let ru = Rules::tiny();
    let mut by_hist: HashMap<u64, Obs> = HashMap::new();
    let mut nodes = 0u64;
    let mut m = Moves::new();
    let mut stack: Vec<State> = deals(&ru).into_iter().map(|d| d.0).collect();
    let mut seen: HashSet<State> = HashSet::new();
    while let Some(s) = stack.pop() {
        if s.is_over() || !seen.insert(s.clone()) {
            continue;
        }
        nodes += 1;
        let me = s.turn as usize;
        let o = Obs::from_state(&ru, &s, me);
        match by_hist.get(&s.obs[me]) {
            Some(prev) => assert_eq!(*prev, o, "two states with the same observation history differ in Obs"),
            None => {
                by_hist.insert(s.obs[me], o);
            }
        }
        s.legal(&ru, &mut m);
        let mut lm = Moves::new();
        o.legal(&ru, &mut lm);
        assert_eq!(m.as_slice(), lm.as_slice());
        for &a in m.as_slice() {
            for (t, _) in outcomes(&ru, &s, a) {
                stack.push(t);
            }
        }
    }
    let distinct: HashSet<Obs> = by_hist.values().cloned().collect();
    println!(
        "mini-game: {} distinct decision states, {} observation histories, {} distinct Obs ({:.2} histories per Obs)",
        nodes,
        by_hist.len(),
        distinct.len(),
        by_hist.len() as f64 / distinct.len() as f64
    );
    assert!(nodes > 1000 && by_hist.len() > 100);
}

// ------------------------------------------------------------------ 4. card count

#[test]
fn unseen_count_matches_the_true_hidden_cards() {
    for ru in all_rules() {
        random_games(&ru, 60, 31, |s, _m, _rng| {
            for me in 0..ru.n_players {
                let o = Obs::from_state(&ru, s, me);
                let un = o.unseen(&ru);
                for r in 0..NR {
                    let want = if s.stage == SETUP {
                        // (a seat that has already chosen sees its own face-up cards too)
                        ru.deck[r] - s.hand[me][r] - s.up[me][r]
                    } else {
                        let mut w = s.pool[r];
                        for q in 0..ru.n_players {
                            if q != me {
                                w += s.hand[q][r] - s.known[q][r];
                            }
                        }
                        w
                    };
                    assert_eq!(un[r], want, "rank {} stage {}", r, s.stage);
                }
            }
        });
    }
}

// ------------------------------------------------------------------ 5. legal moves

#[test]
fn obs_legal_equals_state_legal_and_moves_encode_distinctly() {
    for ru in all_rules() {
        let mut lm = Moves::new();
        let mut most = 0;
        let mut decisions = 0u64;
        random_games(&ru, 150, 41, |s, m, _rng| {
            let o = Obs::from_state(&ru, s, s.turn as usize);
            o.legal(&ru, &mut lm);
            assert_eq!(m.as_slice(), lm.as_slice(), "Obs::legal differs from State::legal");
            most = most.max(m.n);
            decisions += 1;
            let mut seen: HashSet<Vec<(u16, u32)>> = HashSet::new();
            for &a in m.as_slice() {
                let e = enc_action(&ru, &o, a);
                assert!(e.iter().all(|&(i, _)| (i as usize) < ACT_DIM));
                assert!(e.windows(2).all(|w| w[0].0 < w[1].0), "move indices not increasing");
                assert!(e.iter().all(|&(_, v)| f32::from_bits(v) > 0.0 && f32::from_bits(v) <= 1.0));
                assert!(seen.insert(e), "two legal moves encode identically: {:?} among {:?}", a, m.as_slice());
            }
        });
        assert!(decisions > 500 && most >= 3);
    }
}

// ------------------------------------------------------------------ 6. encoder shape

#[test]
fn encoder_shape() {
    assert_eq!(state_dim(2), 478);
    assert_eq!(state_dim(3), 600);
    assert_eq!(state_dim(4), 722);
    assert_eq!(ACT_DIM, 106);
    assert_eq!(std::mem::size_of::<Obs>(), 104);
    for ru in all_rules() {
        let dim = state_dim(ru.n_players);
        let mut most = 0;
        let mut sp = Sparse::new();
        let mut sp2 = Sparse::new();
        random_games(&ru, 100, 51, |s, _m, _rng| {
            for me in 0..ru.n_players {
                let o = Obs::from_state(&ru, s, me);
                encode_state(&ru, &o, &mut sp);
                // deterministic: encoding again, from a fresh copy, gives the same vector
                encode_state(&ru, &Obs::from_state(&ru, &s.clone(), me), &mut sp2);
                assert_eq!(entries(&sp), entries(&sp2));
                assert!(sp.n > 0 && sp.n <= SPARSE_CAP);
                most = most.max(sp.n);
                for k in 0..sp.n {
                    assert!((sp.idx[k] as usize) < dim, "index {} out of range {}", sp.idx[k], dim);
                    assert!(k == 0 || sp.idx[k] > sp.idx[k - 1], "indices not strictly increasing");
                    assert!(sp.val[k] > 0.0 && sp.val[k] <= 1.0, "value {} out of (0, 1]", sp.val[k]);
                }
                assert_eq!(sp.to_dense(dim).len(), dim);
            }
        });
        println!("{} players (deck {}): at most {} non-zero inputs", ru.n_players, ru.deck_total(), most);
        assert!(most <= 220);
    }
}

// ------------------------------------------------------------------ 7. sensitivity, symmetry

fn fixed_rules() -> Rules {
    let mut r = Rules::house(2);
    r.random_start = false;
    r
}

/// Build a play-stage position by hand (as in tests/engine.rs). Cards not placed are
/// split between the unseen pool (deck plus face-down cards) and the burned heap.
fn pos(ru: &Rules, hands: [&[usize]; 2], ups: [&[usize]; 2], downs: [u8; 2], pile: &[usize], deck_n: u8, turn: u8) -> State {
    let mut rng = Rng::new(1);
    let mut s = State::new(ru, &mut rng);
    s.stage = PLAY;
    s.turn = turn;
    s.ply = 10;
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
        s.pool[r] -= 1;
        s.pile[r] += 1;
        s.pile_n += 1;
        if s.top == r as i8 {
            s.run += 1
        } else {
            s.top = r as i8;
            s.run = 1
        }
        if r != R3 {
            s.eff = r as i8
        }
    }
    let want = deck_n as u32 + downs[0] as u32 + downs[1] as u32;
    let mut have: u32 = s.pool.iter().map(|&c| c as u32).sum();
    let mut r = NR - 1;
    while have > want {
        if s.pool[r] > 0 {
            s.pool[r] -= 1;
            s.burned[r] += 1;
            have -= 1;
        } else {
            r -= 1;
        }
    }
    s.deck_n = deck_n;
    s.check(ru);
    s
}

fn dense(ru: &Rules, s: &State, me: usize) -> Vec<f32> {
    let mut sp = Sparse::new();
    encode_state(ru, &Obs::from_state(ru, s, me), &mut sp);
    sp.to_dense(state_dim(ru.n_players))
}

#[test]
fn encoder_reacts_to_what_the_player_sees() {
    let ru = fixed_rules();
    const OPP: usize = 169;
    const B: usize = 169 + 122;
    // ranks: index 0 = "2", 2 = "4", 3 = "5", 7 = "9", 9 = "J", 11 = "K"
    let a = pos(&ru, [&[2, 3, 7], &[3, 9, 11]], [&[0, 8, 12], &[1, 9, 12]], [3, 3], &[4, 9], 20, 0);
    let da = dense(&ru, &a, 0);
    assert_eq!(da.len(), 478);
    // own hand 4, 5, 9 and face-up 2, 10, A
    for r in [2, 3, 7] {
        assert_eq!(da[4 * r], 1.0);
        assert_eq!(da[4 * r + 1], 0.0);
    }
    for r in [0, 8, 12] {
        assert_eq!(da[52 + 4 * r], 1.0);
    }
    assert_eq!(&da[156..159], &[1.0, 1.0, 1.0]); // three face-down
    assert_eq!(&da[159..166], &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 3.0 / 20.0]);
    assert_eq!(&da[166..169], &[1.0, 0.0, 0.0]); // playing from the hand
    // opponent: face-up 3, J, A; three unidentified hand cards
    for r in [1, 9, 12] {
        assert_eq!(da[OPP + 4 * r], 1.0);
    }
    assert!(da[OPP + 52..OPP + 104].iter().all(|&v| v == 0.0));
    assert_eq!(&da[OPP + 111..OPP + 116], &[1.0, 1.0, 1.0, 0.0, 3.0 / 12.0]);
    assert_eq!(&da[OPP + 119..OPP + 122], &[1.0, 0.0, 0.0]);
    // pile 6, J: rank to beat and top card are both J (index 9)
    assert_eq!(da[B + 53 + 4 * 4], 1.0);
    assert_eq!(da[B + 53 + 4 * 9], 1.0);
    assert_eq!(da[B + 112 + 1 + 9], 1.0);
    assert_eq!(da[B + 126 + 1 + 9], 1.0);
    assert_eq!(&da[B + 140..B + 143], &[1.0, 0.0, 0.0]);
    // playable on a J: 2, 3, 10 and J or better
    let playable: Vec<usize> = (0..NR).filter(|&r| da[B + 143 + r] == 1.0).collect();
    assert_eq!(playable, vec![0, 1, 8, 9, 10, 11, 12]);
    assert_eq!(&da[B + 156..B + 163], &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
    assert!((da[B + 163] - 20.0 / 34.0).abs() < 1e-6);
    assert_eq!(da[B + 164], 0.0);
    assert!((da[B + 165] - 390.0 / 400.0).abs() < 1e-6);
    assert_eq!(da[B + 166 + 16], 1.0);
    assert!(da[B + 183..].iter().all(|&v| v == 0.0));
    // the card count: unseen = pool + the opponent's hidden hand
    for r in 0..NR {
        let want = a.pool[r] + a.hand[1][r];
        let got = (0..4).filter(|&k| da[B + 4 * r + k] == 1.0).count() as u8;
        assert_eq!(got, want, "unseen rank {}", r);
    }

    // own hand changes: 9 -> Q
    let b = pos(&ru, [&[2, 3, 10], &[3, 9, 11]], [&[0, 8, 12], &[1, 9, 12]], [3, 3], &[4, 9], 20, 0);
    let db = dense(&ru, &b, 0);
    assert_eq!((da[4 * 7], db[4 * 7], da[4 * 10], db[4 * 10]), (1.0, 0.0, 0.0, 1.0));

    // an opponent's face-up card changes: J -> K
    let c = pos(&ru, [&[2, 3, 7], &[3, 9, 11]], [&[0, 8, 12], &[1, 11, 12]], [3, 3], &[4, 9], 20, 0);
    let dc = dense(&ru, &c, 0);
    assert_eq!((da[OPP + 4 * 9], dc[OPP + 4 * 9], da[OPP + 4 * 11], dc[OPP + 4 * 11]), (1.0, 0.0, 0.0, 1.0));

    // the opponent's hidden hand does NOT change anything
    let mut hh = a.clone();
    for r in 0..NR {
        hh.pool[r] += hh.hand[1][r];
    }
    hh.hand[1] = [0; NR];
    for _ in 0..3 {
        let r = (0..NR).find(|&r| hh.pool[r] > 0).unwrap();
        hh.pool[r] -= 1;
        hh.hand[1][r] += 1;
    }
    hh.check(&ru);
    assert_ne!(hh.hand[1], a.hand[1]);
    assert_eq!(dense(&ru, &hh, 0), da);
    // ... but it does for the opponent
    assert_ne!(dense(&ru, &hh, 1), dense(&ru, &a, 1));

    // a pick-up: the opponent (to move) takes the pile; I then see two known cards
    let mut p = pos(&ru, [&[2, 3, 7], &[3, 9, 11]], [&[0, 8, 12], &[1, 9, 12]], [3, 3], &[4, 9], 20, 1);
    let mut rng = Rng::new(3);
    p.apply(&ru, Action::Pickup, &mut rng);
    let dp = dense(&ru, &p, 0);
    assert_eq!(dp[OPP + 52 + 4 * 4], 1.0);
    assert_eq!(dp[OPP + 52 + 4 * 9], 1.0);
    assert_eq!(&dp[OPP + 104..OPP + 111], &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 5.0 / 20.0]);
    assert_eq!(&dp[OPP + 111..OPP + 116], &[1.0, 1.0, 1.0, 0.0, 3.0 / 12.0]);
    assert_eq!(dp[B + 112], 1.0); // nothing to beat
    assert!(dp[B + 53..B + 112].iter().all(|&v| v == 0.0)); // empty pile
    // and from the opponent's side the same cards show up as "own hand cards the others have seen"
    let dq = dense(&ru, &p, 1);
    assert_eq!(dq[104 + 4 * 4], 1.0);
    assert_eq!(dq[104 + 4 * 9], 1.0);

    // a 3 on a king: top is the 3, the rank to beat is still the king
    let t = pos(&ru, [&[2, 3, 7], &[3, 9, 11]], [&[0, 8, 12], &[1, 9, 12]], [3, 3], &[11, 1], 20, 0);
    let dt = dense(&ru, &t, 0);
    assert_eq!(dt[B + 112 + 1 + 11], 1.0);
    assert_eq!(dt[B + 126 + 1 + 1], 1.0);
    let k = pos(&ru, [&[2, 3, 7], &[3, 9, 11]], [&[0, 8, 12], &[1, 9, 12]], [3, 3], &[11], 20, 0);
    let dk = dense(&ru, &k, 0);
    assert_eq!(dk[B + 126 + 1 + 11], 1.0);
    assert_ne!(dt, dk);
}

#[test]
fn seats_swapped_encode_identically_for_the_mover() {
    let ru = fixed_rules();
    let a = pos(&ru, [&[2, 3, 7], &[3, 9, 11]], [&[0, 8, 12], &[1, 9, 12]], [3, 2], &[4, 9], 20, 0);
    let b = pos(&ru, [&[3, 9, 11], &[2, 3, 7]], [&[1, 9, 12], &[0, 8, 12]], [2, 3], &[4, 9], 20, 1);
    let (oa, ob) = (Obs::from_state(&ru, &a, 0), Obs::from_state(&ru, &b, 1));
    assert_eq!(oa, ob);
    assert_eq!(enc_state(&ru, &oa), enc_state(&ru, &ob));
    let (mut ma, mut mb) = (Moves::new(), Moves::new());
    a.legal(&ru, &mut ma);
    b.legal(&ru, &mut mb);
    assert_eq!(ma.as_slice(), mb.as_slice());
}

#[test]
fn move_features_by_hand() {
    let ru = fixed_rules();
    // hand J J K, pile ... J J: playing both jacks completes four of a kind
    let s = pos(&ru, [&[9, 9, 11], &[3, 4, 5]], [&[0, 8, 12], &[1, 6, 12]], [3, 3], &[4, 9, 9], 20, 0);
    let o = Obs::from_state(&ru, &s, 0);
    let d = |a: Action| {
        let mut sp = Sparse::new();
        encode_action(&ru, &o, a, &mut sp);
        sp.to_dense(ACT_DIM)
    };
    let two = d(Action::Play { rank: 9, n: 2, up: 0 });
    let mut want = vec![0.0; ACT_DIM];
    for i in [1, 4 + 9, 17, 18, 25] {
        want[i] = 1.0;
    }
    assert_eq!(two, want);
    let one = d(Action::Play { rank: 9, n: 1, up: 0 });
    let mut want = vec![0.0; ACT_DIM];
    for i in [1, 4 + 9, 17, 27] {
        want[i] = 1.0;
    }
    assert_eq!(one, want);
    let mut want = vec![0.0; ACT_DIM];
    want[2] = 1.0;
    assert_eq!(d(Action::Pickup), want);

    // last hand card with a matching face-up card, deck empty: empties the hand, takes one from the row
    let s = pos(&ru, [&[12], &[3, 4, 5]], [&[0, 8, 12], &[1, 6, 12]], [3, 3], &[4], 0, 0);
    let o = Obs::from_state(&ru, &s, 0);
    let mut m = Moves::new();
    s.legal(&ru, &mut m);
    assert!(m.contains(Action::Play { rank: 12, n: 1, up: 1 }));
    let mut sp = Sparse::new();
    encode_action(&ru, &o, Action::Play { rank: 12, n: 1, up: 1 }, &mut sp);
    let mut want = vec![0.0; ACT_DIM];
    for i in [1, 4 + 12, 17, 18, 21, 26] {
        want[i] = 1.0;
    }
    assert_eq!(sp.to_dense(ACT_DIM), want);

    // set-up: hand 4 4 9 J K A, put 4 K A face-up -> keeps 4 9 J
    let mut rng = Rng::new(2);
    let mut s = State::new(&ru, &mut rng);
    s.pool = ru.deck;
    for r in 0..NR {
        s.pool[r] -= s.hand[1][r];
    }
    s.hand[0] = [0; NR];
    for r in [2, 2, 7, 9, 11, 12] {
        s.hand[0][r] += 1;
        s.pool[r] -= 1;
    }
    let o = Obs::from_state(&ru, &s, 0);
    let mut up = [0u8; NR];
    for r in [2, 11, 12] {
        up[r] = 1;
    }
    let a = Action::SetUp(pack(&up));
    s.legal(&ru, &mut m);
    assert!(m.contains(a));
    encode_action(&ru, &o, a, &mut sp);
    let mut want = vec![0.0; ACT_DIM];
    for i in [0, 28 + 3 * 2, 28 + 3 * 11, 28 + 3 * 12, 67 + 3 * 2, 67 + 3 * 7, 67 + 3 * 9] {
        want[i] = 1.0;
    }
    assert_eq!(sp.to_dense(ACT_DIM), want);
    // and the set-up position itself: flag on, fixed starter is me (seat 0)
    let ds = dense(&ru, &s, 0);
    const B: usize = 169 + 122;
    assert_eq!(ds[B + 164], 1.0);
    assert_eq!(ds[B + 183], 1.0);
    assert!(ds[169..B].iter().all(|&v| v == 0.0), "opponent block must be empty in SETUP");
}

// ------------------------------------------------------------------ 8. forward pass

fn tiny_net(trunk: Vec<usize>) -> Net {
    let ru = Rules::house(2);
    let mut net = Net::new(KIND_Q, &ru, &trunk, &[2], 1);
    for t in net.tensors_mut() {
        for x in t.iter_mut() {
            *x = 0.0;
        }
    }
    net
}

#[test]
fn forward_matches_hand_computed_network() {
    // position inputs: x[0] = 1, x[3] = 0.5; move inputs: a[2] = 1, a[5] = 0.5
    let mut sp = Sparse::new();
    sp.n = 2;
    sp.idx[0] = 0;
    sp.val[0] = 1.0;
    sp.idx[1] = 3;
    sp.val[1] = 0.5;
    let mut act = Sparse::new();
    act.n = 2;
    act.idx[0] = 2;
    act.val[0] = 1.0;
    act.idx[1] = 5;
    act.val[1] = 0.5;
    let none = Sparse::new();

    // one trunk layer of width 2, head width 2
    let mut net = tiny_net(vec![2]);
    net.w[0][0..2].copy_from_slice(&[1.0, -1.0]); // W1[0]
    net.w[0][6..8].copy_from_slice(&[0.5, 2.0]); // W1[3]
    net.b[0].copy_from_slice(&[0.1, -0.5]);
    net.wz.copy_from_slice(&[2.0, -1.0, 7.0, 7.0]);
    net.bz.copy_from_slice(&[0.5, 0.25]);
    net.wa[4..6].copy_from_slice(&[-4.0, 2.0]); // Wa[2]
    net.wa[10..12].copy_from_slice(&[1.0, 1.0]); // Wa[5]
    net.wo.copy_from_slice(&[3.0, 0.5]);
    net.bo[0] = 0.25;
    // h1 = relu([0.1 + 1 + 0.25, -0.5 - 1 + 1]) = [1.35, 0]
    // zs = [0.5 + 2 * 1.35, 0.25 - 1.35] = [3.2, -1.1]
    let mut zs = [0f32; 2];
    net.trunk_forward(&sp, &mut zs);
    assert!((zs[0] - 3.2).abs() < 1e-6 && (zs[1] + 1.1).abs() < 1e-6, "{:?}", zs);
    // f = relu([3.2 - 4 + 0.5, -1.1 + 2 + 0.5]) = [0, 1.4]; out = 0.25 + 0.5 * 1.4 = 0.95
    assert!((net.head_forward(&zs, &act) - 0.95).abs() < 1e-6);
    // no move inputs: f = [3.2, 0]; out = 0.25 + 9.6 = 9.85
    assert!((net.head_forward(&zs, &none) - 9.85).abs() < 1e-5);

    // two trunk layers
    let mut net2 = tiny_net(vec![2, 2]);
    net2.w[0] = net.w[0].clone();
    net2.b[0] = net.b[0].clone();
    net2.w[1].copy_from_slice(&[1.0, -2.0, 5.0, 5.0]);
    net2.b[1].copy_from_slice(&[-0.35, 3.0]);
    net2.wz = net.wz.clone();
    net2.bz = net.bz.clone();
    net2.wa = net.wa.clone();
    net2.wo = net.wo.clone();
    net2.bo[0] = 0.25;
    // h2 = relu([-0.35 + 1.35, 3 - 2.7]) = [1, 0.3]
    // zs = [0.5 + 2 + 2.1, 0.25 - 1 + 2.1] = [4.6, 1.35]
    net2.trunk_forward(&sp, &mut zs);
    assert!((zs[0] - 4.6).abs() < 1e-5 && (zs[1] - 1.35).abs() < 1e-5, "{:?}", zs);
    // f = relu([4.6 - 4 + 0.5, 1.35 + 2 + 0.5]) = [1.1, 3.85]; out = 0.25 + 3.3 + 1.925 = 5.475
    assert!((net2.head_forward(&zs, &act) - 5.475).abs() < 1e-5);
}

/// Plain dense forward pass, written output by output with explicit ReLUs.
fn naive_scores(net: &Net, ru: &Rules, o: &Obs, m: &Moves) -> Vec<f32> {
    let mut sp = Sparse::new();
    encode_state(ru, o, &mut sp);
    let mut x = sp.to_dense(net.state_dim);
    for l in 0..net.trunk.len() {
        let t = net.trunk[l];
        let mut y = vec![0f32; t];
        for j in 0..t {
            let mut acc = net.b[l][j] as f64;
            for i in 0..x.len() {
                acc += x[i] as f64 * net.w[l][i * t + j] as f64;
            }
            y[j] = (acc as f32).max(0.0);
        }
        x = y;
    }
    let h = net.head[0];
    let mut zs = vec![0f64; h];
    for j in 0..h {
        zs[j] = net.bz[j] as f64;
        for i in 0..x.len() {
            zs[j] += x[i] as f64 * net.wz[i * h + j] as f64;
        }
    }
    let mut out = Vec::new();
    for &a in m.as_slice() {
        encode_action(ru, o, a, &mut sp);
        let av = sp.to_dense(ACT_DIM);
        let mut q = net.bo[0] as f64;
        for j in 0..h {
            let mut f = zs[j];
            for k in 0..ACT_DIM {
                f += av[k] as f64 * net.wa[k * h + j] as f64;
            }
            q += f.max(0.0) * net.wo[j] as f64;
        }
        out.push(q as f32);
    }
    out
}

#[test]
fn sparse_forward_equals_naive_dense_forward() {
    for ru in all_rules() {
        for (trunk, head, kind) in [(vec![256, 256], 128, KIND_Q), (vec![37, 19, 23], 13, KIND_PI), (vec![5], 3, KIND_Q)] {
            let mut net = Net::new(kind, &ru, &trunk, &[head], 9);
            // non-zero biases so that they are exercised too
            let mut rng = Rng::new(77);
            for b in net.b.iter_mut().chain([&mut net.bz, &mut net.bo]) {
                for x in b.iter_mut() {
                    *x = rng.f32() - 0.5;
                }
            }
            let mut worst = 0f32;
            let mut n = 0;
            let mut out = [0f32; 72];
            random_games(&ru, 6, 61, |s, m, _rng| {
                if m.n < 2 || n >= 150 {
                    return;
                }
                n += 1;
                let o = Obs::from_state(&ru, s, s.turn as usize);
                net.scores(&ru, &o, m, &mut out);
                let want = naive_scores(&net, &ru, &o, m);
                for i in 0..m.n {
                    worst = worst.max((out[i] - want[i]).abs());
                }
                // the same call twice gives the same bits
                let mut again = [0f32; 72];
                net.scores(&ru, &o, m, &mut again);
                assert_eq!(&out[..m.n], &again[..m.n]);
                let mut p = out;
                softmax(&mut p[..m.n]);
                let sum: f32 = p[..m.n].iter().sum();
                assert!((sum - 1.0).abs() < 1e-5 && p[..m.n].iter().all(|&x| x >= 0.0));
            });
            assert!(n >= 5);
            assert!(worst < 1e-5, "sparse and dense forward differ by {}", worst);
        }
    }
}

#[test]
fn weight_counts_match_the_spec() {
    assert_eq!(Net::new(KIND_Q, &Rules::house(2), &[256, 256], &[128], 1).n_weights(), 235_009);
    assert_eq!(Net::new(KIND_Q, &Rules::house(3), &[256, 256], &[128], 1).n_weights(), 266_241);
    assert_eq!(Net::new(KIND_Q, &Rules::house(4), &[256, 256], &[128], 1).n_weights(), 297_473);
    assert_eq!(Net::new(KIND_PI, &Rules::tiny(), &[128, 128], &[64], 1).n_weights(), 92_929);
}

#[test]
fn softmax_handles_extremes() {
    let mut x = [1000.0f32, 999.0, -1000.0];
    softmax(&mut x);
    assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6 && x[0] > x[1] && x[2] == 0.0);
    let mut x = [f32::NAN, 1.0, 2.0];
    softmax(&mut x);
    assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6 && x.iter().all(|v| v.is_finite()));
}

// ------------------------------------------------------------------ 12. weight file

#[test]
fn half_float_conversion() {
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f32_to_f16(-0.0), 0x8000);
    assert_eq!(f32_to_f16(1.0), 0x3C00);
    assert_eq!(f32_to_f16(-2.0), 0xC000);
    assert_eq!(f32_to_f16(0.5), 0x3800);
    assert_eq!(f32_to_f16(0.1), 0x2E66);
    assert_eq!(f32_to_f16(65504.0), 0x7BFF);
    assert_eq!(f32_to_f16(1e10), 0x7BFF); // clamped, not infinity
    assert_eq!(f32_to_f16(-1e10), 0xFBFF);
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16(5.9604645e-8), 0x0001); // smallest subnormal, 2^-24
    assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000); // tie rounds to even
    assert_eq!(f32_to_f16(1e-10), 0x0000);
    assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3C00); // tie rounds to even
    assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3C02);
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    // every half value survives the round trip
    for h in 0..=u16::MAX {
        let x = f16_to_f32(h);
        if x.is_nan() {
            assert!(f16_to_f32(f32_to_f16(x)).is_nan());
        } else {
            assert_eq!(f32_to_f16(x), h, "half {:#06x} = {}", h, x);
        }
    }
    // rounding error is at most half a unit in the last place
    let mut rng = Rng::new(4);
    for _ in 0..100_000 {
        let x = (rng.f32() - 0.5) * 8.0;
        let y = f16_to_f32(f32_to_f16(x));
        assert!((x - y).abs() <= x.abs() * (1.0 / 2048.0) + 1e-7, "{} -> {}", x, y);
    }
}

#[test]
fn weight_file_round_trip() {
    for ru in all_rules() {
        for kind in [KIND_Q, KIND_PI] {
            let mut net = Net::new(kind, &ru, &[48, 32], &[24], 5);
            net.games = 123_456_789_012;
            let bytes = net.to_bytes(DTYPE_F32);
            assert_eq!(&bytes[..8], b"PALNN1\0\0");
            assert_eq!(bytes.len(), 36 + 2 * 3 + 4 * net.n_weights() + 8);
            let back = Net::from_bytes(&bytes).unwrap();
            assert_eq!(back, net);
            for (a, b) in net.tensors().iter().zip(back.tensors()) {
                assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "f32 round trip is not bit-exact");
            }
            assert_eq!(back.to_bytes(DTYPE_F32), bytes);
            assert!(back.matches(&ru));
            assert!(Net::from_bytes_for(&bytes, &ru).is_ok());

            let half = net.to_bytes(DTYPE_F16);
            assert_eq!(half.len(), 36 + 2 * 3 + 2 * net.n_weights() + 8);
            let h = Net::from_bytes(&half).unwrap();
            assert_eq!((h.kind, h.n_players, h.rules_hash, h.games), (net.kind, net.n_players, net.rules_hash, net.games));
            assert_eq!((&h.trunk, &h.head), (&net.trunk, &net.head));
            // f16 -> f32 -> f16 is stable
            assert_eq!(h.to_bytes(DTYPE_F16), half);
        }
    }
}

#[test]
fn weight_file_on_disk() {
    let ru = Rules::tiny();
    let net = Net::new(KIND_PI, &ru, &[16], &[8], 3);
    let path = std::env::temp_dir().join(format!("palace-nn-test-{}.pnn", std::process::id()));
    let p = path.to_str().unwrap();
    net.save(p, DTYPE_F32).unwrap();
    assert_eq!(Net::load(p).unwrap(), net);
    assert_eq!(Net::load_for(p, &ru).unwrap(), net);
    assert!(Net::load_for(p, &Rules::house(2)).is_err());
    std::fs::remove_file(&path).unwrap();
    assert!(Net::load(p).is_err());
}

#[test]
fn bad_weight_files_are_refused() {
    let ru = Rules::house(2);
    let net = Net::new(KIND_Q, &ru, &[16, 12], &[8], 3);
    let good = net.to_bytes(DTYPE_F32);
    assert!(Net::from_bytes(&good).is_ok());
    // re-seal a tampered file so that only the tampered field is wrong
    let reseal = |mut b: Vec<u8>| {
        let n = b.len() - 8;
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        for &x in &b[..n] {
            h = (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
        b[n..].copy_from_slice(&h.to_le_bytes());
        b
    };
    assert!(Net::from_bytes(&reseal(good.clone())).is_ok(), "reseal helper is wrong");
    let with = |i: usize, v: u8| {
        let mut b = good.clone();
        b[i] = v;
        reseal(b)
    };
    assert!(Net::from_bytes(&with(0, b'Q')).is_err(), "magic");
    assert!(Net::from_bytes(&with(8, 2)).is_err(), "format version");
    assert!(Net::from_bytes(&with(10, 2)).is_err(), "feature layout version");
    assert!(Net::from_bytes(&with(12, 7)).is_err(), "kind");
    assert!(Net::from_bytes(&with(13, 3)).is_err(), "player count against the position width");
    assert!(Net::from_bytes(&with(13, 9)).is_err(), "player count");
    assert!(Net::from_bytes(&with(14, 2)).is_err(), "8-bit weights are reserved");
    assert!(Net::from_bytes(&with(15, 0)).is_err(), "no trunk");
    assert!(Net::from_bytes(&with(15, 3)).is_err(), "trunk count against the length");
    assert!(Net::from_bytes(&with(16, 2)).is_err(), "head layers");
    assert!(Net::from_bytes(&with(17, 1)).is_err(), "reserved");
    assert!(Net::from_bytes(&with(24, 0)).is_err(), "position width");
    assert!(Net::from_bytes(&with(26, 105)).is_err(), "move width");
    assert!(Net::from_bytes(&with(36, 17)).is_err(), "layer width against the length");
    assert!(Net::from_bytes(&with(36, 0)).is_err(), "zero width");
    // checksum: flip one weight bit without re-sealing
    let mut b = good.clone();
    b[100] ^= 1;
    assert!(Net::from_bytes(&b).is_err(), "checksum");
    // truncation at every length, and trailing bytes
    for n in 0..good.len() {
        assert!(Net::from_bytes(&good[..n]).is_err(), "truncated to {} bytes", n);
    }
    let mut b = good.clone();
    b.push(0);
    assert!(Net::from_bytes(&b).is_err(), "trailing byte");
    assert!(Net::from_bytes(&[]).is_err());
    // random garbage never panics
    let mut rng = Rng::new(8);
    for _ in 0..2000 {
        let mut b = good.clone();
        for _ in 0..1 + rng.below(4) {
            let i = rng.below(60.min(b.len() as u32)) as usize;
            b[i] = rng.below(256) as u8;
        }
        let _ = Net::from_bytes(&reseal(b));
    }
    // wrong rules and wrong player count
    assert!(Net::from_bytes_for(&good, &ru).is_ok());
    assert!(Net::from_bytes_for(&good, &Rules::house(3)).is_err(), "player count");
    let mut other = Rules::house(2);
    other.seven_low = false;
    assert!(Net::from_bytes_for(&good, &other).is_err(), "rules hash");
    assert!(Net::from_bytes_for(&good, &Rules::tiny()).is_err(), "rules hash (mini-game)");
    let mut obs_on = Rules::house(2);
    obs_on.track_obs = true;
    assert!(Net::from_bytes_for(&good, &obs_on).is_ok(), "track_obs is not part of the rules hash");
}

#[test]
fn half_precision_file_keeps_the_best_move() {
    let ru = Rules::house(2);
    let net = Net::new(KIND_Q, &ru, &[256, 256], &[128], 12);
    let half = Net::from_bytes(&net.to_bytes(DTYPE_F16)).unwrap();
    let (mut a, mut b) = ([0f32; 72], [0f32; 72]);
    let (mut n, mut same) = (0, 0);
    let mut worst = 0f32;
    random_games(&ru, 40, 71, |s, m, _rng| {
        if m.n < 2 || n >= 1000 {
            return;
        }
        let o = Obs::from_state(&ru, s, s.turn as usize);
        net.scores(&ru, &o, m, &mut a);
        half.scores(&ru, &o, m, &mut b);
        let best = |x: &[f32]| (0..x.len()).fold(0, |bi, i| if x[i] > x[bi] { i } else { bi });
        n += 1;
        if best(&a[..m.n]) == best(&b[..m.n]) {
            same += 1;
        }
        for i in 0..m.n {
            worst = worst.max((a[i] - b[i]).abs());
        }
    });
    println!("f16 against f32 on {} positions: best move agrees on {}, largest output difference {:.2e}", n, same, worst);
    assert_eq!(n, 1000);
    assert!(same >= 990, "f16 best move agrees on only {} of {}", same, n);
}

/// A fixed-seed network on a fixed position: guards against silent changes to the
/// feature layout, the initialisation or the forward pass.
#[test]
fn golden_output() {
    let ru = fixed_rules();
    let net = Net::new(KIND_Q, &ru, &[256, 256], &[128], 7);
    let s = pos(&ru, [&[2, 3, 7], &[3, 9, 11]], [&[0, 8, 12], &[1, 9, 12]], [3, 3], &[4, 9], 20, 0);
    let o = Obs::from_state(&ru, &s, 0);
    let mut m = Moves::new();
    o.legal(&ru, &mut m);
    assert_eq!(m.as_slice(), &[Action::Pickup]);
    let s = pos(&ru, [&[2, 3, 7, 7], &[3, 9, 11]], [&[0, 8, 12], &[1, 9, 12]], [3, 3], &[1, 2], 20, 0);
    let o = Obs::from_state(&ru, &s, 0);
    o.legal(&ru, &mut m);
    assert_eq!(
        m.as_slice(),
        &[
            Action::Play { rank: 2, n: 1, up: 0 },
            Action::Play { rank: 3, n: 1, up: 0 },
            Action::Play { rank: 7, n: 1, up: 0 },
            Action::Play { rank: 7, n: 2, up: 0 },
            Action::Pickup
        ]
    );
    let mut out = [0f32; 72];
    net.scores(&ru, &o, &m, &mut out);
    println!("golden: {:?} hash {:#x}", &out[..m.n], o.key());
    let want: [f32; 5] = GOLDEN;
    for i in 0..5 {
        assert!((out[i] - want[i]).abs() < 2e-5, "move {}: {} against stored {}", i, out[i], want[i]);
    }
}
const GOLDEN: [f32; 5] = [0.0647253, 0.032252733, 0.1056988, 0.016502328, 0.0042279437];

// ------------------------------------------------------------------ 14. policy legality

/// Play complete games with the network in every seat, checking every move.
fn play_checked(ru: &Rules, pol: &NnPolicy, games: usize, seed: u64) -> (u64, u64, u64) {
    let mut rng = Rng::new(seed);
    let mut m = Moves::new();
    let mut p = [0f32; 72];
    let (mut plies, mut draws, mut choices) = (0u64, 0u64, 0u64);
    for _ in 0..games {
        let mut s = State::new(ru, &mut rng);
        s.check(ru);
        while !s.is_over() {
            let a = pol.choose(ru, &s, &mut rng);
            s.legal(ru, &mut m);
            assert!(m.contains(a), "illegal move {:?}; legal: {:?}", a, m.as_slice());
            if m.n > 1 {
                choices += 1;
                // the strategy is a probability vector over exactly the legal moves
                let mut sm = Moves::new();
                pol.strategy(ru, &s, &mut sm, &mut p);
                assert_eq!(sm.as_slice(), m.as_slice());
                let sum: f32 = p[..m.n].iter().sum();
                assert!((sum - 1.0).abs() < 1e-4 && p[..m.n].iter().all(|&x| x >= 0.0 && x.is_finite()));
                let idx = m.as_slice().iter().position(|&x| x == a).unwrap();
                assert!(p[idx] > 0.0, "chose a move with probability zero");
                if pol.net.kind == KIND_Q {
                    assert_eq!(p[idx], 1.0);
                }
            }
            s.apply(ru, a, &mut rng);
            s.check(ru);
            assert!(s.ply <= ru.max_plies);
        }
        plies += s.ply as u64;
        if s.winner < 0 {
            draws += 1;
        }
    }
    (plies, draws, choices)
}

fn legality(ru: &Rules, games: usize) {
    for (kind, purify, name) in [(KIND_Q, 0.0, "Q greedy"), (KIND_PI, 0.0, "PI raw"), (KIND_PI, 0.1, "PI purify 0.1")] {
        let net = Net::new(kind, ru, &[64, 64], &[32], 100 + kind as u64);
        let pol = NnPolicy { net: &net, purify, label: name.to_string() };
        assert_eq!(pol.name(), name);
        let (plies, draws, choices) = play_checked(ru, &pol, games, 1000 + kind as u64);
        println!(
            "{} players (deck {}), random {}: {} games, {:.1} actions and {:.1} real decisions per game, {:.1}% drawn at the cap",
            ru.n_players,
            ru.deck_total(),
            name,
            games,
            plies as f64 / games as f64,
            choices as f64 / games as f64,
            100.0 * draws as f64 / games as f64
        );
        assert!(choices > games as u64);
    }
}

#[test]
fn random_network_plays_legal_games_2p() {
    legality(&Rules::house(2), 2000);
}
#[test]
fn random_network_plays_legal_games_3p() {
    legality(&Rules::house(3), 2000);
}
#[test]
fn random_network_plays_legal_games_4p() {
    legality(&Rules::house(4), 2000);
}
#[test]
fn random_network_plays_legal_games_tiny() {
    legality(&Rules::tiny(), 2000);
}

/// The default-size network also plays (fewer games: it is the slow one).
#[test]
fn default_size_network_plays_legal_games() {
    let ru = Rules::house(2);
    let net = Net::new(KIND_Q, &ru, &[256, 256], &[128], 1);
    let pol = NnPolicy { net: &net, purify: 0.0, label: "q".into() };
    play_checked(&ru, &pol, 100, 5);
    // it plugs into the existing match runner unchanged
    let r = palace::eval::play_match(&ru, &pol, &palace::policy::RandomP, 200, 2, 1);
    assert_eq!(r.games, 200);
}

/// A forced move must not reach the network. A network for the wrong number of players
/// panics when it is called, so it can stand in for "the network was called".
#[test]
fn forced_moves_do_not_call_the_network() {
    let ru = Rules::house(2);
    let wrong = Net::new(KIND_Q, &Rules::house(3), &[8], &[4], 1);
    let pol = NnPolicy { net: &wrong, purify: 0.0, label: String::new() };
    let mut forced = 0;
    let mut choice: Option<State> = None;
    random_games(&ru, 30, 81, |s, m, rng| {
        if m.n == 1 {
            forced += 1;
            assert_eq!(pol.choose(&ru, s, rng), m.a[0]);
            let (mut sm, mut p) = (Moves::new(), [0f32; 72]);
            pol.strategy(&ru, s, &mut sm, &mut p);
            assert_eq!((sm.n, p[0]), (1, 1.0));
        } else if choice.is_none() {
            choice = Some(s.clone());
        }
    });
    assert!(forced > 100, "only {} forced moves seen", forced);
    let s = choice.unwrap();
    let called = std::panic::catch_unwind(|| {
        let mut rng = Rng::new(1);
        pol.choose(&ru, &s, &mut rng)
    });
    assert!(called.is_err(), "the stand-in network should panic when it is really called");
}

// ------------------------------------------------------------------ 16. ObsAbs

#[test]
fn obs_abstraction_candidates_are_a_function_of_the_key() {
    let ru = Rules::tiny();
    let mut by_key: HashMap<u64, (Obs, Vec<Action>)> = HashMap::new();
    let mut states = 0;
    let mut cand = Moves::new();
    while states < 10_000 {
        random_games(&ru, 200, 900 + states as u64, |s, m, _rng| {
            states += 1;
            let key = ObsAbs.key_actions(&ru, s, &mut cand);
            assert_eq!(cand.as_slice(), m.as_slice());
            let o = Obs::from_state(&ru, s, s.turn as usize);
            assert_eq!(key, o.key());
            match by_key.get(&key) {
                Some((po, pm)) => {
                    assert_eq!(*po, o, "two different Obs share a key");
                    assert_eq!(pm.as_slice(), m.as_slice(), "candidates differ for one key");
                }
                None => {
                    by_key.insert(key, (o, m.as_slice().to_vec()));
                }
            }
        });
    }
    assert!(by_key.len() > 200);
}

// ------------------------------------------------------------------ speed (not run by default)

/// `cargo test --release --test nn -- --ignored --nocapture forward_speed`
/// One thread. A "decision" is one trunk pass plus one head pass per legal move, including
/// building the Obs and encoding it, on positions from games of the casual heuristic
/// with 25% random moves.
#[test]
#[ignore]
fn forward_speed() {
    use std::time::Instant;
    for (ru, trunk, head, name) in [
        (Rules::house(2), vec![256, 256], 128, "house 2p, 256,256;128"),
        (Rules::house(3), vec![256, 256], 128, "house 3p, 256,256;128"),
        (Rules::house(4), vec![256, 256], 128, "house 4p, 256,256;128"),
        (Rules::tiny(), vec![128, 128], 64, "mini-game, 128,128;64"),
    ] {
        let net = Net::new(KIND_Q, &ru, &trunk, &[head], 1);
        let mut rng = Rng::new(1);
        let mut m = Moves::new();
        let mut states: Vec<State> = Vec::new();
        while states.len() < 20_000 {
            let mut s = State::new(&ru, &mut rng);
            while !s.is_over() {
                s.legal(&ru, &mut m);
                if m.n > 1 && states.len() < 20_000 {
                    states.push(s.clone());
                }
                let a = if rng.f32() < 0.25 { m.a[rng.below(m.n as u32) as usize] } else { palace::policy::heuristic_action(&ru, &s) };
                s.apply(&ru, a, &mut rng);
            }
        }
        let mut out = [0f32; 72];
        let mut sink = 0f32;
        let mut moves = 0u64;
        let mut nnz = 0u64;
        let mut sp = Sparse::new();
        for s in &states {
            s.legal(&ru, &mut m);
            moves += m.n as u64;
            encode_state(&ru, &Obs::from_state(&ru, s, s.turn as usize), &mut sp);
            nnz += sp.n as u64;
        }
        // full decisions
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            for s in &states {
                s.legal(&ru, &mut m);
                let o = Obs::from_state(&ru, s, s.turn as usize);
                net.scores(&ru, &o, &m, &mut out);
                sink += out[0];
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        // trunk only, features already encoded
        let sps: Vec<Sparse> = states
            .iter()
            .take(4000)
            .map(|s| {
                let mut sp = Sparse::new();
                encode_state(&ru, &Obs::from_state(&ru, s, s.turn as usize), &mut sp);
                sp
            })
            .collect();
        let mut zs = [0f32; MAX_WIDTH];
        let mut tb = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            for sp in &sps {
                net.trunk_forward(sp, &mut zs);
                sink += zs[0];
            }
            tb = tb.min(t.elapsed().as_secs_f64());
        }
        // encoding only
        let mut eb = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            for s in &states {
                let o = Obs::from_state(&ru, s, s.turn as usize);
                encode_state(&ru, &o, &mut sp);
                sink += sp.val[0];
            }
            eb = eb.min(t.elapsed().as_secs_f64());
        }
        let n = states.len() as f64;
        println!(
            "{}: {:.0} decisions/s ({:.1} legal moves and {:.0} active inputs per decision, {:.0} move evaluations/s); trunk pass alone {:.0}/s; Obs + position encoding alone {:.0}/s  [{}]",
            name,
            n / best,
            moves as f64 / n,
            nnz as f64 / n,
            moves as f64 / best,
            sps.len() as f64 / tb,
            n / eb,
            sink.is_finite()
        );
    }
}

/// `cargo test --release --test nn -- --ignored --nocapture exact_check_accepts_a_network`
/// The exact mini-game check runs on a network policy with no change to `exact.rs`.
/// The network is untrained, so the number only shows that the plumbing works.
#[test]
#[ignore]
fn exact_check_accepts_a_network() {
    let ru = Rules::tiny();
    for (kind, purify, name) in [(KIND_PI, 0.1, "PI purify 0.1"), (KIND_Q, 0.0, "Q greedy")] {
        let net = Net::new(kind, &ru, &[128, 128], &[64], 1);
        let pol = NnPolicy { net: &net, purify, label: String::new() };
        let t = std::time::Instant::now();
        let (e, b0, b1) = palace::exact::exploitability(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| pol.strategy(&ru, s, m, p));
        println!("untrained {}: exploitability {:.4} (seat 0 {:.4}, seat 1 {:.4}) in {:.1} s", name, e, b0, b1, t.elapsed().as_secs_f64());
        assert!(e > 0.0 && e < 2.0);
    }
}
