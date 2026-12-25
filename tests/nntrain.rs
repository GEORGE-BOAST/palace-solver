//! Tests for the learner and the training loop (src/nntrain.rs).
//! Numbering follows docs/neural-solver-spec.md, section 8.
//!
//! Every test takes one lock, so no two of them run at the same time: several start
//! their own threads and the machine rule is six threads in total.
use palace::engine::*;
use palace::nn::*;
use palace::nntrain::*;
use palace::obs::*;
use palace::policy::Policy;
use std::collections::HashSet;
use std::sync::Mutex;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// Decisions with a real choice from random games: a random legal move index and a
/// random target in [-1, 1]. Positions are distinct.
fn random_recs(ru: &Rules, want: usize, seed: u64) -> Vec<Rec> {
    let mut rng = Rng::new(seed);
    let mut m = Moves::new();
    let mut seen: HashSet<Obs> = HashSet::new();
    let mut out = Vec::new();
    while out.len() < want {
        let mut s = State::new(ru, &mut rng);
        while !s.is_over() {
            s.legal(ru, &mut m);
            if m.n > 1 && rng.below(3) == 0 && out.len() < want {
                let o = Obs::from_state(ru, &s, s.turn as usize);
                if seen.insert(o) {
                    out.push(Rec { obs: o, act: rng.below(m.n as u32) as u8, ret: rng.f32() * 2.0 - 1.0 });
                }
            }
            let a = m.a[rng.below(m.n as u32) as usize];
            s.apply(ru, a, &mut rng);
        }
    }
    out
}

/// Every weight and bias drawn from +/- `lim`, so no gradient is zero by construction.
fn randomise(net: &mut Net, lim: f32, seed: u64) {
    let mut rng = Rng::new(seed);
    for t in net.tensors_mut() {
        for x in t.iter_mut() {
            *x = (rng.f32() * 2.0 - 1.0) * lim;
        }
    }
}

// ------------------------------------------------------------------ 9. gradient check

/// Mean loss over `recs`, written again from the formulas of the spec: dense inputs,
/// double precision, no sparsity tricks. `p` holds the tensors in weight-file order.
fn reference_loss(kind: u8, ru: &Rules, trunk: &[usize], h: usize, p: &[Vec<f64>], recs: &[Rec]) -> f64 {
    let nt = trunk.len();
    let mut total = 0.0;
    let mut sp = Sparse::new();
    let mut m = Moves::new();
    for rec in recs {
        encode_state(ru, &rec.obs, &mut sp);
        let mut a: Vec<f64> = sp.to_dense(state_dim(ru.n_players)).iter().map(|&x| x as f64).collect();
        for l in 0..nt {
            let (w, b) = (&p[2 * l], &p[2 * l + 1]);
            let t = trunk[l];
            a = (0..t).map(|j| (b[j] + (0..a.len()).map(|i| a[i] * w[i * t + j]).sum::<f64>()).max(0.0)).collect();
        }
        let (wz, bz, wa, wo, bo) = (&p[2 * nt], &p[2 * nt + 1], &p[2 * nt + 2], &p[2 * nt + 3], p[2 * nt + 4][0]);
        let zs: Vec<f64> = (0..h).map(|j| bz[j] + (0..a.len()).map(|i| a[i] * wz[i * h + j]).sum::<f64>()).collect();
        rec.obs.legal(ru, &mut m);
        let outs: Vec<f64> = m
            .as_slice()
            .iter()
            .map(|&mv| {
                encode_action(ru, &rec.obs, mv, &mut sp);
                let x = sp.to_dense(ACT_DIM);
                bo + (0..h).map(|j| (zs[j] + (0..ACT_DIM).map(|k| x[k] as f64 * wa[k * h + j]).sum::<f64>()).max(0.0) * wo[j]).sum::<f64>()
            })
            .collect();
        let act = rec.act as usize;
        total += if kind == KIND_Q {
            (outs[act] - rec.ret as f64).powi(2)
        } else {
            outs.iter().map(|x| x.exp()).sum::<f64>().ln() - outs[act]
        };
    }
    total / recs.len() as f64
}

/// Backprop against central finite differences of the reference loss, for every weight.
fn gradient_check(kind: u8, ru: &Rules, trunk: &[usize], h: usize, seed: u64) {
    let name = if kind == KIND_Q { "Q" } else { "PI" };
    let mut net = Net::new(kind, ru, trunk, &[h], seed);
    randomise(&mut net, 0.4, seed + 1);
    let recs = random_recs(ru, 6, seed + 2);
    let idx: Vec<u32> = (0..recs.len() as u32).collect();
    let mut p: Vec<Vec<f64>> = net.tensors().iter().map(|t| t.iter().map(|&x| x as f64).collect()).collect();
    let mut l = Learner::new(net, 1);
    let (loss, grad) = l.gradient(ru, &recs, &idx);
    assert!((loss - l.loss(ru, &recs, &idx)).abs() < 1e-9, "forward-only loss differs from the training pass");
    let want = reference_loss(kind, ru, trunk, h, &p, &recs);
    assert!((loss - want).abs() < 1e-4 * want.abs().max(1.0), "{} loss {} but the reference gives {}", name, loss, want);
    let eps = 1e-5f64;
    let (mut checked, mut nonzero, mut worst, mut biggest) = (0u64, 0u64, 0f64, 0f64);
    let mut per_tensor_max = vec![0f64; grad.len()];
    for ti in 0..grad.len() {
        for k in 0..grad[ti].len() {
            let orig = p[ti][k];
            p[ti][k] = orig + eps;
            let up = reference_loss(kind, ru, trunk, h, &p, &recs);
            p[ti][k] = orig - eps;
            let down = reference_loss(kind, ru, trunk, h, &p, &recs);
            p[ti][k] = orig;
            let fd = (up - down) / (2.0 * eps);
            let g = grad[ti][k] as f64;
            let err = (fd - g).abs();
            assert!(err <= 1e-4 + 1e-3 * g.abs(), "{} loss, tensor {} entry {}: backprop {} but finite difference {}", name, ti, k, g, fd);
            worst = worst.max(err);
            biggest = biggest.max(g.abs());
            per_tensor_max[ti] = per_tensor_max[ti].max(g.abs());
            checked += 1;
            if g != 0.0 {
                nonzero += 1;
            }
        }
    }
    println!(
        "{} loss, {} players, trunk {:?}: {} weights checked ({} with a non-zero gradient), largest gradient {:.4}, largest difference from finite differences {:.2e}",
        name, ru.n_players, trunk, checked, nonzero, biggest, worst
    );
    // the check must have had something to bite on in every tensor. The output bias of
    // a PI network is the exception: a softmax does not change when every logit moves
    // by the same amount, so its gradient is zero.
    let n = per_tensor_max.len();
    assert!(per_tensor_max[..n - 1].iter().all(|&x| x > 1e-3), "a tensor had no gradient: {:?}", per_tensor_max);
    if kind == KIND_Q {
        assert!(per_tensor_max[n - 1] > 1e-3);
    } else {
        assert!(per_tensor_max[n - 1] < 1e-6);
    }
    assert!(biggest > 0.05);
}

#[test]
fn backprop_matches_finite_differences_q_loss() {
    let _g = lock();
    gradient_check(KIND_Q, &Rules::tiny(), &[8, 8], 6, 11);
    gradient_check(KIND_Q, &Rules::house(2), &[8, 8], 6, 12);
    gradient_check(KIND_Q, &Rules::house(3), &[8, 8], 6, 13);
    // one and three trunk layers go through the same loops
    gradient_check(KIND_Q, &Rules::tiny(), &[7], 9, 14);
    gradient_check(KIND_Q, &Rules::tiny(), &[6, 5, 4], 5, 15);
}

#[test]
fn backprop_matches_finite_differences_pi_loss() {
    let _g = lock();
    gradient_check(KIND_PI, &Rules::tiny(), &[8, 8], 6, 21);
    gradient_check(KIND_PI, &Rules::house(2), &[8, 8], 6, 22);
    gradient_check(KIND_PI, &Rules::house(4), &[8, 8], 6, 23);
    gradient_check(KIND_PI, &Rules::tiny(), &[6, 5, 4], 5, 24);
}

// ---------------------------------------------------------------- 10. Adam and fitting

#[test]
fn adam_step_matches_hand_value() {
    let _g = lock();
    // first step: m = 0.1 g, v = 0.001 g^2; after bias correction the step is lr * g / |g|
    let mut p = [1.0f32, -2.0, 0.5];
    let g = [0.5f32, -0.25, 4.0];
    let mut m = [0f32; 3];
    let mut v = [0f32; 3];
    adam_update(&mut p, &g, &mut m, &mut v, 1, 0.01);
    for (i, want) in [0.99f32, -1.99, 0.49].into_iter().enumerate() {
        assert!((p[i] - want).abs() < 1e-6, "entry {}: {} instead of {}", i, p[i], want);
        assert!((m[i] / (0.1 * g[i]) - 1.0).abs() < 1e-5 && (v[i] / (0.001 * g[i] * g[i]) - 1.0).abs() < 1e-4);
    }
    // second step with gradient g2: m = 0.09 g + 0.1 g2, v = 0.000999 g^2 + 0.001 g2^2
    let g2 = [0.1f32, 0.0, -4.0];
    adam_update(&mut p, &g2, &mut m, &mut v, 2, 0.01);
    for i in 0..3 {
        let mh = (0.09 * g[i] as f64 + 0.1 * g2[i] as f64) / (1.0 - 0.81);
        let vh = (0.000999 * (g[i] as f64).powi(2) + 0.001 * (g2[i] as f64).powi(2)) / (1.0 - 0.999f64 * 0.999);
        let want = [0.99f64, -1.99, 0.49][i] - 0.01 * mh / (vh.sqrt() + 1e-8);
        assert!((p[i] as f64 - want).abs() < 1e-5, "entry {}: {} instead of {}", i, p[i], want);
    }
    // a quadratic: minimise (x - 3)^2
    let mut x = [0f32];
    let (mut m, mut v) = ([0f32], [0f32]);
    for t in 1..=3000u64 {
        let g = [2.0 * (x[0] - 3.0)];
        adam_update(&mut x, &g, &mut m, &mut v, t, 0.01);
    }
    assert!((x[0] - 3.0).abs() < 0.01, "Adam ended at {}", x[0]);
}

/// Loss goes down on a fixed synthetic dataset, and far enough to show that the
/// network can fit it: 64 distinct positions with random targets.
#[test]
fn fits_a_fixed_dataset() {
    let _g = lock();
    let ru = Rules::house(2);
    let recs = random_recs(&ru, 64, 31);
    let idx: Vec<u32> = (0..64).collect();
    for kind in [KIND_Q, KIND_PI] {
        let mut l = Learner::new(Net::new(kind, &ru, &[48, 48], &[24], 32), 2);
        let first = l.loss(&ru, &recs, &idx);
        let mut curve = vec![first];
        for step in 1..=1500 {
            l.step(&ru, &recs, &idx, 3e-3 * (1.0 - step as f32 / 1600.0), 5.0);
            if step % 300 == 0 {
                curve.push(l.loss(&ru, &recs, &idx));
            }
        }
        let last = *curve.last().unwrap();
        println!("{} loss on 64 fixed samples, every 300 steps: {:?}", if kind == KIND_Q { "Q (squared error)" } else { "PI (cross-entropy)" }, curve.iter().map(|x| format!("{:.5}", x)).collect::<Vec<_>>());
        assert!(curve[1] < first, "loss did not go down");
        // squared error below 1e-3; a cross-entropy of 0.02 means the target move has 98%
        let bound = if kind == KIND_Q { 1e-3 } else { 0.02 };
        assert!(last < bound, "final loss {} (started at {})", last, first);
        assert_eq!(l.skipped, 0);
        assert_eq!(l.t, 1500);
    }
}

// ------------------------------------------------------------------------ 11. threads

#[test]
fn gradient_is_the_same_with_one_and_six_threads() {
    let _g = lock();
    let ru = Rules::house(2);
    let recs = random_recs(&ru, 300, 41);
    let idx: Vec<u32> = (0..300).map(|i| (i * 7 % 300) as u32).collect();
    for kind in [KIND_Q, KIND_PI] {
        let net = Net::new(kind, &ru, &[32, 32], &[16], 42);
        let (l1, g1) = Learner::new(net.clone(), 1).gradient(&ru, &recs, &idx);
        let (l6, g6) = Learner::new(net, 6).gradient(&ru, &recs, &idx);
        let (mut diff, mut norm) = (0f64, 0f64);
        for (a, b) in g1.iter().zip(&g6) {
            for (x, y) in a.iter().zip(b) {
                diff += (*x as f64 - *y as f64).powi(2);
                norm += (*x as f64).powi(2);
            }
        }
        assert!(norm > 0.0 && (diff / norm).sqrt() < 1e-5, "relative difference {}", (diff / norm).sqrt());
        assert!((l1 - l6).abs() < 1e-9 * l1.abs().max(1.0));
    }
}

// ---------------------------------------------------------------------- 13. reservoir

#[test]
fn reservoir_weighting() {
    let _g = lock();
    let (cap, n) = (2000usize, 200_000u64);
    for (recency, lo, hi) in [(1.0, 0.48, 0.52), (2.0, 0.64, 0.69)] {
        let mut r: Reservoir<u64> = Reservoir::new(cap, recency);
        let mut rng = Rng::new(51);
        for t in 0..n {
            r.offer(t, &mut rng);
            assert!(r.items.len() <= cap);
            if t < cap as u64 {
                assert_eq!(r.items.len() as u64, t + 1);
            }
        }
        assert_eq!(r.items.len(), cap);
        assert_eq!(r.offered, n);
        // mean arrival time of what was kept: 1/2 of the stream when uniform, 2/3 when
        // the chance of being kept grows in proportion to the arrival time
        let mean = r.items.iter().sum::<u64>() as f64 / cap as f64 / n as f64;
        let quarters: Vec<usize> = (0..4).map(|q| r.items.iter().filter(|&&x| x * 4 / n == q).count()).collect();
        println!("recency {}: mean arrival {:.3} of the stream, kept per quarter {:?}", recency, mean, quarters);
        assert!(mean > lo && mean < hi, "recency {}: mean arrival {:.3}", recency, mean);
        if recency == 1.0 {
            assert!(quarters.iter().all(|&c| c > 430 && c < 570), "not uniform: {:?}", quarters);
        } else {
            assert!(quarters[0] < quarters[1] && quarters[1] < quarters[2] && quarters[2] < quarters[3], "later items not favoured: {:?}", quarters);
        }
    }
}

// ------------------------------------------------------------- self-play and the loop

#[test]
fn self_play_records_are_sound_and_repeatable() {
    let _g = lock();
    for ru in [Rules::tiny(), Rules::house(2), Rules::house(3)] {
        let q = Net::new(KIND_Q, &ru, &[32, 32], &[16], 61);
        for net in [Some(&q), None] {
            let a = play_round(&ru, net, 40, 5, 3, 0.2, 0.3, 1);
            let b = play_round(&ru, net, 40, 5, 3, 0.2, 0.3, 6);
            assert_eq!(a.steps.len(), b.steps.len(), "thread count changed the games");
            assert!(a.plies == b.plies && a.draws == b.draws);
            let mut m = Moves::new();
            let (mut explored, mut results) = (0, HashSet::new());
            for (x, y) in a.steps.iter().zip(&b.steps) {
                assert!(x.obs == y.obs && x.taken == y.taken && x.best == y.best && x.ret == y.ret);
                x.obs.legal(&ru, &mut m);
                assert!(m.n > 1 && (x.taken as usize) < m.n && (x.best as usize) < m.n);
                if x.taken != x.best {
                    explored += 1;
                }
                results.insert(x.ret.to_bits());
            }
            assert!(explored > 0, "no exploration moves were played");
            let lose = -1.0 / (ru.n_players as f32 - 1.0);
            assert!(results.iter().all(|&r| [1.0f32, 0.0, lose].contains(&f32::from_bits(r))));
            let c = play_round(&ru, net, 40, 5, 4, 0.2, 0.3, 1);
            assert!(c.steps.len() != a.steps.len() || c.steps.iter().zip(&a.steps).any(|(x, y)| x.obs != y.obs), "another round gave the same games");
        }
    }
}

/// The result stored with each decision is the result for the player who made it.
/// `Step` does not say who moved, so the test plays every game a second time beside
/// `play_one`: the same random numbers, the recorded moves, its own note of the seat at
/// each decision, and the winner read from the final state.
#[test]
fn self_play_results_go_to_the_seat_that_moved() {
    let _g = lock();
    let (eps, eps_setup) = (0.2f32, 0.3f32);
    for ru in [Rules::tiny(), Rules::house(2), Rules::house(3), Rules::house(4)] {
        let q = Net::new(KIND_Q, &ru, &[32, 32], &[16], 71);
        let lose = -1.0 / (ru.n_players as f32 - 1.0);
        let (mut wins, mut losses, mut draws) = (0u32, 0u32, 0u32);
        let mut winners = HashSet::new();
        for net in [Some(&q), None] {
            for g in 0..60u64 {
                let seed = 1000 + 17 * g;
                let mut steps = Vec::new();
                let (plies, winner) = play_one(&ru, net, eps, eps_setup, &mut Rng::new(seed), &mut steps);
                // the second playing of the same game
                let mut rng = Rng::new(seed);
                let mut s = State::new(&ru, &mut rng);
                let mut m = Moves::new();
                let mut seats = Vec::new();
                while !s.is_over() {
                    s.legal(&ru, &mut m);
                    if m.n == 1 {
                        s.apply(&ru, m.a[0], &mut rng);
                        continue;
                    }
                    let st = &steps[seats.len()];
                    assert!(st.obs == Obs::from_state(&ru, &s, s.turn as usize), "the record is not what the mover saw");
                    seats.push(s.turn as usize);
                    // the random numbers play_one draws for its exploration choice
                    let e = if net.is_none() { 0.25 } else if s.stage == SETUP { eps_setup } else { eps };
                    if rng.f32() < e {
                        rng.below(m.n as u32);
                    }
                    s.apply(&ru, m.a[st.taken as usize], &mut rng);
                }
                assert_eq!((seats.len(), s.ply, s.winner), (steps.len(), plies, winner), "the second playing took another course");
                winners.insert(winner);
                for (st, &seat) in steps.iter().zip(&seats) {
                    let want = if winner < 0 { 0.0 } else if winner as usize == seat { 1.0 } else { lose };
                    assert_eq!(st.ret, want, "seat {} got {} in a game won by {}", seat, st.ret, winner);
                    match want {
                        w if w == 1.0 => wins += 1,
                        w if w == 0.0 => draws += 1,
                        _ => losses += 1,
                    }
                }
            }
        }
        // the check had both signs to look at, and more than one seat won (an untrained
        // network draws most full games at the action cap; the heuristic games end)
        println!("{} players: decisions of the winner {}, of a loser {}, of drawn games {}; winning seats {:?}", ru.n_players, wins, losses, draws, winners);
        assert!(wins > 0 && losses > 0 && winners.iter().filter(|&&w| w >= 0).count() >= 2, "{} wins, {} losses, {} drawn, winners {:?}", wins, losses, draws, winners);
    }
}

/// `--vs-heuristic` / `--vs-table`: a guest player in one seat. With no guests the
/// round is `play_round` to the last record; with a guest in every game only the
/// network's seat is recorded, each record is what that seat saw with the result for
/// that seat, and the guest's moves are the guest's own.
#[test]
fn guest_games_record_only_the_networks_decisions() {
    let _g = lock();
    use palace::policy::{heuristic_action, HeuristicP};
    let ru = Rules::house(2);
    let q = Net::new(KIND_Q, &ru, &[32, 32], &[16], 81);
    let a = play_round(&ru, Some(&q), 30, 9, 2, 0.2, 0.3, 3);
    let b = play_round_vs(&ru, Some(&q), 30, 9, 2, 0.2, 0.3, 3, &[]);
    assert!(a.steps.len() == b.steps.len() && a.plies == b.plies);
    assert!(a.steps.iter().zip(&b.steps).all(|(x, y)| x.obs == y.obs && x.taken == y.taken && x.ret == y.ret));
    // the choice of guest games does not depend on the thread count, and a share of
    // one half gives some games of each kind
    let h1 = play_round_vs(&ru, Some(&q), 60, 9, 2, 0.2, 0.3, 1, &[(0.5, &HeuristicP)]);
    let h6 = play_round_vs(&ru, Some(&q), 60, 9, 2, 0.2, 0.3, 6, &[(0.5, &HeuristicP)]);
    assert!(h1.steps.len() == h6.steps.len() && h1.plies == h6.plies);
    let all = play_round_vs(&ru, Some(&q), 60, 9, 2, 0.2, 0.3, 1, &[(1.0, &HeuristicP)]);
    let none = play_round_vs(&ru, Some(&q), 60, 9, 2, 0.2, 0.3, 1, &[]);
    assert!(h1.plies != all.plies && h1.plies != none.plies, "a share of one half behaved like all or none");

    // one game at a time, played a second time by the test. The recorded seat is an
    // untrained network in the first half (it loses every game) and the warm-start
    // player in the second (it wins some), so both results are seen.
    let (eps, eps_setup) = (0.2f32, 0.3f32);
    let (mut wins, mut losses, mut guest_moves) = (0, 0, 0);
    for g in 0..160u64 {
        let net = if g < 80 { Some(&q) } else { None };
        let seat = (g % 2) as usize;
        let seed = 3000 + 13 * g;
        let mut steps = Vec::new();
        let (plies, winner) = play_one_vs(&ru, net, eps, eps_setup, &mut Rng::new(seed), &mut steps, Some((&HeuristicP, seat)));
        let mut rng = Rng::new(seed);
        let mut s = State::new(&ru, &mut rng);
        let mut m = Moves::new();
        let mut k = 0;
        while !s.is_over() {
            s.legal(&ru, &mut m);
            if m.n == 1 {
                s.apply(&ru, m.a[0], &mut rng);
                continue;
            }
            let me = s.turn as usize;
            if me == seat {
                // the guest: no record, no exploration, no random numbers
                guest_moves += 1;
                let a = heuristic_action(&ru, &s);
                s.apply(&ru, a, &mut rng);
                continue;
            }
            let st = &steps[k];
            k += 1;
            assert!(st.obs == Obs::from_state(&ru, &s, me), "the record is not what the network's seat saw");
            if rng.f32() < (if net.is_none() { 0.25 } else if s.stage == SETUP { eps_setup } else { eps }) {
                rng.below(m.n as u32);
            }
            s.apply(&ru, m.a[st.taken as usize], &mut rng);
        }
        assert_eq!((k, s.ply, s.winner), (steps.len(), plies, winner), "the second playing took another course");
        let want = if winner < 0 { 0.0 } else if winner as usize == seat { -1.0 } else { 1.0 };
        assert!(steps.iter().all(|st| st.ret == want), "a record holds the guest's result");
        if want > 0.0 {
            wins += 1;
        } else if want < 0.0 {
            losses += 1;
        }
    }
    println!("160 games against the casual heuristic: network seat won {}, lost {}; {} guest decisions left unrecorded", wins, losses, guest_moves);
    assert!(wins > 0 && losses > 0 && guest_moves > 0);

    // the settings: shares are checked, kept across a resume file, and refused in the mini-game
    assert!(Cfg::from_args(&args("--rules house --secs 5 --vs-heuristic 0.7 --vs-table 0.4")).is_err());
    assert!(Cfg::from_args(&args("--rules tiny --vs-heuristic 0.5")).is_err());
    let c = Cfg::from_args(&args("--rules house --secs 5 --vs-heuristic 0.5")).unwrap();
    assert!(c.vs_heuristic == 0.5 && c.vs_table == 0.0);
    let d = Cfg::from_args(&args("--rules house --secs 5")).unwrap();
    assert!(d.vs_heuristic == 0.0 && d.vs_table == 0.0, "plain self-play must stay the default");
}

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(|x| x.to_string()).collect()
}

fn fresh_dir(name: &str) -> String {
    let dir = format!("target/nn-test-{}", name);
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Complete games with the network in every seat; every move is checked.
fn plays_legal_games(ru: &Rules, net: &Net, purify: f32, games: usize, seed: u64) -> (f64, f64) {
    let pol = NnPolicy { net, purify, label: String::new() };
    let mut rng = Rng::new(seed);
    let mut m = Moves::new();
    let (mut plies, mut draws) = (0u64, 0u64);
    for _ in 0..games {
        let mut s = State::new(ru, &mut rng);
        while !s.is_over() {
            let a = pol.choose(ru, &s, &mut rng);
            s.legal(ru, &mut m);
            assert!(m.contains(a), "illegal move {:?}; legal: {:?}", a, m.as_slice());
            s.apply(ru, a, &mut rng);
            s.check(ru);
            assert!(s.ply <= ru.max_plies);
        }
        plies += s.ply as u64;
        if s.winner < 0 {
            draws += 1;
        }
    }
    (plies as f64 / games as f64, draws as f64 / games as f64)
}

#[test]
fn settings_parse_and_reject() {
    let _g = lock();
    let c = Cfg::from_args(&args("--rules tiny")).unwrap();
    assert!(c.tiny && c.players == 2 && c.trunk == vec![128, 128] && c.head == 64 && c.batch == 512 && c.round_games == 2000);
    assert!(c.games == 8_000_000 && c.secs == 0.0 && !c.prior_heuristic && c.out == "strategy/nn/tiny");
    let c = Cfg::from_args(&args("--players 3 --hours 0.5 --trunk 64,32 --head 16 --eps 0.1")).unwrap();
    assert!(!c.tiny && c.players == 3 && c.secs == 1800.0 && c.trunk == vec![64, 32] && c.head == 16 && c.prior_heuristic);
    assert!(c.eps == 0.1 && c.eps_end == 0.1 && c.eps_setup == 0.15 && c.eps_setup_end == 0.05 && c.out == "strategy/nn/3p");
    for bad in ["--rules poker", "--players 5", "--rules tiny --players 3", "--threads 7", "--threads 0", "--trunk 9999", "--games many", "--speed 3", "--games", "--rules tiny --prior heuristic", "--batch 0"] {
        assert!(Cfg::from_args(&args(bad)).is_err(), "accepted: {}", bad);
    }
    assert!(Cfg::from_args(&args("--resume target/nn-test-none/missing")).is_err());
}

// --------------------------------------------------------------------- 15. determinism

/// Mini-game training on one thread, 20,000 games, same seed twice: identical files.
/// A different seed gives different weights.
#[test]
fn training_is_repeatable_on_one_thread() {
    let _g = lock();
    let dir = fresh_dir("repeat");
    let run = |name: &str, seed: u64| {
        let c = Cfg::from_args(&args(&format!("--rules tiny --games 20000 --threads 1 --seed {} --out {}/{} --final-pi-steps 30 --eval-every 0 --quiet 1", seed, dir, name))).unwrap();
        let o = train(&c).unwrap();
        assert_eq!(o.games, 20000);
        (std::fs::read(c.q_ckpt()).unwrap(), std::fs::read(c.pi_ckpt()).unwrap(), std::fs::read(c.q_final()).unwrap(), std::fs::read(c.pi_final()).unwrap())
    };
    let a = run("a", 7);
    let b = run("b", 7);
    assert!(a == b, "two runs with the same seed differ");
    let c = run("c", 8);
    assert!(a.0 != c.0 && a.1 != c.1);
    std::fs::remove_dir_all(&dir).ok();
}

// ------------------------------------------------------------ the loop, short version

/// A short mini-game run on six threads: it completes, the files load, both networks
/// play legal games, the losses are finite, and a resumed run carries on from the
/// checkpoint to a larger budget.
#[test]
fn short_training_run_and_resume() {
    let _g = lock();
    let ru = Rules::tiny();
    let dir = fresh_dir("short");
    let base = format!("--rules tiny --threads 6 --seed 3 --final-pi-steps 100 --eval-every 0 --quiet 1 --out {}/run", dir);
    let c = Cfg::from_args(&args(&format!("{} --games 30000", base))).unwrap();
    let o = train(&c).unwrap();
    assert_eq!((o.games, o.session_games, o.skipped_steps), (30000, 30000, 0));
    assert!(o.q_loss.is_finite() && o.pi_loss.is_finite() && o.q_steps > 0 && o.pi_steps > 100);
    // an untrained network scores about 0.5 squared error; the result is +1 or -1 most of the time
    assert!(o.q_loss < 0.9, "Q loss {}", o.q_loss);
    let q = Net::load_for(&c.q_final(), &ru).unwrap();
    let pi = Net::load_for(&c.pi_final(), &ru).unwrap();
    assert!(q.kind == KIND_Q && pi.kind == KIND_PI && q.games == 30000 && pi.games == 30000);
    plays_legal_games(&ru, &q, 0.0, 2000, 1);
    plays_legal_games(&ru, &pi, 0.0, 2000, 2);
    plays_legal_games(&ru, &pi, 0.1, 2000, 3);
    // the full-precision checkpoint is what training left in memory
    assert!(Net::load_for(&c.q_ckpt(), &ru).unwrap() == o.q && Net::load_for(&c.pi_ckpt(), &ru).unwrap() == o.pi);
    let state_at_30000 = std::fs::read(c.opt_path()).unwrap();

    // resume with a larger budget: settings come from the state file
    let r = Cfg::from_args(&args(&format!("--resume {}/run --games 40000 --quiet 1", dir))).unwrap();
    assert!(r.resume && r.tiny && r.seed == 3 && r.final_pi_steps == 100 && r.threads == 6 && r.eval_every == 0 && r.games == 40000);
    let o2 = train(&r).unwrap();
    assert_eq!((o2.games, o2.session_games), (40000, 10000));
    assert!(o2.q_steps > o.q_steps && o2.q != o.q);
    assert_eq!(Net::load_for(&r.q_final(), &ru).unwrap().games, 40000);
    // nothing to do: the budget is already used up
    let o3 = train(&r).unwrap();
    assert_eq!((o3.games, o3.session_games), (40000, 0));
    assert!(o3.q == o2.q);

    // a checkpoint is one file. Put the older state file beside the newer network
    // files, as a kill in the middle of saving could once leave them: the resumed run
    // must carry on from the older checkpoint as a whole (its weights, its optimiser
    // state, its game count), not mix it with the newer weights.
    std::fs::write(r.opt_path(), &state_at_30000).unwrap();
    assert_eq!(Net::load_for(&r.q_ckpt(), &ru).unwrap().games, 40000);
    let t = Cfg::from_args(&args(&format!("--resume {}/run --quiet 1", dir))).unwrap();
    assert_eq!(t.games, 30000);
    let o4 = train(&t).unwrap();
    assert_eq!((o4.games, o4.session_games), (30000, 0));
    assert!(o4.q == o.q && o4.pi == o.pi, "the resumed run did not start from the weights of its own checkpoint");
    assert!(Net::load_for(&t.q_ckpt(), &ru).unwrap() == o.q && Net::load_for(&t.pi_ckpt(), &ru).unwrap() == o.pi);
    // and it trains on from there
    let t = Cfg::from_args(&args(&format!("--resume {}/run --games 34000 --quiet 1", dir))).unwrap();
    let o5 = train(&t).unwrap();
    assert_eq!((o5.games, o5.session_games), (34000, 4000));
    assert!(o5.q != o.q && o5.q_loss.is_finite());

    // a damaged state file is refused
    let mut b = std::fs::read(r.opt_path()).unwrap();
    let n = b.len();
    b[n / 2] ^= 1;
    std::fs::write(r.opt_path(), &b).unwrap();
    assert!(Cfg::from_args(&args(&format!("--resume {}/run", dir))).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

/// The same loop under the house rules with the heuristic warm start, 2 and 3 players.
#[test]
fn short_full_game_run() {
    let _g = lock();
    for n in [2usize, 3] {
        let ru = Rules::house(n);
        let dir = fresh_dir(&format!("house{}", n));
        let c = Cfg::from_args(&args(&format!(
            "--players {} --games 1536 --threads 6 --trunk 48,48 --head 24 --warm-games 512 --final-pi-steps 20 --eval-every 0 --quiet 1 --out {}/run",
            n, dir
        )))
        .unwrap();
        let o = train(&c).unwrap();
        assert_eq!((o.games, o.skipped_steps), (1536, 0));
        assert!(o.q_loss.is_finite() && o.pi_loss.is_finite() && o.pi_steps > 20);
        let q = Net::load_for(&c.q_final(), &ru).unwrap();
        let pi = Net::load_for(&c.pi_final(), &ru).unwrap();
        plays_legal_games(&ru, &q, 0.0, 100, 1);
        plays_legal_games(&ru, &pi, 0.1, 100, 2);
        std::fs::remove_dir_all(&dir).ok();
    }
}

// ------------------------------------------------- information-set check of a policy

/// The exact exploitability calls a policy on full states. This is the check that the
/// policy answers from the mover's information set only: network policies must pass on
/// every node of the mini-game tree, and a policy that peeks at the opponent's hand
/// must be caught.
#[test]
fn infoset_check_passes_networks_and_catches_a_peeking_policy() {
    use palace::exact::infoset_check;
    use std::collections::HashMap;
    let _g = lock();
    let ru = Rules::tiny();
    let mut q = Net::new(KIND_Q, &ru, &[16, 16], &[8], 5);
    let mut pi = Net::new(KIND_PI, &ru, &[16, 16], &[8], 6);
    randomise(&mut q, 0.5, 7);
    randomise(&mut pi, 0.5, 8);
    let c = tiny_infoset_check(&q, &pi);
    for x in &c {
        assert_eq!(x.mismatches, 0, "a network policy used hidden information: {:?}", x);
        assert!(x.nodes > 100_000 && x.infosets > 10_000 && x.infosets < x.nodes, "{:?}", x);
        assert!(x.bad_dists == 0 && x.max_sum_err < 1e-4 && x.ok(), "{:?}", x);
    }
    assert!(infoset_line(&c).contains("no hidden information"));
    // "0 mismatches" must not be the trivial pass of a policy that ignores what it is
    // shown: each of the three policies gives different answers at information sets
    // that offer the same moves. Checked on the first 20,000 answers of a tree walk.
    for (name, net, purify) in [("PI purify 0.1", &pi, 0.1f32), ("PI raw", &pi, 0.0), ("greedy Q", &q, 0.0)] {
        let pol = NnPolicy { net, purify, label: String::new() };
        let seen: Mutex<(u32, HashMap<Vec<Action>, Vec<u32>>, u32, u32)> = Mutex::new((0, HashMap::new(), 0, 0));
        infoset_check(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| {
            pol.strategy(&ru, s, m, p);
            let mut g = seen.lock().unwrap();
            if m.n > 1 && g.0 < 20_000 {
                g.0 += 1;
                let bits: Vec<u32> = p[..m.n].iter().map(|x| x.to_bits()).collect();
                let first = g.1.entry(m.a[..m.n].to_vec()).or_insert_with(|| bits.clone()).clone();
                if first == bits {
                    g.2 += 1;
                } else {
                    g.3 += 1;
                }
            }
        });
        let g = seen.lock().unwrap();
        println!("{}: {} move lists among {} answers; {} answers equal to the first for their move list, {} different", name, g.1.len(), g.0, g.2, g.3);
        assert!(g.0 == 20_000 && g.3 > 1000, "{} answers almost the same everywhere: {} of {} differ", name, g.3, g.0);
    }
    // an honest policy made by hand passes too, over the same nodes
    let honest = infoset_check(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| {
        s.legal(&ru, m);
        for i in 0..m.n {
            p[i] = 1.0 / m.n as f32;
        }
    });
    assert!(honest.ok());
    assert_eq!((honest.nodes, honest.infosets), (c[0].nodes, c[0].infosets));
    // a cheat: the move depends on the opponent's hidden hand
    let peek = infoset_check(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| {
        s.legal(&ru, m);
        let opp = 1 - s.turn as usize;
        let k = (pack(&s.hand[opp]) % 7) as usize % m.n;
        for i in 0..m.n {
            p[i] = if i == k { 1.0 } else { 0.0 };
        }
    });
    assert!(peek.mismatches > 1000 && peek.max_diff == 1.0 && !peek.ok(), "the check missed a policy that reads the opponent's hand: {:?}", peek);
    assert!(peek.bad_dists == 0);
    let mut cheat = c;
    cheat[1] = peek;
    assert!(infoset_line(&cheat).contains("NOT valid") && !infoset_line(&cheat).contains("are exact"));
    println!("information-set check: {} nodes, {} information sets; networks 0 mismatches, peeking policy {} mismatches", c[0].nodes, c[0].infosets, peek.mismatches);
}

/// The exact figures are only true for a policy whose answers are probability
/// distributions. One that returns a NaN, a negative number or probabilities that do
/// not sum to 1 loses lines of play in the best-response walk, which makes it look
/// harder to exploit than it is. Such a policy must get NaN, not a number, and the
/// information-set check must report it and must not call the figures exact.
#[test]
fn exact_check_refuses_answers_that_are_not_distributions() {
    use palace::exact::{dist_err, exploitability, infoset_check, DIST_TOL};
    let _g = lock();
    let ru = Rules::tiny();
    assert!(dist_err(&[0.25, 0.75]) <= DIST_TOL && dist_err(&[1.0]) == 0.0);
    assert!(dist_err(&[f32::NAN, 1.0]) == f32::INFINITY && dist_err(&[1.5, -0.5]) == f32::INFINITY && dist_err(&[f32::INFINITY]) == f32::INFINITY);
    assert!((dist_err(&[0.25, 0.25]) - 0.5).abs() < 1e-6 && dist_err(&[0.6, 0.6]) > DIST_TOL);

    // uniform play, the reference: a number, and the known one (logs/exact.txt)
    let uniform = |s: &State, m: &mut Moves, p: &mut [f32; 72]| {
        s.legal(&ru, m);
        for i in 0..m.n {
            p[i] = 1.0 / m.n as f32;
        }
    };
    let (e, _, _) = exploitability(&ru, &uniform);
    assert!((e - 0.5403).abs() < 1e-3, "uniform random play: {}", e);
    let good = infoset_check(&ru, &uniform);
    assert!(good.ok() && good.bad_dists == 0 && good.max_sum_err < 1e-5);

    // uniform play spoiled in three ways, each only where the mover holds exactly two
    // cards and has a choice, so most of the tree is still answered properly
    let rr = &ru;
    let spoil = |kind: u8| {
        move |s: &State, m: &mut Moves, p: &mut [f32; 72]| {
            s.legal(rr, m);
            for i in 0..m.n {
                p[i] = 1.0 / m.n as f32;
            }
            let held: u32 = s.hand[s.turn as usize].iter().map(|&c| c as u32).sum();
            if m.n > 1 && held == 2 {
                match kind {
                    0 => p[0] = f32::NAN,
                    1 => p[0] = 0.0,
                    _ => {
                        p[0] += 1.0;
                        p[1] -= 1.0;
                    }
                }
            }
        }
    };
    for (kind, what) in [(0u8, "a NaN"), (1, "a sum below 1"), (2, "a negative probability")] {
        let f = spoil(kind);
        let c = infoset_check(&ru, &f);
        assert!(c.bad_dists > 100 && !c.ok(), "{}: {:?}", what, c);
        assert_eq!(c.mismatches, 0, "{}: the spoiled policy still answers from the information set", what);
        assert!(c.max_sum_err > DIST_TOL && !c.max_sum_err.is_nan(), "{}: {:?}", what, c);
        let line = infoset_line(&[good, c, good]);
        assert!(line.contains("NOT valid") && !line.contains("are exact"), "{}: {}", what, line);
        let (e, b0, b1) = exploitability(&ru, &f);
        assert!(e.is_nan() && b0.is_nan() && b1.is_nan(), "{}: exploitability {} ({} / {}) instead of NaN", what, e, b0, b1);
        println!("{}: {} of {} answers are not distributions; exploitability reported as {}", what, c.bad_dists, c.nodes, e);
    }
    assert!(infoset_line(&[good, infoset_check(&ru, &spoil(0)), good]).contains("NOT PROBABILITY DISTRIBUTIONS"));

    // A network cannot be such a policy, whatever its weights: `nn::softmax` and the
    // best-move search turn scores that are not finite into one certain move. With a
    // NaN in the output bias of both networks every score is NaN, every answer is
    // still a distribution, and the figures are true numbers for a (bad) policy.
    let mut pi = Net::new(KIND_PI, &ru, &[16, 16], &[8], 6);
    let mut q = Net::new(KIND_Q, &ru, &[16, 16], &[8], 5);
    for net in [&mut pi, &mut q] {
        let mut t = net.tensors_mut();
        let last = t.len() - 1;
        t[last][0] = f32::NAN;
    }
    let mut sc = [0f32; 72];
    let mut m = Moves::new();
    let s0 = State::new(&ru, &mut Rng::new(1));
    s0.legal(&ru, &mut m);
    pi.scores(&ru, &Obs::from_state(&ru, &s0, s0.turn as usize), &m, &mut sc);
    assert!(m.n > 1 && sc[..m.n].iter().all(|x| x.is_nan()), "the NaN did not reach the scores");
    let c = tiny_infoset_check(&q, &pi);
    let r = tiny_exploitability(&q, &pi);
    println!("networks whose every score is NaN: bad answers {} / {} / {}, exploitability {:.4} / {:.4} / {:.4}", c[0].bad_dists, c[1].bad_dists, c[2].bad_dists, r[0].0, r[1].0, r[2].0);
    assert!(c.iter().all(|x| x.ok()) && r.iter().all(|x| x.0.is_finite() && x.0 > 0.25));
}

// ------------------------------------------- the tabular stand-in of `palace nn-feat`

/// The table-based learner behind `palace nn-feat` (gate 2 of the spec): repeatable
/// from its seed, its policies are probability distributions that depend on the
/// mover's information set only, and 250,000 games bring the averaged policy well
/// under the casual heuristic (0.107). The full figures are in logs/nn-feat.txt.
#[test]
fn tabular_stand_in_learns_and_is_repeatable() {
    use palace::exact::infoset_check;
    use palace::nnfeat::{Tab, TabCfg};
    let _g = lock();
    let ru = Rules::tiny();
    let cfg = TabCfg { eps: 0.05, step: 0.01, linear: true, seed: 1 };
    let mut a = Tab::new(cfg);
    a.play(&ru, 250_000);
    let ra = a.exploitability(&ru);
    // the same games in two parts give the same tables
    let mut b = Tab::new(cfg);
    b.play(&ru, 100_000);
    b.play(&ru, 150_000);
    assert_eq!((a.games, a.infosets()), (b.games, b.infosets()));
    assert_eq!(ra, b.exploitability(&ru));
    let mut c = Tab::new(TabCfg { seed: 2, ..cfg });
    c.play(&ru, 250_000);
    assert!(c.exploitability(&ru) != ra, "another seed gave the same result");
    println!("tabular stand-in, 250,000 games, {} keys: average policy purify 0.1 {:.4}, raw {:.4}, greedy table {:.4}", a.infosets(), ra[0], ra[1], ra[2]);
    assert!(ra[0] < 0.05 && ra[1] < 0.06 && ra[2] < 0.1, "{:?}", ra);
    for purify in [0.1, 0.0] {
        let chk = infoset_check(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| a.average(&ru, s, m, p, purify));
        assert!(chk.ok() && chk.nodes > 100_000, "{:?}", chk);
    }
    let chk = infoset_check(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| a.greedy(&ru, s, m, p));
    assert!(chk.ok(), "{:?}", chk);
}

// ------------------------------------------------------------------ 17. learning test

/// Self-play learning must work, not only run: 150,000 mini-game games from random
/// weights on six threads, then the exact check. Both the averaged policy network
/// (purify 0.1) and the greedy value network must come out below 0.25, where uniform
/// random play is at 0.540. Five seeds measured 0.049 to 0.104 for PI and 0.007 to
/// 0.043 for greedy Q at this length, so the bound has room for the run-to-run
/// differences of a six-thread run; it does not ask for the casual heuristic's 0.107.
/// The real figure comes from a full run and `palace nn-exact`.
#[test]
fn self_play_learns_the_mini_game() {
    let _g = lock();
    let ru = Rules::tiny();
    let dir = fresh_dir("learn");
    let c = Cfg::from_args(&args(&format!("--rules tiny --games 150000 --threads 6 --seed 1 --final-pi-steps 300 --eval-every 0 --quiet 1 --out {}/run", dir))).unwrap();
    let o = train(&c).unwrap();
    assert_eq!((o.games, o.skipped_steps), (150000, 0));
    let q = Net::load_for(&c.q_final(), &ru).unwrap();
    let pi = Net::load_for(&c.pi_final(), &ru).unwrap();
    let r = tiny_exploitability(&q, &pi);
    let chk = tiny_infoset_check(&q, &pi);
    println!(
        "150,000 games in {:.1} s: exact exploitability PI purify 0.1 {:.4}, PI raw {:.4}, greedy Q {:.4} (uniform random 0.540); Q loss {:.4}, PI loss {:.4}",
        o.secs, r[0].0, r[1].0, r[2].0, o.q_loss, o.pi_loss
    );
    assert!(chk.iter().all(|x| x.ok()), "{}", infoset_line(&chk));
    assert!(r[0].0 < 0.25, "PI (purify 0.1) exploitability {:.4} after 150,000 games", r[0].0);
    assert!(r[2].0 < 0.25, "greedy Q exploitability {:.4} after 150,000 games", r[2].0);
    std::fs::remove_dir_all(&dir).ok();
}

/// `cargo test --release --test nntrain -- --ignored --nocapture smoke_60s`
/// Sixty seconds of mini-game training on six threads from a fixed seed. The run must
/// stop on the clock, both networks must play legal games, and PI (purify 0.1) must be
/// clearly better than uniform random play (0.54) in the exact check. The bound is
/// loose on purpose; the real figure comes from a full run and `palace nn-exact`.
/// (`self_play_learns_the_mini_game` is the form of this test that runs by default.)
#[test]
#[ignore]
fn smoke_60s() {
    let _g = lock();
    let ru = Rules::tiny();
    let dir = fresh_dir("smoke");
    let c = Cfg::from_args(&args(&format!("--rules tiny --secs 60 --threads 6 --seed 1 --eval-every 0 --log-secs 10 --out {}/smoke", dir))).unwrap();
    let o = train(&c).unwrap();
    println!(
        "smoke run: {} games in {:.1} s ({:.0} games/s); playing {:.1} s, learning {:.1} s; {} Q steps, {} PI steps; {:.0} samples/s while learning; Q loss {:.4}, PI loss {:.4}",
        o.games,
        o.secs,
        o.games as f64 / o.secs,
        o.play_secs,
        o.learn_secs,
        o.q_steps,
        o.pi_steps,
        (o.q_samples + o.pi_samples) as f64 / o.learn_secs,
        o.q_loss,
        o.pi_loss
    );
    // the 60 s cover the games; the 3,000 final PI steps come on top (5 to 15 s here,
    // more on a busy machine). The game budget alone would take several minutes, so
    // the upper bound still shows that the clock stopped the run.
    assert!(o.secs >= 60.0 && o.secs < 150.0, "the run took {:.1} s", o.secs);
    assert!(o.games < 8_000_000, "the run ended on its game budget, not on the clock");
    assert_eq!(o.skipped_steps, 0);
    let q = Net::load_for(&c.q_final(), &ru).unwrap();
    let pi = Net::load_for(&c.pi_final(), &ru).unwrap();
    for (net, purify, name) in [(&q, 0.0, "greedy Q"), (&pi, 0.0, "PI raw"), (&pi, 0.1, "PI purify 0.1")] {
        let (plies, draws) = plays_legal_games(&ru, net, purify, 20_000, 5);
        println!("{}: 20,000 legal games, {:.1} actions per game, {:.1}% drawn", name, plies, 100.0 * draws);
    }
    let r = tiny_exploitability(&q, &pi);
    println!("exact exploitability after 60 s (half-precision files): PI purify 0.1 {:.4}, PI raw {:.4}, greedy Q {:.4}", r[0].0, r[1].0, r[2].0);
    println!("{}", infoset_line(&tiny_infoset_check(&q, &pi)));
    assert!(r[0].0 < 0.25, "PI exploitability {:.4}", r[0].0);
    std::fs::remove_dir_all(&dir).ok();
}
