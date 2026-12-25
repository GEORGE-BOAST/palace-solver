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

// -------------------------------------------------- 17. learning smoke test, 60 seconds

/// `cargo test --release --test nntrain -- --ignored --nocapture smoke_60s`
/// Sixty seconds of mini-game training on six threads from a fixed seed. The run must
/// complete, both networks must play legal games, and PI (purify 0.1) must be clearly
/// better than uniform random play (0.54) in the exact check. The bound is loose on
/// purpose; the real figure comes from a full run and `palace nn-exact`.
// ------------------------------------------------- information-set check of a policy

/// The exact exploitability calls a policy on full states. This is the check that the
/// policy answers from the mover's information set only: network policies must pass on
/// every node of the mini-game tree, and a policy that peeks at the opponent's hand
/// must be caught.
#[test]
fn infoset_check_passes_networks_and_catches_a_peeking_policy() {
    use palace::exact::infoset_check;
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
        assert!(x.max_sum_err < 1e-4, "{:?}", x);
    }
    assert!(infoset_line(&c).contains("no hidden information"));
    // the networks are not constant: over the information sets they pick different moves
    let honest = infoset_check(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| {
        s.legal(&ru, m);
        for i in 0..m.n {
            p[i] = 1.0 / m.n as f32;
        }
    });
    assert_eq!(honest.mismatches, 0);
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
    assert!(peek.mismatches > 1000 && peek.max_diff == 1.0, "the check missed a policy that reads the opponent's hand: {:?}", peek);
    println!("information-set check: {} nodes, {} information sets; networks 0 mismatches, peeking policy {} mismatches", c[0].nodes, c[0].infosets, peek.mismatches);
}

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
    assert!(o.secs >= 60.0 && o.secs < 90.0, "the run took {:.1} s", o.secs);
    assert_eq!(o.skipped_steps, 0);
    let q = Net::load_for(&c.q_final(), &ru).unwrap();
    let pi = Net::load_for(&c.pi_final(), &ru).unwrap();
    for (net, purify, name) in [(&q, 0.0, "greedy Q"), (&pi, 0.0, "PI raw"), (&pi, 0.1, "PI purify 0.1")] {
        let (plies, draws) = plays_legal_games(&ru, net, purify, 20_000, 5);
        println!("{}: 20,000 legal games, {:.1} actions per game, {:.1}% drawn", name, plies, 100.0 * draws);
    }
    let r = tiny_exploitability(&q, &pi);
    println!("exact exploitability after 60 s (half-precision files): PI purify 0.1 {:.4}, PI raw {:.4}, greedy Q {:.4}", r[0].0, r[1].0, r[2].0);
    assert!(r[0].0 < 0.25, "PI exploitability {:.4}", r[0].0);
    std::fs::remove_dir_all(&dir).ok();
}
