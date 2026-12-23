//! Decision-time evaluation: value every candidate move by sampling the hidden cards
//! consistently with what the player has seen and rolling the game out with a base policy.
use crate::abs::{Abstraction, CoarseAbs};
use crate::engine::*;
use crate::policy::Policy;

pub struct Eval {
    /// per action: utility of each sample (same hidden-card sample and random seed across actions)
    pub samples: Vec<Vec<f32>>,
}
impl Eval {
    pub fn mean(&self, i: usize) -> f32 {
        self.samples[i].iter().sum::<f32>() / self.samples[i].len() as f32
    }
    pub fn best(&self) -> usize {
        (0..self.samples.len()).max_by(|&a, &b| self.mean(a).partial_cmp(&self.mean(b)).unwrap()).unwrap()
    }
    /// mean and standard error of (action i - action j), paired by sample
    pub fn diff(&self, i: usize, j: usize) -> (f32, f32) {
        let n = self.samples[i].len() as f32;
        let d: Vec<f32> = self.samples[i].iter().zip(&self.samples[j]).map(|(a, b)| a - b).collect();
        let m = d.iter().sum::<f32>() / n;
        let var = d.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / (n - 1.0).max(1.0);
        (m, (var / n).sqrt())
    }
}

/// Convert mean utility to the chance of winning (ignoring draws) for display.
pub fn win_prob(ru: &Rules, u: f32) -> f32 {
    let lo = -1.0 / (ru.n_players as f32 - 1.0);
    (u - lo) / (1.0 - lo)
}

pub fn rollout(ru: &Rules, s: &mut State, base: &dyn Policy, rng: &mut Rng, who: usize) -> f32 {
    while !s.is_over() {
        let a = base.choose(ru, s, rng);
        s.apply(ru, a, rng);
    }
    s.utility(ru, who)
}

pub fn evaluate_actions(ru: &Rules, s: &State, base: &dyn Policy, actions: &[Action], n: usize, rng: &mut Rng) -> Eval {
    evaluate_actions_with(ru, s, base, actions, n, rng, true)
}

/// `counting = false` evaluates as a player who does not track played or picked-up cards.
pub fn evaluate_actions_with(ru: &Rules, s: &State, base: &dyn Policy, actions: &[Action], n: usize, rng: &mut Rng, counting: bool) -> Eval {
    let p = s.turn as usize;
    let mut samples = vec![Vec::with_capacity(n); actions.len()];
    for _ in 0..n {
        let mut d = if counting || s.stage == SETUP { s.determinize(ru, p, rng) } else { s.determinize_forgetful(ru, p, rng) };
        if s.stage == SETUP {
            // earlier seats have already chosen, but that choice is not visible yet:
            // give them fresh cards and let the base policy choose for them
            for q in 0..p {
                let mut unseen = d.pool;
                for r in 0..NR {
                    unseen[r] += d.hand[q][r] + d.up[q][r];
                }
                d.hand[q] = [0; NR];
                d.up[q] = [0; NR];
                d.up_n[q] = 0;
                d.hand_n[q] = ru.hand_size + ru.n_up;
                for _ in 0..d.hand_n[q] {
                    let r = rng.pick(&unseen);
                    unseen[r] -= 1;
                    d.hand[q][r] += 1;
                }
                d.pool = unseen;
            }
            for q in 0..p {
                d.turn = q as u8;
                let a = base.choose(ru, &d, rng);
                d.apply(ru, a, rng);
            }
            debug_assert_eq!(d.turn as usize, p);
        }
        let seed = rng.next_u64();
        for (i, &a) in actions.iter().enumerate() {
            let mut t = d.clone();
            let mut r2 = Rng::new(seed);
            t.apply(ru, a, &mut r2);
            samples[i].push(rollout(ru, &mut t, base, &mut r2, p));
        }
    }
    Eval { samples }
}

/// Candidate moves worth evaluating: every legal move when there are few, otherwise the
/// abstraction's candidates.
pub fn candidates(ru: &Rules, s: &State, out: &mut Moves) {
    s.legal(ru, out);
    if s.stage == SETUP || out.n > 12 {
        CoarseAbs.key_actions(ru, s, out);
    }
}

/// Base policy improved by one step of rollout search at every decision.
pub struct SearchPolicy<'a> {
    pub base: &'a dyn Policy,
    pub samples: usize,
}
impl<'a> Policy for SearchPolicy<'a> {
    fn choose(&self, ru: &Rules, s: &State, rng: &mut Rng) -> Action {
        let mut m = Moves::new();
        candidates(ru, s, &mut m);
        if m.n == 1 {
            return m.a[0];
        }
        let e = evaluate_actions(ru, s, self.base, m.as_slice(), self.samples, rng);
        m.a[e.best()]
    }
    fn name(&self) -> String {
        format!("{} + {}-rollout search", self.base.name(), self.samples)
    }
}

/// The same one-step rollout search, but without card counting (see
/// `State::determinize_forgetful`). Used to measure what counting is worth.
pub struct ForgetfulSearch<'a> {
    pub base: &'a dyn Policy,
    pub samples: usize,
}
impl<'a> Policy for ForgetfulSearch<'a> {
    fn choose(&self, ru: &Rules, s: &State, rng: &mut Rng) -> Action {
        let mut m = Moves::new();
        candidates(ru, s, &mut m);
        if m.n == 1 {
            return m.a[0];
        }
        let e = evaluate_actions_with(ru, s, self.base, m.as_slice(), self.samples, rng, false);
        m.a[e.best()]
    }
    fn name(&self) -> String {
        format!("{} + {}-rollout search, no card counting", self.base.name(), self.samples)
    }
}
