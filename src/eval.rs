//! Matches between players with confidence intervals.
use crate::engine::*;
use crate::policy::{play_game, Policy};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug)]
pub struct MatchResult {
    pub games: u64,
    pub wins: u64,
    pub draws: u64,
    pub plies: u64,
}
impl MatchResult {
    pub fn rate(&self) -> f64 {
        self.wins as f64 / self.games as f64
    }
    /// 95% Wilson interval for the hero's win rate
    pub fn ci(&self) -> (f64, f64) {
        wilson(self.wins, self.games)
    }
    pub fn line(&self) -> String {
        let (lo, hi) = self.ci();
        format!("{:5.1}%  (95% CI {:.1}-{:.1}%, {} games, {:.1}% unfinished, avg {:.0} turns)", 100.0 * self.rate(), 100.0 * lo, 100.0 * hi, self.games, 100.0 * self.draws as f64 / self.games as f64, self.plies as f64 / self.games as f64)
    }
}

pub fn wilson(k: u64, n: u64) -> (f64, f64) {
    let z = 1.96f64;
    let n = n as f64;
    let p = k as f64 / n;
    let d = 1.0 + z * z / n;
    let c = p + z * z / (2.0 * n);
    let h = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt();
    ((c - h) / d, (c + h) / d)
}

/// The hero takes each seat in turn; every other seat is played by `opp`.
pub fn play_match(ru: &Rules, hero: &dyn Policy, opp: &dyn Policy, games: u64, threads: usize, seed: u64) -> MatchResult {
    let next = AtomicU64::new(0);
    let (wins, draws, plies) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    std::thread::scope(|sc| {
        for th in 0..threads {
            let (next, wins, draws, plies) = (&next, &wins, &draws, &plies);
            sc.spawn(move || {
                let mut rng = Rng::new(seed.wrapping_mul(7919).wrapping_add(th as u64));
                loop {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    if g >= games {
                        break;
                    }
                    let seat = (g % ru.n_players as u64) as usize;
                    let mut players: Vec<&dyn Policy> = vec![opp; ru.n_players];
                    players[seat] = hero;
                    let (w, pl) = play_game(ru, &players, &mut rng);
                    plies.fetch_add(pl as u64, Ordering::Relaxed);
                    if w < 0 {
                        draws.fetch_add(1, Ordering::Relaxed);
                    } else if w as usize == seat {
                        wins.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    MatchResult { games, wins: wins.into_inner(), draws: draws.into_inner(), plies: plies.into_inner() }
}
