//! How does a player behave? Plays 3,000 two-player games against the casual heuristic
//! (deals fixed by a seed, the same for every player) and counts, at the decisions
//! where a card could be played: how often the player picks the pile up anyway, plays
//! a 2, 3 or 10 though an ordinary card was playable, or plays an ordinary card that is
//! not its lowest; and how many of the 10s it was dealt it puts face-up.
//!
//!   cargo run --release --example nndiag -- strategy/nn/2p-q.pnn strategy/nn/2p-pi.pnn
//!
//! Prints the casual heuristic and the strategy table first, for comparison. A PI
//! network is played with purify 0.1, a Q network plays its best-scoring move.
use palace::abs::*;
use palace::engine::*;
use palace::nn::*;
use palace::policy::*;
use palace::table::*;

fn stats(ru: &Rules, name: &str, hero: &dyn Policy, games: u64) {
    let mut rng = Rng::new(4242);
    let (mut dec, mut volpick, mut volpick_empty, mut dec_empty, mut special_waste, mut notlowest, mut playdec) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut wins, mut plies) = (0u64, 0u64);
    let (mut tens_have, mut tens_up) = (0u64, 0u64);
    let mut m = Moves::new();
    for g in 0..games {
        let seat = (g % 2) as usize;
        let mut s = State::new(ru, &mut rng);
        while !s.is_over() {
            let me = s.turn as usize;
            let a = if me == seat { hero.choose(ru, &s, &mut rng) } else { heuristic_action(ru, &s) };
            if me == seat {
                s.legal(ru, &mut m);
                if s.stage == SETUP {
                    if let Action::SetUp(x) = a {
                        tens_have += s.hand[me][R10] as u64;
                        tens_up += unpack(x)[R10] as u64;
                    }
                } else if m.n > 1 {
                    dec += 1;
                    let can_play = m.as_slice().iter().any(|x| matches!(x, Action::Play { .. }));
                    let empty = s.deck_n == 0;
                    if can_play {
                        playdec += 1;
                        if empty { dec_empty += 1; }
                        if matches!(a, Action::Pickup | Action::PickupTake(_)) {
                            volpick += 1;
                            if empty { volpick_empty += 1; }
                        }
                        let low_ord = m.as_slice().iter().filter_map(|x| if let Action::Play { rank, .. } = x { if !ru.is_special(*rank as usize) { Some(*rank) } else { None } } else { None }).min();
                        if let (Some(lo), Action::Play { rank, .. }) = (low_ord, a) {
                            if ru.is_special(rank as usize) { special_waste += 1; } else if rank != lo { notlowest += 1; }
                        }
                    }
                }
            }
            s.apply(ru, a, &mut rng);
        }
        plies += s.ply as u64;
        if s.winner == seat as i8 { wins += 1; }
    }
    println!("{:<22} win {:.1}%  {:.0} actions/game  {:.1} choices/game | of choices with a legal play: pick-up {:.1}% (deck empty: {:.1}%), special played though an ordinary card was playable {:.1}%, ordinary but not the lowest {:.1}% | 10s put face-up {:.0}% of those dealt",
        name, 100.0 * wins as f64 / games as f64, plies as f64 / games as f64, dec as f64 / games as f64,
        100.0 * volpick as f64 / playdec as f64, 100.0 * volpick_empty as f64 / dec_empty.max(1) as f64,
        100.0 * special_waste as f64 / playdec as f64, 100.0 * notlowest as f64 / playdec as f64, 100.0 * tens_up as f64 / tens_have.max(1) as f64);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ru = Rules::house(2);
    let games = 3000;
    let table = Table::load("strategy/blueprint-2p.bin").unwrap();
    let bp = TablePolicy { table: &table, abs: CoarseAbs, purify: 0.1, label: "table".into() };
    stats(&ru, "casual heuristic", &HeuristicP, games);
    stats(&ru, "table", &bp, games);
    for p in &args[1..] {
        let net = Net::load_for(p, &ru).unwrap();
        let nn = NnPolicy { net: &net, purify: 0.1, label: "nn".into() };
        stats(&ru, p.rsplit('/').next().unwrap(), &nn, games);
    }
}
