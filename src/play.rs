//! Practice mode: play against the solver in the terminal and get every decision graded.
use crate::engine::*;
use crate::policy::Policy;
use crate::search::*;
use std::io::{BufRead, Write};

fn requirement(ru: &Rules, s: &State) -> String {
    if s.pile_n == 0 {
        return "empty - anything can be played".into();
    }
    let mut specials = Vec::new();
    for r in [R2, R3, R10] {
        if ru.is_special(r) {
            specials.push(rank_name(r));
        }
    }
    let sp = specials.join("/");
    let top = rank_name(s.top as usize);
    let under = if s.top as usize == R3 && ru.invis3 {
        if s.eff < 0 { " (nothing under it)".to_string() } else { format!(" (invisible, on a {})", rank_name(s.eff as usize)) }
    } else {
        String::new()
    };
    let need = if s.eff < 0 || (ru.reset2 && s.eff as usize == R2) {
        "anything can be played".to_string()
    } else if ru.seven_low && s.eff as usize == R7 {
        format!("play 7 or LOWER, or {}", sp)
    } else {
        format!("play {} or higher, or {}", rank_name(s.eff as usize), sp)
    };
    format!("{} cards, top {}{}{} -> {}", s.pile_n, top, if s.run > 1 { format!(" x{}", s.run) } else { String::new() }, under, need)
}

fn show(ru: &Rules, s: &State, me: usize) {
    println!();
    println!("------------------------------------------------------------");
    for q in 0..ru.n_players {
        if q == me {
            continue;
        }
        let known = if s.known[q].iter().any(|&c| c > 0) { format!(" (you have seen: {})", cards_str(&s.known[q])) } else { String::new() };
        println!("  Player {}: {} in hand{} | face-up: {} | face-down: {}", q + 1, s.hand_n[q], known, cards_str(&s.up[q]), s.down_n[q]);
    }
    println!("  Deck: {} cards   Burned: {}", s.deck_n, s.burned.iter().map(|&c| c as u32).sum::<u32>());
    println!("  Pile: {}", requirement(ru, s));
    if s.pile_n > 0 {
        println!("        (pile contains: {})", cards_str(&s.pile));
    }
    println!("  YOU:  hand: {} | face-up: {} | face-down: {}", cards_str(&s.hand[me]), cards_str(&s.up[me]), s.down_n[me]);
}

fn unseen(ru: &Rules, s: &State, me: usize) -> [u8; NR] {
    let mut u = s.pool;
    for q in 0..ru.n_players {
        if q != me {
            for r in 0..NR {
                u[r] += s.hand[q][r] - s.known[q][r];
            }
        }
    }
    u
}

fn narrate(ru: &Rules, who: &str, before: &State, after: &State, a: Action) {
    match a {
        Action::Flip => {
            let r = (0..NR).find(|&r| before.pool[r] > after.pool[r]).unwrap();
            if before.can_play(ru, r) {
                println!("  {} flipped a face-down card: {} - it plays.", who, rank_name(r));
            } else {
                println!("  {} flipped a face-down card: {} - no good, takes it and the pile ({} cards).", who, rank_name(r), before.pile_n + 1);
            }
        }
        Action::SetUp(_) => println!("  {} chose face-up cards.", who),
        _ => println!("  {} -> {}.", who, a.describe()),
    }
    if matches!(a, Action::Play { .. } | Action::Flip) && after.pile_n == 0 && after.burned != before.burned {
        println!("  The pile burns! {} goes again.", who);
    }
}

pub struct Session {
    pub decisions: u32,
    pub lost: f32,
    pub counts: [u32; 5],
}

const GRADES: [&str; 5] = ["Best", "Good (tiny inaccuracy)", "Inaccuracy", "Mistake", "Blunder"];

fn grade(loss_pp: f32, significant: bool) -> usize {
    if loss_pp <= 0.5 || !significant {
        0
    } else if loss_pp < 2.0 {
        1
    } else if loss_pp < 5.0 {
        2
    } else if loss_pp < 10.0 {
        3
    } else {
        4
    }
}

fn print_eval(ru: &Rules, m: &Moves, e: &Eval, chosen: Option<usize>) -> (f32, usize) {
    let best = e.best();
    let mut order: Vec<usize> = (0..m.n).collect();
    order.sort_by(|&a, &b| e.mean(b).partial_cmp(&e.mean(a)).unwrap());
    println!("     win chance by move (solver's estimate):");
    for &i in order.iter().take(8) {
        let mark = if Some(i) == chosen { "  <- you" } else { "" };
        println!("       {:5.1}%  {}{}", 100.0 * win_prob(ru, e.mean(i)), m.a[i].describe(), mark);
    }
    if order.len() > 8 {
        if let Some(c) = chosen {
            if !order[..8].contains(&c) {
                println!("       {:5.1}%  {}  <- you", 100.0 * win_prob(ru, e.mean(c)), m.a[c].describe());
            }
        }
        println!("       ... {} more options not shown", order.len() - 8);
    }
    match chosen {
        Some(c) => {
            let (d, se) = e.diff(best, c);
            let scale = 100.0 * (win_prob(ru, 1.0) - win_prob(ru, 0.0));
            let loss = d * scale;
            let g = grade(loss, d > 2.0 * se);
            (if g == 0 { 0.0 } else { loss }, g)
        }
        None => (0.0, 0),
    }
}

/// Interactive game. `base` is the solver's strategy (used for the opponents and for
/// grading); `opp` is the policy the opponents actually play.
pub fn play(ru: &Rules, base: &dyn Policy, opp: &dyn Policy, samples: usize, seed: u64) {
    let stdin = std::io::stdin();
    let mut rng = Rng::new(seed);
    let mut sess = Session { decisions: 0, lost: 0.0, counts: [0; 5] };
    println!("Palace practice. You are YOU; opponents are the solver. At each of your turns type the");
    println!("number of a move. Other commands: h = hint (show the solver's numbers first),");
    println!("c = card count (cards you have not seen yet), q = quit.");
    let mut game_no = 0;
    'games: loop {
        game_no += 1;
        let me = rng.below(ru.n_players as u32) as usize;
        let mut s = State::new(ru, &mut rng);
        println!("\n==================== Game {} ====================", game_no);
        println!("You are seat {} of {}.", me + 1, ru.n_players);
        let mut m = Moves::new();
        while !s.is_over() {
            let p = s.turn as usize;
            let before = s.clone();
            if p != me {
                let a = opp.choose(ru, &s, &mut rng);
                s.apply(ru, a, &mut rng);
                narrate(ru, &format!("Player {}", p + 1), &before, &s, a);
                continue;
            }
            s.legal(ru, &mut m);
            if m.n == 1 {
                let a = m.a[0];
                if s.stage == PLAY {
                    show(ru, &s, me);
                }
                println!("  (only one option)");
                s.apply(ru, a, &mut rng);
                narrate(ru, "You", &before, &s, a);
                continue;
            }
            if s.stage == SETUP {
                println!("\nYour six cards: {}", cards_str(&s.hand[me]));
                println!("Choose three to put face-up (the other three are your hand):");
            } else {
                show(ru, &s, me);
                println!("Your move:");
            }
            for i in 0..m.n {
                println!("   {:2}) {}", i + 1, m.a[i].describe());
            }
            let mut eval: Option<Eval> = None;
            let choice = loop {
                print!("> ");
                std::io::stdout().flush().ok();
                let mut line = String::new();
                if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
                    break 'games;
                }
                let t = line.trim();
                match t {
                    "q" => break 'games,
                    "h" => {
                        if eval.is_none() {
                            eval = Some(evaluate_actions(ru, &s, base, m.as_slice(), samples, &mut rng));
                        }
                        print_eval(ru, &m, eval.as_ref().unwrap(), None);
                    }
                    "c" => println!("     not yet seen by you (deck, face-down cards, hidden hand cards): {}", cards_str(&unseen(ru, &s, me))),
                    _ => match t.parse::<usize>() {
                        Ok(k) if k >= 1 && k <= m.n => break k - 1,
                        _ => println!("     type a number 1-{}, or h / c / q", m.n),
                    },
                }
            };
            let used_hint = eval.is_some();
            let e = eval.unwrap_or_else(|| evaluate_actions(ru, &s, base, m.as_slice(), samples, &mut rng));
            let (loss, g) = print_eval(ru, &m, &e, Some(choice));
            if g == 0 {
                println!("     => {}", GRADES[g]);
            } else {
                println!("     => {}: costs about {:.1} points of win chance. Better: {}", GRADES[g], loss, m.a[e.best()].describe());
            }
            if !used_hint {
                sess.decisions += 1;
                sess.lost += loss;
                sess.counts[g] += 1;
            }
            let a = m.a[choice];
            s.apply(ru, a, &mut rng);
            narrate(ru, "You", &before, &s, a);
        }
        if s.winner < 0 {
            println!("\nGame abandoned as a draw (too long).");
        } else if s.winner as usize == me {
            println!("\n*** You win! ***");
        } else {
            println!("\n*** Player {} wins. ***", s.winner + 1);
        }
        summary(&sess);
        print!("Another game? (Enter = yes, q = quit) ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 || line.trim() == "q" {
            break;
        }
    }
    println!();
    summary(&sess);
}

fn summary(sess: &Session) {
    if sess.decisions == 0 {
        return;
    }
    println!(
        "Your graded decisions so far: {}  |  best {}  good {}  inaccuracies {}  mistakes {}  blunders {}  |  average cost {:.2} win-chance points per decision",
        sess.decisions, sess.counts[0], sess.counts[1], sess.counts[2], sess.counts[3], sess.counts[4], sess.lost / sess.decisions as f32
    );
}
