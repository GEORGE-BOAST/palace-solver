//! Where does the value network play differently from the strategy table, and which of
//! the two is right? Games are played network against table. At every decision both are
//! asked for their move in the same position. A sample of the disagreements is judged by
//! rollouts, once with the network playing the rest of the game and once with the table.
use crate::abs::CoarseAbs;
use crate::engine::*;
use crate::nn::NnPolicy;
use crate::policy::Policy;
use crate::search::{evaluate_actions, win_prob};
use crate::table::TablePolicy;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Two paired judgements of "network's move minus table's move", in utility.
#[derive(Default, Clone)]
struct Judged {
    n: f64,
    by_net: f64,
    by_net_sq: f64,
    by_table: f64,
    by_table_sq: f64,
}
impl Judged {
    fn add(&mut self, a: f64, b: f64) {
        self.n += 1.0;
        self.by_net += a;
        self.by_net_sq += a * a;
        self.by_table += b;
        self.by_table_sq += b * b;
    }
    fn merge(&mut self, o: &Judged) {
        self.n += o.n;
        self.by_net += o.by_net;
        self.by_net_sq += o.by_net_sq;
        self.by_table += o.by_table;
        self.by_table_sq += o.by_table_sq;
    }
    fn se(&self, sum: f64, sq: f64) -> f64 {
        if self.n < 2.0 {
            return f64::NAN;
        }
        let m = sum / self.n;
        ((sq / self.n - m * m).max(0.0) / (self.n - 1.0)).sqrt()
    }
}

#[derive(Default)]
struct Tally {
    /// situation -> [decisions, agreements]
    agree: BTreeMap<String, [u64; 2]>,
    /// (deck bucket, move kind) -> [network, table]
    mix: BTreeMap<(&'static str, &'static str), [u64; 2]>,
    /// deck bucket -> hand decisions with a choice
    mix_n: BTreeMap<&'static str, u64>,
    /// pick-up situation -> [decisions, network picks up, table picks up]
    pickup: BTreeMap<String, [u64; 3]>,
    /// rank -> [deals holding it, network puts it face-up, table puts it face-up]
    setup: [[u64; 3]; NR],
    /// disagreement -> how often it happens
    dis_n: BTreeMap<String, u64>,
    /// disagreement -> rollout judgement of the sampled ones
    dis: BTreeMap<String, Judged>,
    hand_decisions: u64,
    games: u64,
    net_wins: u64,
}
impl Tally {
    fn merge(&mut self, o: Tally) {
        for (k, v) in o.agree {
            let e = self.agree.entry(k).or_default();
            e[0] += v[0];
            e[1] += v[1];
        }
        for (k, v) in o.mix {
            let e = self.mix.entry(k).or_default();
            e[0] += v[0];
            e[1] += v[1];
        }
        for (k, v) in o.mix_n {
            *self.mix_n.entry(k).or_default() += v;
        }
        for (k, v) in o.pickup {
            let e = self.pickup.entry(k).or_default();
            for i in 0..3 {
                e[i] += v[i];
            }
        }
        for r in 0..NR {
            for i in 0..3 {
                self.setup[r][i] += o.setup[r][i];
            }
        }
        for (k, v) in o.dis_n {
            *self.dis_n.entry(k).or_default() += v;
        }
        for (k, v) in o.dis {
            self.dis.entry(k).or_default().merge(&v);
        }
        self.hand_decisions += o.hand_decisions;
        self.games += o.games;
        self.net_wins += o.net_wins;
    }
}

fn deck_bucket(n: u8) -> &'static str {
    match n {
        0 => "deck empty",
        1..=12 => "deck 1-12",
        _ => "deck 13+",
    }
}
fn pile_bucket(n: u8) -> &'static str {
    match n {
        1..=3 => "pile 1-3",
        4..=8 => "pile 4-8",
        _ => "pile 9+",
    }
}

/// Lowest ordinary rank in hand that may be played now.
fn lowest_ordinary(ru: &Rules, s: &State) -> Option<usize> {
    let h = &s.hand[s.turn as usize];
    (0..NR).find(|&r| h[r] > 0 && !ru.is_special(r) && s.can_play(ru, r))
}

/// Plain-words name of a move made from the hand.
fn kind(ru: &Rules, s: &State, a: Action) -> &'static str {
    let h = &s.hand[s.turn as usize];
    match a {
        Action::Pickup => "pick up the pile",
        Action::Play { rank, n, .. } => {
            let r = rank as usize;
            if ru.reset2 && r == R2 {
                "a 2"
            } else if ru.invis3 && r == R3 {
                "a 3"
            } else if ru.burn10 && r == R10 {
                "a 10"
            } else if lowest_ordinary(ru, s) == Some(r) {
                if n >= h[r] {
                    "lowest card, all copies"
                } else {
                    "lowest card, keeping a copy back"
                }
            } else if r == RA {
                "an ace, not the lowest card"
            } else {
                "a higher card than the lowest"
            }
        }
        _ => "other",
    }
}

fn pp(ru: &Rules, du: f64) -> f64 {
    100.0 * du * (win_prob(ru, 1.0) - win_prob(ru, 0.0)) as f64
}

pub struct StudyCfg {
    pub games: usize,
    pub rate: f32,
    pub samples: usize,
    pub secs: u64,
    pub threads: usize,
    pub seed: u64,
}

pub fn study(ru: &Rules, net: &NnPolicy, table: &TablePolicy<CoarseAbs>, cfg: &StudyCfg) {
    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let total: Mutex<Tally> = Mutex::new(Tally::default());
    std::thread::scope(|sc| {
        for th in 0..cfg.threads {
            let (next, total) = (&next, &total);
            sc.spawn(move || {
                let mut rng = Rng::new(cfg.seed.wrapping_mul(1000) + th as u64);
                let mut t = Tally::default();
                let (mut mn, mut mt) = (Moves::new(), Moves::new());
                let (mut pn, mut pt) = ([0f32; 72], [0f32; 72]);
                loop {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    if g >= cfg.games || t0.elapsed().as_secs() >= cfg.secs {
                        break;
                    }
                    let net_seat = g % 2;
                    let mut s = State::new(ru, &mut rng);
                    while !s.is_over() {
                        let p = s.turn as usize;
                        net.strategy(ru, &s, &mut mn, &mut pn);
                        if mn.n >= 2 {
                            let a_net = mn.a[(0..mn.n).max_by(|&i, &j| pn[i].partial_cmp(&pn[j]).unwrap()).unwrap()];
                            table.strategy(ru, &s, &mut mt, &mut pt);
                            // the table's most likely move (first one on a tie)
                            let mut bi = 0;
                            for i in 1..mt.n {
                                if pt[i] > pt[bi] {
                                    bi = i;
                                }
                            }
                            let a_tab = mt.a[bi];
                            let same = a_net == a_tab;
                            let hand = s.stage == PLAY && s.zone(p) == Zone::Hand;
                            let deck = deck_bucket(s.deck_n);
                            let sit = if s.stage == SETUP {
                                "choosing face-up cards".to_string()
                            } else if hand {
                                format!("playing from hand, {}", deck)
                            } else {
                                "playing the face-up row".to_string()
                            };
                            let e = t.agree.entry(sit.clone()).or_default();
                            e[0] += 1;
                            e[1] += same as u64;
                            let mut key = sit;
                            if s.stage == SETUP {
                                let (un, ut) = match (a_net, a_tab) {
                                    (Action::SetUp(x), Action::SetUp(y)) => (unpack(x), unpack(y)),
                                    _ => ([0; NR], [0; NR]),
                                };
                                for r in 0..NR {
                                    if s.hand[p][r] > 0 {
                                        t.setup[r][0] += 1;
                                        t.setup[r][1] += (un[r] > 0) as u64;
                                        t.setup[r][2] += (ut[r] > 0) as u64;
                                    }
                                }
                            } else if hand {
                                t.hand_decisions += 1;
                                let (kn, kt) = (kind(ru, &s, a_net), kind(ru, &s, a_tab));
                                *t.mix_n.entry(deck).or_default() += 1;
                                t.mix.entry((deck, kn)).or_default()[0] += 1;
                                t.mix.entry((deck, kt)).or_default()[1] += 1;
                                if s.pile_n > 0 {
                                    let what = match lowest_ordinary(ru, &s) {
                                        Some(l) if l == RA => "lowest playable card is an ace",
                                        Some(l) if l >= 9 => "lowest playable card is J-K",
                                        Some(_) => "lowest playable card is 4-9",
                                        None => "only a 2, 3 or 10 is playable",
                                    };
                                    let specials = s.pile[R2] + s.pile[R3] + s.pile[R10];
                                    for k in [
                                        format!("{} | {} | {}", what, pile_bucket(s.pile_n), deck),
                                        format!("{} | overall", what),
                                        format!("pile holds {} | {}", if specials > 0 { "a 2, 3 or 10" } else { "no 2, 3 or 10" }, deck),
                                    ] {
                                        let e = t.pickup.entry(k).or_default();
                                        e[0] += 1;
                                        e[1] += (a_net == Action::Pickup) as u64;
                                        e[2] += (a_tab == Action::Pickup) as u64;
                                    }
                                }
                                key = format!("{} | table: {} -> network: {}", deck, kt, kn);
                            }
                            if !same {
                                *t.dis_n.entry(key.clone()).or_default() += 1;
                                if rng.f32() < cfg.rate {
                                    let acts = [a_net, a_tab];
                                    let en = evaluate_actions(ru, &s, net, &acts, cfg.samples, &mut rng);
                                    let et = evaluate_actions(ru, &s, table, &acts, cfg.samples, &mut rng);
                                    let (dn, dt) = ((en.mean(0) - en.mean(1)) as f64, (et.mean(0) - et.mean(1)) as f64);
                                    t.dis.entry(key).or_default().add(dn, dt);
                                    t.dis.entry("all disagreements".into()).or_default().add(dn, dt);
                                }
                            }
                        }
                        let a = if p == net_seat { net.choose(ru, &s, &mut rng) } else { table.choose(ru, &s, &mut rng) };
                        s.apply(ru, a, &mut rng);
                    }
                    t.games += 1;
                    t.net_wins += (s.winner >= 0 && s.winner as usize == net_seat) as u64;
                }
                total.lock().unwrap().merge(t);
            });
        }
    });
    let t = total.into_inner().unwrap();
    let pct = |a: u64, b: u64| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };

    println!("== Network against table, {} players: {} games in {:.0?}; the network won {:.1}% ==", ru.n_players, t.games, t0.elapsed(), pct(t.net_wins, t.games));
    println!("Every decision with a choice, from both seats, was put to both players. \"Table\" means the table's most likely move.");

    println!("\n-- How often they choose the same move --");
    for (k, v) in &t.agree {
        println!("  {:<34} {:>9} decisions  same move {:5.1}%", k, v[0], pct(v[1], v[0]));
    }

    println!("\n-- Face-up cards: of deals holding the rank, how often at least one copy goes face-up --");
    println!("  {:<5} {:>8}  {:>8}  {:>8}", "rank", "deals", "network", "table");
    for r in 0..NR {
        let v = t.setup[r];
        println!("  {:<5} {:>8}  {:>7.1}%  {:>7.1}%", rank_name(r), v[0], pct(v[1], v[0]), pct(v[2], v[0]));
    }

    println!("\n-- Moves from the hand: share of decisions with a choice --");
    for (deck, n) in &t.mix_n {
        println!("  {} ({} decisions)        network    table", deck, n);
        for ((d, k), v) in &t.mix {
            if d == deck {
                println!("    {:<34} {:>6.1}%  {:>6.1}%", k, pct(v[0], *n), pct(v[1], *n));
            }
        }
    }

    println!("\n-- Picking up the pile by choice: how often each does it --");
    println!("  {:<64} {:>9}  {:>8}  {:>8}", "situation", "decisions", "network", "table");
    for (k, v) in &t.pickup {
        if v[0] >= 200 {
            println!("  {:<64} {:>9}  {:>7.1}%  {:>7.1}%", k, v[0], pct(v[1], v[0]), pct(v[2], v[0]));
        }
    }

    println!("\n-- Disagreements, judged by {} rollouts per move with each player finishing the game --", cfg.samples);
    println!("Gain = the network's move minus the table's move, in points of win chance (+- standard error). Positive = the network's move is better.");
    let all_dis: u64 = t.dis_n.values().sum();
    let decisions: u64 = t.agree.values().map(|v| v[0]).sum();
    println!("They disagree at {:.1}% of decisions, {:.1} times per game.", pct(all_dis, decisions), all_dis as f64 / t.games.max(1) as f64);
    println!("  {:<92} {:>7} {:>7}  {:>15}  {:>15}", "disagreement", "share", "judged", "network judges", "table judges");
    let mut rows: Vec<(&String, &Judged)> = t.dis.iter().filter(|(_, v)| v.n >= 30.0).collect();
    rows.sort_by(|a, b| {
        let f = |k: &String| if k == "all disagreements" { u64::MAX } else { t.dis_n.get(k).copied().unwrap_or(0) };
        f(b.0).cmp(&f(a.0))
    });
    for (k, v) in rows {
        let share = if k == "all disagreements" { 100.0 } else { pct(t.dis_n.get(k).copied().unwrap_or(0), all_dis) };
        println!(
            "  {:<92} {:>6.1}% {:>7}  {:>+6.2} +- {:<5.2}  {:>+6.2} +- {:<5.2}",
            k,
            share,
            v.n,
            pp(ru, v.by_net / v.n),
            pp(ru, v.se(v.by_net, v.by_net_sq)),
            pp(ru, v.by_table / v.n),
            pp(ru, v.se(v.by_table, v.by_table_sq))
        );
    }
}

fn rank_group(r: usize) -> &'static str {
    match r {
        0..=4 => "4-6",
        5 => "7",
        6..=7 => "8-9",
        9..=10 => "J-Q",
        11 => "K",
        _ => "A",
    }
}

/// What the position looks like right after `a`, using the true hidden cards.
fn aftermath(ru: &Rules, s: &State, a: Action, rng: &mut Rng) -> &'static str {
    let me = s.turn as usize;
    let mut d = s.clone();
    d.apply(ru, a, rng);
    if d.is_over() {
        return "wins at once";
    }
    if d.turn as usize == me {
        return "burns the pile and plays again";
    }
    let mut m = Moves::new();
    d.legal(ru, &mut m);
    let opp = d.turn as usize;
    if d.zone(opp) == Zone::Down {
        return "opponent flips a face-down card";
    }
    let mut ordinary = false;
    let mut special = false;
    for &x in m.as_slice() {
        if let Action::Play { rank, .. } = x {
            if ru.is_special(rank as usize) {
                special = true;
            } else {
                ordinary = true;
            }
        }
    }
    if ordinary {
        "opponent can answer with an ordinary card"
    } else if special {
        "opponent can answer only with a 2, 3 or 10"
    } else {
        "opponent must pick up"
    }
}

/// Endgame close-up: deck empty, playing from the hand, and a choice between the lowest
/// playable ordinary card and a higher ordinary one. Counts how often the network goes
/// higher, and judges every case where the table plays its lowest card (all copies)
/// and the network a higher ordinary card.
pub fn endgame(ru: &Rules, net: &NnPolicy, table: &TablePolicy<CoarseAbs>, cfg: &StudyCfg) {
    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    // feature line -> [opportunities, network plays higher]
    type Opp = BTreeMap<String, [u64; 2]>;
    let total: Mutex<(Opp, BTreeMap<String, Judged>, u64)> = Mutex::new((BTreeMap::new(), BTreeMap::new(), 0));
    std::thread::scope(|sc| {
        for th in 0..cfg.threads {
            let (next, total) = (&next, &total);
            sc.spawn(move || {
                let mut rng = Rng::new(cfg.seed.wrapping_mul(1000) + 500 + th as u64);
                let mut opps: Opp = BTreeMap::new();
                let mut jud: BTreeMap<String, Judged> = BTreeMap::new();
                let mut games = 0u64;
                let (mut mn, mut mt) = (Moves::new(), Moves::new());
                let (mut pn, mut pt) = ([0f32; 72], [0f32; 72]);
                loop {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    if g >= cfg.games || t0.elapsed().as_secs() >= cfg.secs {
                        break;
                    }
                    let net_seat = g % 2;
                    let mut s = State::new(ru, &mut rng);
                    while !s.is_over() {
                        let p = s.turn as usize;
                        let low = if s.stage == PLAY && s.deck_n == 0 && s.zone(p) == Zone::Hand { lowest_ordinary(ru, &s) } else { None };
                        let h = s.hand[p];
                        let has_higher = low.map_or(false, |l| ((l + 1)..NR).any(|r| h[r] > 0 && !ru.is_special(r) && s.can_play(ru, r)));
                        if let (Some(l), true) = (low, has_higher) {
                            net.strategy(ru, &s, &mut mn, &mut pn);
                            let a_net = mn.a[(0..mn.n).max_by(|&i, &j| pn[i].partial_cmp(&pn[j]).unwrap()).unwrap()];
                            table.strategy(ru, &s, &mut mt, &mut pt);
                            let mut bi = 0;
                            for i in 1..mt.n {
                                if pt[i] > pt[bi] {
                                    bi = i;
                                }
                            }
                            let a_tab = mt.a[bi];
                            let net_rank = match a_net {
                                Action::Play { rank, .. } if !ru.is_special(rank as usize) && rank as usize > l => Some(rank as usize),
                                _ => None,
                            };
                            let o = 1 - p;
                            let opp_state = match s.zone(o) {
                                Zone::Hand => match s.hand_n[o] {
                                    1..=2 => "opponent holds 1-2 cards",
                                    3..=5 => "opponent holds 3-5 cards",
                                    6..=9 => "opponent holds 6-9 cards",
                                    _ => "opponent holds 10+ cards",
                                },
                                Zone::Up => "opponent is on the face-up row",
                                _ => "opponent is on face-down cards",
                            };
                            let mine = match s.hand_n[p] {
                                0..=2 => "I hold 2 cards",
                                3..=4 => "I hold 3-4 cards",
                                5..=8 => "I hold 5-8 cards",
                                _ => "I hold 9+ cards",
                            };
                            let pile = if s.pile_n == 0 { "pile empty" } else { pile_bucket(s.pile_n) };
                            let known: u8 = s.known[o].iter().sum();
                            let knowledge = if s.zone(o) != Zone::Hand {
                                "opponent has no hand"
                            } else if known >= s.hand_n[o] {
                                "I know the opponent's whole hand"
                            } else if known > 0 {
                                "I know part of the opponent's hand"
                            } else {
                                "I know none of the opponent's hand"
                            };
                            let feats = [
                                "0 all".to_string(),
                                format!("1 my lowest playable card is {}", rank_group(l)),
                                format!("2 {}", opp_state),
                                format!("3 {}", mine),
                                format!("4 {}", pile),
                                format!("5 {}", knowledge),
                            ];
                            for f in &feats {
                                let e = opps.entry(f.clone()).or_default();
                                e[0] += 1;
                                e[1] += net_rank.is_some() as u64;
                            }
                            let tab_low_all = matches!(a_tab, Action::Play { rank, n, .. } if rank as usize == l && n >= h[l]);
                            if let (Some(r), true) = (net_rank, tab_low_all) {
                                if rng.f32() < cfg.rate {
                                    let n_played = match a_net {
                                        Action::Play { n, up, .. } => n + up,
                                        _ => 0,
                                    };
                                    let top_ord = (0..NR).rev().find(|&q| h[q] > 0 && !ru.is_special(q)).unwrap();
                                    let (an, at) = (aftermath(ru, &s, a_net, &mut rng), aftermath(ru, &s, a_tab, &mut rng));
                                    let acts = [a_net, a_tab];
                                    let en = evaluate_actions(ru, &s, net, &acts, cfg.samples, &mut rng);
                                    let et = evaluate_actions(ru, &s, table, &acts, cfg.samples, &mut rng);
                                    let (dn, dt) = ((en.mean(0) - en.mean(1)) as f64, (et.mean(0) - et.mean(1)) as f64);
                                    let mut keys: Vec<String> = feats.to_vec();
                                    keys.push(format!("6 network plays {}", rank_group(r)));
                                    keys.push(format!("7 network plays {} in place of {}", rank_group(r), rank_group(l)));
                                    keys.push(format!("8 network's card is {}", if r == top_ord { "my highest ordinary card" } else { "between my lowest and highest" }));
                                    keys.push(format!("9 network plays {} of its {} cop{} of that rank", n_played.min(h[r]), h[r], if h[r] == 1 { "y" } else { "ies" }));
                                    keys.push(format!("A after the network's move: {}", an));
                                    keys.push(format!("B after the table's move: {}", at));
                                    keys.push(format!("C table's move: {} | network's move: {}", at, an));
                                    for k in keys {
                                        jud.entry(k).or_default().add(dn, dt);
                                    }
                                }
                            }
                        }
                        let a = if p == net_seat { net.choose(ru, &s, &mut rng) } else { table.choose(ru, &s, &mut rng) };
                        s.apply(ru, a, &mut rng);
                    }
                    games += 1;
                }
                let mut t = total.lock().unwrap();
                for (k, v) in opps {
                    let e = t.0.entry(k).or_default();
                    e[0] += v[0];
                    e[1] += v[1];
                }
                for (k, v) in jud {
                    t.1.entry(k).or_default().merge(&v);
                }
                t.2 += games;
            });
        }
    });
    let (opps, jud, games) = total.into_inner().unwrap();
    println!("== Endgame close-up, {} players: {} games of network against table in {:.0?} ==", ru.n_players, games, t0.elapsed());
    println!("Positions: deck empty, playing from the hand, with a choice between the lowest playable ordinary card and a higher ordinary one.");
    println!("\n-- How often the network plays the higher card --");
    println!("  {:<48} {:>9}  {:>14}", "situation", "positions", "network higher");
    for (k, v) in &opps {
        println!("  {:<48} {:>9}  {:>13.1}%", &k[2..], v[0], 100.0 * v[1] as f64 / v[0].max(1) as f64);
    }
    println!("\n-- Table plays its lowest card (all copies), network a higher ordinary card: judged by {} rollouts per move --", cfg.samples);
    println!("Gain = the network's move minus the table's, in points of win chance (+- standard error). \"After the move\" lines use the true hidden cards.");
    println!("  {:<108} {:>7}  {:>15}  {:>15}", "situation", "judged", "network judges", "table judges");
    for (k, v) in &jud {
        if v.n < 30.0 {
            continue;
        }
        println!(
            "  {:<108} {:>7}  {:>+6.2} +- {:<5.2}  {:>+6.2} +- {:<5.2}",
            &k[2..],
            v.n,
            pp(ru, v.by_net / v.n),
            pp(ru, v.se(v.by_net, v.by_net_sq)),
            pp(ru, v.by_table / v.n),
            pp(ru, v.se(v.by_table, v.by_table_sq))
        );
    }
}
