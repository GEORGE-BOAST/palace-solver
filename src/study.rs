//! Experiments that turn the solver into rules of thumb.
use crate::abs::*;
use crate::engine::*;
use crate::policy::*;
use crate::search::*;
use std::collections::BTreeMap;
use std::sync::Mutex;

fn pp(ru: &Rules, du: f64) -> f64 {
    100.0 * du * (win_prob(ru, 1.0) - win_prob(ru, 0.0)) as f64
}

#[derive(Default, Clone)]
struct Acc {
    n: f64,
    sum: f64,
    sq: f64,
}
impl Acc {
    fn add(&mut self, x: f64) {
        self.n += 1.0;
        self.sum += x;
        self.sq += x * x;
    }
    fn mean(&self) -> f64 {
        self.sum / self.n
    }
    fn se(&self) -> f64 {
        if self.n < 2.0 {
            return f64::NAN;
        }
        ((self.sq / self.n - self.mean() * self.mean()).max(0.0) / (self.n - 1.0)).sqrt()
    }
    fn merge(&mut self, o: &Acc) {
        self.n += o.n;
        self.sum += o.sum;
        self.sq += o.sq;
    }
}

/// Which cards to put face-up. For random deals, value every distinct choice by rollouts.
/// Reports (a) for each pair of card types, how much better it is to put X face-up and
/// keep Y in hand than the reverse, and (b) the cost of simple fixed priority orders.
pub fn study_setup(ru: &Rules, base: &dyn Policy, deals: usize, samples: usize, threads: usize) {
    let orders: Vec<(&str, Vec<usize>)> = vec![
        ("casual: 10, 2, 3, then highest", vec![2, 0, 1, 4, 5, 6, 7, 3, 8]),
        ("highest cards only (specials treated by face value)", vec![4, 5, 6, 2, 7, 3, 8, 1, 0]),
        ("keep specials in hand: highest ordinary cards up", vec![4, 5, 6, 7, 3, 8, 2, 0, 1]),
        ("2, 10, 3, then highest", vec![0, 2, 1, 4, 5, 6, 7, 3, 8]),
        ("10, 2, A, 3, then highest", vec![2, 0, 4, 1, 5, 6, 7, 3, 8]),
        ("10, A, 2, 3, then highest", vec![2, 4, 0, 1, 5, 6, 7, 3, 8]),
        ("A, 10, 2, K, 3, then highest", vec![4, 2, 0, 5, 1, 6, 7, 3, 8]),
        ("10, 3, A, K, 2, then highest", vec![2, 1, 4, 5, 0, 6, 7, 3, 8]),
        ("10, 3, A, 2, K, then highest", vec![2, 1, 4, 0, 5, 6, 7, 3, 8]),
        ("10, A, 3, K, 2, then highest", vec![2, 4, 1, 5, 0, 6, 7, 3, 8]),
        ("10, A, 3, K, 2, Q/J, 7, 8/9, 4-6", vec![2, 4, 1, 5, 0, 6, 3, 7, 8]),
        ("2, 3, 10, then highest", vec![0, 1, 2, 4, 5, 6, 7, 3, 8]),
        ("3, 2, 10, then highest", vec![1, 0, 2, 4, 5, 6, 7, 3, 8]),
    ];
    // pair[x][y]: value(X up, Y in hand) - value(Y up, X in hand), other two up-cards equal
    let pair: Mutex<Vec<Vec<Acc>>> = Mutex::new(vec![vec![Acc::default(); 9]; 9]);
    let order_loss: Mutex<Vec<Acc>> = Mutex::new(vec![Acc::default(); orders.len()]);
    let blueprint_loss: Mutex<Acc> = Mutex::new(Acc::default());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for th in 0..threads {
            let (pair, order_loss, blueprint_loss, next, orders) = (&pair, &order_loss, &blueprint_loss, &next, &orders);
            sc.spawn(move || {
                let mut rng = Rng::new(900 + th as u64);
                let mut m = Moves::new();
                loop {
                    if next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= deals {
                        break;
                    }
                    let mut s = State::new(ru, &mut rng);
                    // random seat: let earlier seats choose first
                    let seat = rng.below(ru.n_players as u32) as usize;
                    for _ in 0..seat {
                        let a = base.choose(ru, &s, &mut rng);
                        s.apply(ru, a, &mut rng);
                    }
                    CoarseAbs.key_actions(ru, &s, &mut m);
                    if m.n < 2 {
                        continue;
                    }
                    let e = evaluate_actions(ru, &s, base, m.as_slice(), samples, &mut rng);
                    let vals: Vec<f64> = (0..m.n).map(|i| e.mean(i) as f64).collect();
                    let best = vals.iter().cloned().fold(f64::MIN, f64::max);
                    // class signature of each candidate
                    let sigs: Vec<[u8; 9]> = (0..m.n)
                        .map(|i| {
                            let mut c = [0u8; 9];
                            if let Action::SetUp(x) = m.a[i] {
                                let u = unpack(x);
                                for r in 0..NR {
                                    c[card_class(ru, r)] += u[r];
                                }
                            }
                            c
                        })
                        .collect();
                    {
                        let mut pr = pair.lock().unwrap();
                        for i in 0..m.n {
                            for j in 0..m.n {
                                // candidates differing by exactly one card: i has x where j has y
                                let mut x = 99;
                                let mut y = 99;
                                let mut ok = true;
                                for c in 0..9 {
                                    let d = sigs[i][c] as i32 - sigs[j][c] as i32;
                                    if d == 1 && x == 99 {
                                        x = c;
                                    } else if d == -1 && y == 99 {
                                        y = c;
                                    } else if d != 0 {
                                        ok = false;
                                    }
                                }
                                if ok && x != 99 && y != 99 {
                                    pr[x][y].add(vals[i] - vals[j]);
                                }
                            }
                        }
                    }
                    let mut hc = [0u8; 9];
                    for r in 0..NR {
                        hc[card_class(ru, r)] += s.hand[s.turn as usize][r];
                    }
                    let mut ol = order_loss.lock().unwrap();
                    for (oi, (_, ord)) in orders.iter().enumerate() {
                        let mut want = [0u8; 9];
                        let mut left = ru.n_up;
                        for &c in ord {
                            let k = hc[c].min(left);
                            want[c] = k;
                            left -= k;
                        }
                        let idx = sigs.iter().position(|sg| *sg == want).unwrap();
                        ol[oi].add(best - vals[idx]);
                    }
                    drop(ol);
                    // what the blueprint itself would choose
                    let a = base.choose(ru, &s, &mut rng);
                    if let Some(idx) = m.as_slice().iter().position(|&b| b == a) {
                        blueprint_loss.lock().unwrap().add(best - vals[idx]);
                    }
                }
            });
        }
    });
    let pr = pair.into_inner().unwrap();
    println!("\n== Face-up selection ({} players, {} deals x {} rollouts per option) ==", ru.n_players, deals, samples);
    println!("Gain in win chance (percentage points) from putting the ROW card face-up and keeping the COLUMN card in hand, instead of the reverse:");
    print!("{:>6}", "");
    for c in 0..9 {
        print!("{:>7}", CLASS_NAMES[c]);
    }
    println!();
    for x in 0..9 {
        print!("{:>6}", CLASS_NAMES[x]);
        for y in 0..9 {
            if x == y || pr[x][y].n < 30.0 {
                print!("{:>7}", ".");
            } else {
                print!("{:>+7.1}", pp(ru, pr[x][y].mean()));
            }
        }
        println!();
    }
    // overall ranking: average advantage over the other classes
    let mut score: Vec<(f64, usize)> = (0..9)
        .map(|x| {
            let mut a = Acc::default();
            for y in 0..9 {
                if x != y && pr[x][y].n >= 30.0 {
                    a.add(pp(ru, pr[x][y].mean()));
                }
            }
            (a.mean(), x)
        })
        .collect();
    score.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("Face-up priority (average gain vs the other card types): {}", score.iter().map(|(v, c)| format!("{} ({:+.1})", CLASS_NAMES[*c], v)).collect::<Vec<_>>().join("  >  "));
    println!("Cost of always following a fixed priority order, vs the best choice for each deal");
    println!("(the 'best' is picked from noisy estimates, so all costs are inflated by the same small amount; compare rows):");
    let ol = order_loss.into_inner().unwrap();
    for (oi, (name, _)) in orders.iter().enumerate() {
        println!("  {:<55} {:5.2} +- {:.2} points", name, pp(ru, ol[oi].mean()), pp(ru, ol[oi].se()));
    }
    let bl = blueprint_loss.into_inner().unwrap();
    println!("  {:<55} {:5.2} +- {:.2} points", "solver table's own choice", pp(ru, bl.mean()), pp(ru, bl.se()));
}

/// In-play audit: sample decisions from solver self-play, value the candidate moves by
/// rollouts, and average the *differences* between named options per situation.
pub fn study_play(ru: &Rules, base: &dyn Policy, games: usize, samples: usize, threads: usize, sample_rate: f32) {
    let acc: Mutex<BTreeMap<String, Acc>> = Mutex::new(BTreeMap::new());
    let decisions = std::sync::atomic::AtomicUsize::new(0);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for th in 0..threads {
            let (acc, next, decisions) = (&acc, &next, &decisions);
            sc.spawn(move || {
                let mut rng = Rng::new(7000 + th as u64);
                let mut m = Moves::new();
                let mut local: BTreeMap<String, Acc> = BTreeMap::new();
                loop {
                    if next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= games {
                        break;
                    }
                    let mut s = State::new(ru, &mut rng);
                    while !s.is_over() {
                        let p = s.turn as usize;
                        if s.stage == PLAY && s.zone(p) == Zone::Hand {
                            decisions.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if rng.f32() < sample_rate {
                                audit(ru, base, &s, samples, &mut rng, &mut m, &mut local);
                            }
                        }
                        let a = base.choose(ru, &s, &mut rng);
                        s.apply(ru, a, &mut rng);
                    }
                }
                let mut g = acc.lock().unwrap();
                for (k, v) in local {
                    g.entry(k).or_default().merge(&v);
                }
            });
        }
    });
    let acc = acc.into_inner().unwrap();
    let per_game = decisions.into_inner() as f64 / games as f64;
    let total_sampled: f64 = acc.iter().filter(|(k, _)| k.starts_with("00 ")).map(|(_, v)| v.n).sum();
    println!("\n== In-play audit ({} players): {} hand-phase decisions sampled from solver self-play, {} rollouts per move ==", ru.n_players, total_sampled, samples);
    println!("A player makes about {:.1} hand-phase decisions per game.", per_game / ru.n_players as f64);
    println!("Each line: situation | how often it comes up (% of hand-phase decisions) | average gain in win chance, in points, of the first option over the second (+- standard error)");
    for (k, v) in &acc {
        if k.starts_with("00 ") || v.n < 40.0 {
            continue;
        }
        println!("  {:<92} {:5.2}%  {:+6.2} +- {:.2}", k, 100.0 * v.n / total_sampled, pp(ru, v.mean()), pp(ru, v.se()));
    }
}

fn pile_bucket(n: u8) -> &'static str {
    match n {
        0 => "pile 0",
        1..=3 => "pile 1-3",
        4..=8 => "pile 4-8",
        _ => "pile 9+",
    }
}
fn deck_bucket(n: u8) -> &'static str {
    match n {
        0 => "deck empty",
        1..=12 => "deck 1-12",
        _ => "deck 13+",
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

fn audit(ru: &Rules, base: &dyn Policy, s: &State, samples: usize, rng: &mut Rng, m: &mut Moves, out: &mut BTreeMap<String, Acc>) {
    let p = s.turn as usize;
    let h = &s.hand[p];
    // named options
    let mut low = None;
    for r in 0..NR {
        if h[r] > 0 && !ru.is_special(r) && s.can_play(ru, r) {
            low = Some(r);
            break;
        }
    }
    m.clear();
    let mut names: Vec<&'static str> = Vec::new();
    let up_extra = |r: usize| if ru.last_up_with_hand && s.deck_n == 0 && h[r] == s.hand_n[p] { s.up[p][r] } else { 0 };
    if let Some(l) = low {
        m.push(Action::Play { rank: l as u8, n: h[l], up: up_extra(l) });
        names.push("low-all");
        if h[l] >= 2 {
            m.push(Action::Play { rank: l as u8, n: 1, up: 0 });
            names.push("low-one");
        }
        // next ordinary rank up
        for r in (l + 1)..NR {
            if h[r] > 0 && !ru.is_special(r) && s.can_play(ru, r) {
                m.push(Action::Play { rank: r as u8, n: h[r], up: 0 });
                names.push("next");
                break;
            }
        }
    }
    for (r, nm) in [(R2, "two"), (R3, "three"), (R10, "ten")] {
        if ru.is_special(r) && h[r] > 0 {
            m.push(Action::Play { rank: r as u8, n: 1, up: up_extra(r).min(if h[r] == 1 { 4 } else { 0 }) });
            names.push(nm);
        }
    }
    if s.pile_n > 0 {
        m.push(Action::Pickup);
        names.push("pickup");
    }
    out.entry("00 all".into()).or_default().add(0.0);
    if m.n < 2 {
        return;
    }
    let e = evaluate_actions(ru, s, base, m.as_slice(), samples, rng);
    let idx = |nm: &str| names.iter().position(|&x| x == nm);
    let mut rec = |key: String, a: usize, b: usize| {
        out.entry(key).or_default().add(e.mean(a) as f64 - e.mean(b) as f64);
    };
    let deck = deck_bucket(s.deck_n);
    let pile = pile_bucket(s.pile_n);
    let good = pile_goodies(ru, s);
    let opp = (p + 1) % ru.n_players;
    let opp_close = s.zone(opp) != Zone::Hand || (s.deck_n == 0 && s.hand_n[opp] <= 2);
    if let Some(la) = idx("low-all") {
        let l = low.unwrap();
        if let Some(lo) = idx("low-one") {
            rec(format!("A pair/trips: play all copies vs just one | lowest {} | {}", rank_group(l), deck), la, lo);
            rec("A pair/trips: play all copies vs just one | overall".to_string(), la, lo);
        }
        if let Some(nx) = idx("next") {
            rec(format!("B play lowest card vs skip to next-lowest | {}", deck), la, nx);
        }
        for (nm, label) in [("two", "2"), ("three", "3"), ("ten", "10")] {
            if let Some(sp) = idx(nm) {
                rec(format!("C have an ordinary play: play it vs use a {} | lowest {} | {}", label, rank_group(l), deck), la, sp);
                rec(format!("C have an ordinary play: play it vs use a {} | overall", label), la, sp);
                if nm == "ten" {
                    rec(format!("C2 ordinary play vs 10 by pile size | {} | lowest {}", pile, rank_group(l)), la, sp);
                }
                if opp_close {
                    rec(format!("C3 opponent nearly out: ordinary play vs use a {}", label), la, sp);
                }
            }
        }
        if let Some(pu) = idx("pickup") {
            rec(format!("D voluntary pick-up: play lowest vs pick up | lowest {} | {} | {}", rank_group(l), pile, deck), la, pu);
            rec("D voluntary pick-up: play lowest vs pick up | overall".to_string(), la, pu);
            if good > 0 {
                rec(format!("D2 pile holds {} special(s): play lowest {} vs pick up | {} | {}", good.min(2), rank_group(l), pile, deck), la, pu);
            }
        }
    } else {
        // no ordinary play: specials or pick up
        let pu = idx("pickup");
        let mut best_sp: Option<usize> = None;
        for nm in ["two", "three", "ten"] {
            if let Some(sp) = idx(nm) {
                if let Some(pu) = pu {
                    rec(format!("E no ordinary play: use a {} vs pick up | {} | {}", match nm { "two" => "2", "three" => "3", _ => "10" }, pile, deck), sp, pu);
                }
                best_sp = Some(sp);
            }
        }
        let _ = best_sp;
        if let (Some(a), Some(b)) = (idx("three"), idx("two")) {
            rec(format!("F no ordinary play, holding both: use the 3 vs the 2 | {}", deck), a, b);
        }
        if let (Some(a), Some(b)) = (idx("three"), idx("ten")) {
            rec(format!("F no ordinary play, holding both: use the 3 vs the 10 | {}", pile), a, b);
        }
        if let (Some(a), Some(b)) = (idx("two"), idx("ten")) {
            rec(format!("F no ordinary play, holding both: use the 2 vs the 10 | {}", pile), a, b);
        }
    }
}
