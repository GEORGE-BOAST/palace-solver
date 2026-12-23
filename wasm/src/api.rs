//! Game sessions for the browser UI: seat-filtered views, legal moves with labels,
//! built-in players, and move grading (the same numbers as `palace play`).
use palace::abs::CoarseAbs;
use palace::engine::*;
use palace::policy::*;
use palace::search::*;
use palace::table::*;
use std::fmt::Write;

/// Build a strategy table from the bytes of a `blueprint-Np.bin` file
/// (same format as `Table::load`, without touching the file system).
pub fn table_from_bytes(buf: &[u8]) -> Result<Table, &'static str> {
    if buf.len() < 8 || &buf[..6] != b"PALBP1" {
        return Err("not a blueprint file");
    }
    let t = Table::new();
    let mut i = 8;
    while i < buf.len() {
        if i + 9 > buf.len() {
            return Err("truncated blueprint file");
        }
        let k = u64::from_le_bytes(buf[i..i + 8].try_into().unwrap());
        let n = buf[i + 8] as usize;
        if n == 0 || i + 9 + n > buf.len() {
            return Err("truncated blueprint file");
        }
        let probs = &buf[i + 9..i + 9 + n];
        t.update(
            k,
            n,
            |_| {},
            |v| {
                if v.len() == 2 * n {
                    for j in 0..n {
                        v[n + j] = probs[j] as f32;
                    }
                }
            },
        );
        i += 9 + n;
    }
    Ok(t)
}

pub const POLICY_TABLE: u32 = 0;
pub const POLICY_SEARCH: u32 = 1;
pub const POLICY_CASUAL: u32 = 2;
pub const POLICY_LOWEST: u32 = 3;
pub const POLICY_RANDOM: u32 = 4;

pub const GRADES: [&str; 5] = ["Best", "Good", "Inaccuracy", "Mistake", "Blunder"];

/// Same thresholds as the terminal practice mode (`src/play.rs`).
pub fn grade(loss_pp: f32, significant: bool) -> usize {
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

pub struct Game {
    pub ru: Rules,
    pub s: State,
    pub rng: Rng,
    table: &'static Table,
}

fn arr(out: &mut String, c: &[u8; NR]) {
    out.push('[');
    for r in 0..NR {
        if r > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}", c[r]);
    }
    out.push(']');
}

fn total(c: &[u8; NR]) -> u32 {
    c.iter().map(|&x| x as u32).sum()
}

fn requirement(ru: &Rules, s: &State) -> (&'static str, String) {
    if s.pile_n == 0 {
        return ("any", "Empty pile: anything can be played".into());
    }
    let mut specials = Vec::new();
    for r in [R2, R3, R10] {
        if ru.is_special(r) {
            specials.push(rank_name(r));
        }
    }
    let sp = specials.join("/");
    if s.eff < 0 || (ru.reset2 && s.eff as usize == R2) {
        ("any", "Anything can be played".into())
    } else if ru.seven_low && s.eff as usize == R7 {
        ("low", format!("Play 7 or lower, or {}", sp))
    } else {
        ("min", format!("Play {} or higher, or {}", rank_name(s.eff as usize), sp))
    }
}

fn move_json(out: &mut String, i: usize, a: Action) {
    let _ = write!(out, "{{\"i\":{},", i);
    match a {
        Action::SetUp(x) => {
            out.push_str("\"kind\":\"setup\",\"cards\":");
            arr(out, &unpack(x));
        }
        Action::Play { rank, n, up } => {
            let _ = write!(out, "\"kind\":\"play\",\"rank\":{},\"n\":{},\"up\":{}", rank, n, up);
        }
        Action::Pickup => out.push_str("\"kind\":\"pickup\""),
        Action::PickupTake(r) => {
            let _ = write!(out, "\"kind\":\"take\",\"rank\":{}", r);
        }
        Action::Flip => out.push_str("\"kind\":\"flip\""),
    }
    let _ = write!(out, ",\"label\":\"{}\"}}", a.describe());
}

impl Game {
    pub fn new(players: usize, seed: u64, table: &'static Table) -> Game {
        let ru = Rules::house(players);
        let mut rng = Rng::new(seed);
        let s = State::new(&ru, &mut rng);
        Game { ru, s, rng, table }
    }

    fn with_policy<R>(&mut self, policy: u32, samples: usize, f: impl FnOnce(&dyn Policy, &Rules, &State, &mut Rng) -> R) -> R {
        let bp = TablePolicy { table: self.table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
        match policy {
            POLICY_TABLE => f(&bp, &self.ru, &self.s, &mut self.rng),
            POLICY_SEARCH => {
                let sp = SearchPolicy { base: &bp, samples: samples.clamp(1, 5000) };
                f(&sp, &self.ru, &self.s, &mut self.rng)
            }
            POLICY_CASUAL => f(&HeuristicP, &self.ru, &self.s, &mut self.rng),
            POLICY_LOWEST => f(&LowestP, &self.ru, &self.s, &mut self.rng),
            _ => f(&RandomP, &self.ru, &self.s, &mut self.rng),
        }
    }

    /// Cards `seat` has not seen: deck, face-down cards, hidden hand cards, and during
    /// the face-up choice the cards other players have already (secretly) put face-up.
    pub fn unseen(&self, seat: usize) -> [u8; NR] {
        let s = &self.s;
        let mut u = s.pool;
        for q in 0..self.ru.n_players {
            if q != seat {
                for r in 0..NR {
                    u[r] += s.hand[q][r] - s.known[q][r];
                    if s.stage == SETUP {
                        u[r] += s.up[q][r];
                    }
                }
            }
        }
        u
    }

    /// JSON description of the game as `seat` sees it; `seat < 0` sees everything.
    pub fn view(&self, seat: i32) -> Result<String, &'static str> {
        let (ru, s) = (&self.ru, &self.s);
        let n = ru.n_players;
        if seat >= n as i32 {
            return Err("no such seat");
        }
        let all = seat < 0;
        let me = seat as usize;
        let mut o = String::with_capacity(1024);
        let stage = match s.stage {
            SETUP => "setup",
            PLAY => "play",
            _ => "over",
        };
        let _ = write!(
            o,
            "{{\"players\":{},\"seat\":{},\"stage\":\"{}\",\"turn\":{},\"winner\":{},\"ply\":{},\"deck\":{},\"burned\":{},\"burnedCards\":",
            n,
            seat.max(-1),
            stage,
            s.turn,
            s.winner,
            s.ply,
            s.deck_n,
            total(&s.burned)
        );
        arr(&mut o, &s.burned);
        let (need, need_text) = requirement(ru, s);
        let _ = write!(o, ",\"pile\":{{\"n\":{},\"top\":{},\"run\":{},\"eff\":{},\"need\":\"{}\",\"needText\":\"{}\",\"cards\":", s.pile_n, s.top, s.run, s.eff, need, need_text);
        arr(&mut o, &s.pile);
        o.push_str("},\"unseen\":");
        if all {
            arr(&mut o, &s.pool);
        } else {
            arr(&mut o, &self.unseen(me));
        }
        o.push_str(",\"seats\":[");
        for q in 0..n {
            if q > 0 {
                o.push(',');
            }
            let own = all || q == me;
            let zone = match s.zone(q) {
                Zone::Hand => "hand",
                Zone::Up => "up",
                Zone::Down => "down",
                Zone::Out => "out",
            };
            let _ = write!(o, "{{\"handN\":{},\"upN\":{},\"down\":{},\"zone\":\"{}\",\"hand\":", s.hand_n[q], s.up_n[q], s.down_n[q], zone);
            if own {
                arr(&mut o, &s.hand[q]);
            } else {
                o.push_str("null");
            }
            // cards in this hand that everyone watched being picked up
            o.push_str(",\"known\":");
            arr(&mut o, &s.known[q]);
            // face-up choices stay secret until everyone has chosen
            let up_hidden = !own && s.stage == SETUP;
            let _ = write!(o, ",\"upHidden\":{},\"up\":", up_hidden);
            if up_hidden {
                arr(&mut o, &[0; NR]);
            } else {
                arr(&mut o, &s.up[q]);
            }
            o.push('}');
        }
        o.push_str("],\"moves\":");
        if !s.is_over() && (all || s.turn as usize == me) {
            let mut m = Moves::new();
            s.legal(ru, &mut m);
            o.push('[');
            for i in 0..m.n {
                if i > 0 {
                    o.push(',');
                }
                move_json(&mut o, i, m.a[i]);
            }
            o.push(']');
        } else {
            o.push_str("null");
        }
        o.push('}');
        Ok(o)
    }

    fn apply_action(&mut self, a: Action) -> String {
        let before = self.s.clone();
        let p = before.turn as usize;
        self.s.apply(&self.ru, a, &mut self.rng);
        let after = &self.s;
        let mut rank: i32 = -1;
        let mut count = 0u32;
        let mut took = 0u32;
        let mut flip_played = false;
        let (kind, label) = match a {
            // which cards were chosen is not public until play starts (the view shows it then)
            Action::SetUp(_) => ("setup", "chose face-up cards".to_string()),
            Action::Play { rank: r, n, up } => {
                rank = r as i32;
                count = (n + up) as u32;
                ("play", a.describe())
            }
            Action::Pickup => {
                took = before.pile_n as u32;
                ("pickup", format!("picked up the pile ({} cards)", took))
            }
            Action::PickupTake(r) => {
                rank = r as i32;
                took = before.pile_n as u32 + 1;
                ("take", format!("picked up the pile and face-up {} ({} cards)", rank_name(r as usize), took))
            }
            Action::Flip => {
                let r = (0..NR).find(|&r| before.pool[r] > after.pool[r]).unwrap_or(0);
                rank = r as i32;
                count = 1;
                if before.can_play(&self.ru, r) {
                    flip_played = true;
                    ("flip", format!("flipped a face-down {}: it plays", rank_name(r)))
                } else {
                    took = before.pile_n as u32 + 1;
                    ("flip", format!("flipped a face-down {}: no good, takes it and the pile ({} cards)", rank_name(r), took))
                }
            }
        };
        let burn = matches!(a, Action::Play { .. } | Action::Flip) && after.pile_n == 0 && after.burned != before.burned;
        format!(
            "{{\"seat\":{},\"kind\":\"{}\",\"rank\":{},\"count\":{},\"took\":{},\"flipPlayed\":{},\"burn\":{},\"over\":{},\"winner\":{},\"label\":\"{}\"}}",
            p,
            kind,
            rank,
            count,
            took,
            flip_played,
            burn,
            after.is_over(),
            after.winner,
            label
        )
    }

    pub fn apply_index(&mut self, index: usize) -> Result<String, &'static str> {
        if self.s.is_over() {
            return Err("game is over");
        }
        let mut m = Moves::new();
        self.s.legal(&self.ru, &mut m);
        if index >= m.n {
            return Err("no such move");
        }
        Ok(self.apply_action(m.a[index]))
    }

    pub fn step(&mut self, policy: u32, samples: usize) -> Result<String, &'static str> {
        if self.s.is_over() {
            return Err("game is over");
        }
        let a = self.with_policy(policy, samples, |pol, ru, s, rng| pol.choose(ru, s, rng));
        Ok(self.apply_action(a))
    }

    /// Win chance of every legal move for the seat to act, as `palace play` computes it:
    /// rollouts with the solver's table strategy over hidden cards sampled consistently
    /// with what the seat has seen. `loss` and `se` are in points of win chance versus
    /// the best move (paired by sample); `grade` indexes `GRADES`.
    pub fn evaluate(&mut self, seat: usize, samples: usize) -> Result<String, &'static str> {
        if self.s.is_over() {
            return Err("game is over");
        }
        if self.s.turn as usize != seat {
            return Err("not this seat's turn");
        }
        let samples = samples.clamp(2, 5000);
        let mut m = Moves::new();
        self.s.legal(&self.ru, &mut m);
        let e = self.with_policy(POLICY_TABLE, 0, |base, ru, s, rng| evaluate_actions(ru, s, base, m.as_slice(), samples, rng));
        let ru = &self.ru;
        let best = e.best();
        let scale = 100.0 * (win_prob(ru, 1.0) - win_prob(ru, 0.0));
        let mut o = String::with_capacity(64 * m.n + 64);
        let _ = write!(o, "{{\"samples\":{},\"best\":{},\"moves\":[", samples, best);
        for i in 0..m.n {
            if i > 0 {
                o.push(',');
            }
            let (d, se) = e.diff(best, i);
            let loss = d * scale;
            let g = grade(loss, d > 2.0 * se);
            let _ = write!(o, "{{\"i\":{},\"win\":{:.2},\"loss\":{:.2},\"se\":{:.2},\"grade\":{}}}", i, 100.0 * win_prob(ru, e.mean(i)), loss, se * scale, g);
        }
        o.push_str("]}");
        Ok(o)
    }
}

/// Face-up selection study for the web app's chart: deal `deals` random six-card hands,
/// value every face-up choice with `samples` rollouts (as `evaluate` does), and compare
/// choices that differ by exactly one card. For ranks x and y, `sum[x][y] / n[x][y]` is
/// the average gain in points of win chance from putting x face-up and keeping y in hand
/// rather than the other way round (one value per deal, so `sq` gives a standard error).
/// `held[r]` counts deals containing rank r and `up[r]` those where the best choice put
/// at least one r face-up. Sums are returned so that runs with different seeds can be added.
pub fn setup_matrix(players: usize, deals: usize, samples: usize, seed: u64, table: &'static Table) -> String {
    let ru = Rules::house(players);
    let base = TablePolicy { table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
    let mut rng = Rng::new(seed);
    let scale = (100.0 * (win_prob(&ru, 1.0) - win_prob(&ru, 0.0))) as f64;
    let mut sum = [[0f64; NR]; NR];
    let mut sq = [[0f64; NR]; NR];
    let mut cnt = [[0u32; NR]; NR];
    let mut held = [0u32; NR];
    let mut up = [0u32; NR];
    let mut m = Moves::new();
    for _ in 0..deals {
        let mut s = State::new(&ru, &mut rng);
        // random seat: earlier seats choose first, as in a real game
        let seat = rng.below(players as u32) as usize;
        for _ in 0..seat {
            let a = base.choose(&ru, &s, &mut rng);
            s.apply(&ru, a, &mut rng);
        }
        s.legal(&ru, &mut m);
        let e = evaluate_actions(&ru, &s, &base, m.as_slice(), samples.max(2), &mut rng);
        let vals: Vec<f64> = (0..m.n).map(|i| e.mean(i) as f64 * scale).collect();
        let ups: Vec<[u8; NR]> = m.as_slice().iter().map(|a| if let Action::SetUp(x) = a { unpack(*x) } else { [0; NR] }).collect();
        let best = e.best();
        for r in 0..NR {
            if s.hand[seat][r] > 0 {
                held[r] += 1;
                if ups[best][r] > 0 {
                    up[r] += 1;
                }
            }
        }
        let mut dsum = [[0f64; NR]; NR];
        let mut dn = [[0u32; NR]; NR];
        for i in 0..m.n {
            for j in 0..m.n {
                // choices differing by exactly one card: i has x where j has y
                let (mut x, mut y, mut ok) = (NR, NR, true);
                for r in 0..NR {
                    match ups[i][r] as i32 - ups[j][r] as i32 {
                        0 => {}
                        1 if x == NR => x = r,
                        -1 if y == NR => y = r,
                        _ => ok = false,
                    }
                }
                if ok && x < NR && y < NR {
                    dsum[x][y] += vals[i] - vals[j];
                    dn[x][y] += 1;
                }
            }
        }
        for x in 0..NR {
            for y in 0..NR {
                if dn[x][y] > 0 {
                    let d = dsum[x][y] / dn[x][y] as f64;
                    sum[x][y] += d;
                    sq[x][y] += d * d;
                    cnt[x][y] += 1;
                }
            }
        }
    }
    let mut o = String::with_capacity(8192);
    let _ = write!(o, "{{\"players\":{},\"deals\":{},\"samples\":{},", players, deals, samples);
    let grid = |o: &mut String, name: &str, f: &dyn Fn(usize, usize) -> String| {
        let _ = write!(o, "\"{}\":[", name);
        for x in 0..NR {
            o.push_str(if x > 0 { ",[" } else { "[" });
            for y in 0..NR {
                if y > 0 {
                    o.push(',');
                }
                o.push_str(&f(x, y));
            }
            o.push(']');
        }
        o.push_str("],");
    };
    grid(&mut o, "sum", &|x, y| format!("{:.4}", sum[x][y]));
    grid(&mut o, "sq", &|x, y| format!("{:.4}", sq[x][y]));
    grid(&mut o, "n", &|x, y| cnt[x][y].to_string());
    let list = |v: &[u32; NR]| v.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",");
    let _ = write!(o, "\"held\":[{}],\"up\":[{}]}}", list(&held), list(&up));
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(n: usize) -> &'static Table {
        let path = format!("{}/../strategy/blueprint-{}p.bin", env!("CARGO_MANIFEST_DIR"), n);
        let bytes = std::fs::read(path).expect("strategy table");
        Box::leak(Box::new(table_from_bytes(&bytes).unwrap()))
    }

    #[test]
    fn from_bytes_matches_load() {
        for n in 2..=4 {
            let path = format!("{}/../strategy/blueprint-{}p.bin", env!("CARGO_MANIFEST_DIR"), n);
            let a = Table::load(&path).unwrap();
            let b = table(n);
            assert_eq!(a.len(), b.len());
            let mut checked = 0;
            a.for_each(|k, v| {
                let n = v.len() / 2;
                let mut pa = vec![0f32; n];
                let mut pb = vec![0f32; n];
                assert_eq!(a.average(k, &mut pa), b.average(k, &mut pb));
                assert_eq!(pa, pb);
                checked += 1;
            });
            assert!(checked > 1000);
        }
        assert!(table_from_bytes(b"nope").is_err());
        assert!(table_from_bytes(b"PALBP1\0\0\x01\x02").is_err());
    }

    /// The view for a seat must not depend on anything that seat cannot know:
    /// re-dealing the hidden cards must leave it unchanged.
    #[test]
    fn view_hides_hidden_cards() {
        for n in 2..=4 {
            let t = table(n);
            for seed in 0..30u64 {
                let mut g = Game::new(n, seed, t);
                let mut steps = 0;
                while !g.s.is_over() {
                    for seat in 0..n {
                        let v = g.view(seat as i32).unwrap();
                        if g.s.stage == PLAY {
                            let mut r = Rng::new(seed * 1000 + steps);
                            let alt = Game { ru: g.ru.clone(), s: g.s.determinize(&g.ru, seat, &mut r), rng: g.rng.clone(), table: t };
                            assert_eq!(v, alt.view(seat as i32).unwrap());
                        }
                        // unseen + everything visible = the whole deck
                        let u = g.unseen(seat);
                        for r in 0..NR {
                            let mut seen = g.s.pile[r] + g.s.burned[r] + g.s.hand[seat][r] + g.s.up[seat][r];
                            for q in 0..n {
                                if q != seat {
                                    seen += g.s.known[q][r];
                                    if g.s.stage != SETUP {
                                        seen += g.s.up[q][r];
                                    }
                                }
                            }
                            assert_eq!(seen + u[r], 4);
                        }
                        assert_eq!(v.contains("\"moves\":["), g.s.turn as usize == seat);
                    }
                    g.step(POLICY_CASUAL, 0).unwrap();
                    steps += 1;
                }
            }
        }
    }

    #[test]
    fn setup_view_hides_other_face_up_choices() {
        let t = table(3);
        let mut g = Game::new(3, 7, t);
        g.step(POLICY_CASUAL, 0).unwrap();
        assert_eq!(g.s.up_n[0], 3);
        let v = g.view(1).unwrap();
        assert!(v.contains("\"upHidden\":true,\"up\":[0,0,0,0,0,0,0,0,0,0,0,0,0]"));
        let all = g.view(-1).unwrap();
        assert!(!all.contains("\"upHidden\":true"));
        assert!(!all.contains("\"hand\":null"));
    }

    #[test]
    fn every_policy_finishes_games_and_evaluate_is_sane() {
        for n in 2..=4 {
            let t = table(n);
            for policy in [POLICY_TABLE, POLICY_SEARCH, POLICY_CASUAL, POLICY_LOWEST, POLICY_RANDOM] {
                let mut g = Game::new(n, 42 + policy as u64, t);
                while !g.s.is_over() {
                    let ev = g.step(policy, 8).unwrap();
                    assert!(ev.starts_with("{\"seat\":"));
                    g.s.check(&g.ru);
                }
                assert!(g.step(policy, 8).is_err());
            }
            let mut g = Game::new(n, 9, t);
            let seat = g.s.turn as usize;
            assert!(g.evaluate((seat + 1) % n, 20).is_err());
            let e = g.evaluate(seat, 20).unwrap();
            assert!(e.contains("\"grade\":0"));
            assert!(g.apply_index(999).is_err());
            assert!(g.apply_index(0).is_ok());
        }
    }

    #[test]
    fn setup_matrix_is_antisymmetric_and_likes_tens() {
        let json = setup_matrix(2, 60, 24, 5, table(2));
        let grab = |name: &str| -> Vec<Vec<f64>> {
            let start = json.find(&format!("\"{}\":[[", name)).unwrap() + name.len() + 4;
            let end = start + json[start..].find("]]").unwrap();
            json[start..end].split("],[").map(|row| row.trim_matches(|c| c == '[' || c == ']').split(',').map(|v| v.parse().unwrap()).collect()).collect()
        };
        let (sum, n) = (grab("sum"), grab("n"));
        let mut ten_vs_low = 0.0;
        for x in 0..NR {
            assert_eq!(n[x][x], 0.0);
            for y in 0..NR {
                assert_eq!(n[x][y], n[y][x]);
                assert!((sum[x][y] + sum[y][x]).abs() < 0.01);
            }
            if (2..=4).contains(&x) {
                ten_vs_low += sum[R10][x];
            }
        }
        // a 10 face-up instead of a 4, 5 or 6 is the clearest result of the study
        assert!(ten_vs_low > 0.0);
        assert!(json.contains("\"held\":[") && json.ends_with("]}"));
    }
}
