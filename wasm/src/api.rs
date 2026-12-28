//! Game sessions for the browser UI: seat-filtered views, legal moves with labels,
//! built-in players, and move grading (the same numbers as `palace play`).
use palace::abs::{Abstraction, CoarseAbs};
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

    /// The position as the look-ahead plays it out: the same cards, with the action
    /// count set back to zero. Play-outs otherwise stop at the game's 400-action limit,
    /// so late in a long game every move would be scored as the same draw and the
    /// look-ahead could no longer tell moves apart.
    fn lookahead_state(&self) -> State {
        let mut s = self.s.clone();
        s.ply = 0;
        s
    }

    fn with_policy<R>(&mut self, policy: u32, samples: usize, f: impl FnOnce(&dyn Policy, &Rules, &State, &mut Rng) -> R) -> R {
        let bp = TablePolicy { table: self.table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
        match policy {
            POLICY_TABLE => f(&bp, &self.ru, &self.s, &mut self.rng),
            POLICY_SEARCH => {
                let sp = SearchPolicy { base: &bp, samples: samples.clamp(1, 5000) };
                f(&sp, &self.ru, &self.lookahead_state(), &mut self.rng)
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
        let fresh = self.lookahead_state();
        let e = self.with_policy(POLICY_TABLE, 0, |base, ru, _, rng| evaluate_actions(ru, &fresh, base, m.as_slice(), samples, rng));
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

/// One line of "what the solver looks at": a name and the value it sees.
fn seen(o: &mut String, first: &mut bool, name: &str, value: &str) {
    if !*first {
        o.push(',');
    }
    *first = false;
    let _ = write!(o, "{{\"name\":\"{}\",\"value\":\"{}\"}}", name, value);
}

impl Game {
    /// How the table strategy sees the position of the seat to act, for the web app's
    /// explainer. `sees` lists the few facts the strategy table is indexed by (the same
    /// buckets as `palace::abs::CoarseAbs`; everything else about the position is
    /// ignored). `moves` has one entry per legal move, in the order of `view`: whether
    /// the solver considers it at all (`cand`), the probability stored in the table
    /// (`raw`) and the probability it actually plays it with after small values are
    /// dropped (`p`). `known` is false when the table has never met the situation and a
    /// simple rule of thumb decides instead.
    pub fn think(&self) -> Result<String, &'static str> {
        if self.s.is_over() {
            return Err("game is over");
        }
        let (ru, s) = (&self.ru, &self.s);
        let seat = s.turn as usize;
        let n = ru.n_players;
        let mut legal = Moves::new();
        s.legal(ru, &mut legal);
        let bp = TablePolicy { table: self.table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
        let mut cand = Moves::new();
        let mut p = [0f32; 72];
        let known = bp.strategy(ru, s, &mut cand, &mut p);
        let mut raw = [0f32; 72];
        let mut c2 = Moves::new();
        let key = CoarseAbs.key_actions(ru, s, &mut c2);
        if cand.n == 1 {
            raw[0] = 1.0;
        } else if !self.table.average(key, &mut raw[..cand.n]) {
            raw[..cand.n].copy_from_slice(&p[..cand.n]);
        }

        let zone = match (s.stage, s.zone(seat)) {
            (SETUP, _) => "setup",
            (_, Zone::Hand) => "hand",
            (_, Zone::Up) => "up",
            _ => "down",
        };
        let mut o = String::with_capacity(1024);
        let _ = write!(o, "{{\"seat\":{},\"zone\":\"{}\",\"known\":{},\"forced\":{},\"sees\":[", seat, zone, known, cand.n == 1);
        let mut first = true;
        let demand = if s.eff < 0 || s.eff as usize == R2 {
            "nothing to beat"
        } else if s.eff as usize == R7 {
            "7 or lower"
        } else if s.eff <= 10 {
            "a card up to a queen"
        } else {
            "a king or an ace"
        };
        let context = |o: &mut String, first: &mut bool| {
            let pile = match s.pile_n {
                0 => "empty",
                1..=3 => "small (1 to 3 cards)",
                4..=8 => "medium (4 to 8 cards)",
                _ => "large (9 or more cards)",
            };
            seen(o, first, "Pile size", pile);
            seen(o, first, "A 2, 3 or 10 in the pile", if palace::abs::pile_goodies(ru, s) > 0 { "yes" } else { "no" });
            let next = (seat + 1) % n;
            let status = match s.zone(next) {
                Zone::Hand if s.hand_n[next] > 3 => "holds more than 3 cards",
                Zone::Hand => "holds 3 cards or fewer",
                Zone::Up => "is on their face-up cards",
                _ => "is on their face-down cards",
            };
            seen(o, first, "Next player", status);
            if n > 2 {
                let mut danger = 0;
                for d in 2..n {
                    danger = danger.max(match s.zone((seat + d) % n) {
                        Zone::Hand => 0,
                        Zone::Up => 1,
                        _ => 2,
                    });
                }
                seen(o, first, "Closest other player", ["still has a hand", "is on face-up cards", "is on face-down cards"][danger]);
            }
        };
        match zone {
            "setup" => {
                let names = palace::abs::CLASS_NAMES;
                let mut groups = [0u8; 9];
                for r in 0..NR {
                    groups[palace::abs::card_class(ru, r)] += s.hand[seat][r];
                }
                let mut text = String::new();
                for (g, c) in groups.iter().enumerate() {
                    for _ in 0..*c {
                        if !text.is_empty() {
                            text.push_str(", ");
                        }
                        text.push_str(names[g]);
                    }
                }
                seen(&mut o, &mut first, "The six cards, by group", &text);
                seen(&mut o, &mut first, "Number of players", &n.to_string());
            }
            "hand" => {
                let mut low = None;
                for r in 0..NR {
                    if s.hand[seat][r] > 0 && !ru.is_special(r) && s.can_play(ru, r) {
                        low = Some(r);
                        break;
                    }
                }
                const RANKS: [&str; 13] = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"];
                seen(&mut o, &mut first, "Lowest ordinary card it can play", low.map_or("none", |r| RANKS[r]));
                seen(&mut o, &mut first, "The pile asks for", demand);
                let hand = match s.hand_n[seat] {
                    1..=2 => "1 or 2 cards",
                    3 => "3 cards",
                    4..=6 => "4 to 6 cards",
                    _ => "7 or more cards",
                };
                seen(&mut o, &mut first, "Hand size", hand);
                let deck = match s.deck_n {
                    0 => "empty",
                    1..=12 => "low (1 to 12 cards)",
                    _ => "plenty (13 or more)",
                };
                seen(&mut o, &mut first, "Deck", deck);
                context(&mut o, &mut first);
            }
            "up" => {
                seen(&mut o, &mut first, "The pile asks for", demand);
                context(&mut o, &mut first);
            }
            _ => {}
        }
        o.push_str("],\"moves\":[");
        for i in 0..legal.n {
            if i > 0 {
                o.push(',');
            }
            let at = cand.as_slice().iter().position(|a| *a == legal.a[i]);
            let (r, q) = at.map_or((0.0, 0.0), |k| (raw[k], p[k]));
            let _ = write!(o, "{{\"i\":{},\"cand\":{},\"raw\":{:.4},\"p\":{:.4}}}", i, at.is_some(), r, q);
        }
        o.push_str("]}");
        Ok(o)
    }
}

/// Number of different face-up sets: three cards chosen from 13 ranks with repeats.
pub const N_SETS: usize = 455;

/// A fresh deal in which `seat` holds exactly the six cards `six` (counts per rank) and
/// everyone else is dealt at random from the rest of the deck. Nobody has chosen yet.
fn deal_with(ru: &Rules, seat: usize, six: &[u8; NR], rng: &mut Rng) -> Option<State> {
    let per = (ru.hand_size + ru.n_up) as u32;
    if seat >= ru.n_players || total(six) != per || (0..NR).any(|r| six[r] > ru.deck[r]) {
        return None;
    }
    let mut s = State::new(ru, rng);
    s.pool = ru.deck;
    for r in 0..NR {
        s.pool[r] -= six[r];
    }
    for p in 0..ru.n_players {
        s.hand[p] = [0; NR];
        if p == seat {
            s.hand[p] = *six;
            continue;
        }
        for _ in 0..per {
            let r = rng.pick(&s.pool);
            s.pool[r] -= 1;
            s.hand[p][r] += 1;
        }
    }
    Some(s)
}

/// How good is each possible set of three face-up cards? For every one of the 455 sets
/// (ranks a <= b <= c, in that order) play `games` games in which a random seat puts
/// exactly that set face-up, holds three random other cards, and everyone then plays the
/// solver's table strategy. Returns wins and draws per set so batches can be added up.
pub fn faceup_batch(players: usize, games: usize, seed: u64, table: &'static Table) -> String {
    let ru = Rules::house(players);
    let base = TablePolicy { table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
    let mut rng = Rng::new(seed);
    let mut wins = Vec::with_capacity(N_SETS);
    let mut draws = Vec::with_capacity(N_SETS);
    for a in 0..NR {
        for b in a..NR {
            for c in b..NR {
                let mut up = [0u8; NR];
                up[a] += 1;
                up[b] += 1;
                up[c] += 1;
                let (mut w, mut d) = (0u32, 0u32);
                for _ in 0..games {
                    let seat = rng.below(players as u32) as usize;
                    let mut rest = ru.deck;
                    let mut six = up;
                    for r in 0..NR {
                        rest[r] -= up[r];
                    }
                    for _ in 0..ru.hand_size {
                        let r = rng.pick(&rest);
                        rest[r] -= 1;
                        six[r] += 1;
                    }
                    let mut s = deal_with(&ru, seat, &six, &mut rng).expect("valid deal");
                    while !s.is_over() {
                        let act = if s.stage == SETUP && s.turn as usize == seat { Action::SetUp(pack(&up)) } else { base.choose(&ru, &s, &mut rng) };
                        s.apply(&ru, act, &mut rng);
                    }
                    if s.winner < 0 {
                        d += 1;
                    } else if s.winner as usize == seat {
                        w += 1;
                    }
                }
                wins.push(w.to_string());
                draws.push(d.to_string());
            }
        }
    }
    format!("{{\"players\":{},\"games\":{},\"wins\":[{}],\"draws\":[{}]}}", players, games, wins.join(","), draws.join(","))
}

/// Win chance of every way to split the six cards `six` into face-up and hand, valued
/// like `Game::evaluate` (same grades). The seat is random; the other hands are unknown.
pub fn eval_hand(players: usize, six: &[u8; NR], samples: usize, seed: u64, table: &'static Table) -> Result<String, &'static str> {
    let ru = Rules::house(players);
    let base = TablePolicy { table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
    let mut rng = Rng::new(seed);
    let seat = rng.below(players as u32) as usize;
    let mut s = deal_with(&ru, seat, six, &mut rng).ok_or("pick six cards, at most four of a rank")?;
    s.turn = seat as u8;
    let mut m = Moves::new();
    s.legal(&ru, &mut m);
    let samples = samples.clamp(2, 5000);
    let e = evaluate_actions(&ru, &s, &base, m.as_slice(), samples, &mut rng);
    let best = e.best();
    let scale = 100.0 * (win_prob(&ru, 1.0) - win_prob(&ru, 0.0));
    let mut o = String::with_capacity(96 * m.n + 64);
    let _ = write!(o, "{{\"samples\":{},\"best\":{},\"moves\":[", samples, best);
    for i in 0..m.n {
        if i > 0 {
            o.push(',');
        }
        let (d, se) = e.diff(best, i);
        let loss = d * scale;
        let _ = write!(o, "{{\"i\":{},\"win\":{:.2},\"loss\":{:.2},\"se\":{:.2},\"grade\":{},\"cards\":", i, 100.0 * win_prob(&ru, e.mean(i)), loss, se * scale, grade(loss, d > 2.0 * se));
        if let Action::SetUp(x) = m.a[i] {
            arr(&mut o, &unpack(x));
        } else {
            o.push_str("[]");
        }
        o.push('}');
    }
    o.push_str("]}");
    Ok(o)
}

/// Which face-up set does the solver's strategy actually choose? Deals `deals` random
/// six-card hands to a random seat and reads the table strategy's choice. For each of the
/// 455 sets (same order as `faceup_batch`) `avail` counts the deals in which the set
/// could be chosen and `chosen` adds up the probability the strategy gave it. The table
/// treats cards of the same class (for example 8 and 9) alike, and its pick within a
/// class is the higher card.
pub fn choice_batch(players: usize, deals: usize, seed: u64, table: &'static Table) -> String {
    let ru = Rules::house(players);
    let base = TablePolicy { table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
    let mut rng = Rng::new(seed);
    let mut index = [[[0usize; NR]; NR]; NR];
    let mut k = 0;
    for a in 0..NR {
        for b in a..NR {
            for c in b..NR {
                index[a][b][c] = k;
                k += 1;
            }
        }
    }
    let set_index = |up: &[u8; NR]| {
        let mut v = [0usize; 3];
        let mut n = 0;
        for r in 0..NR {
            for _ in 0..up[r] {
                if n < 3 {
                    v[n] = r;
                    n += 1;
                }
            }
        }
        index[v[0]][v[1]][v[2]]
    };
    let mut avail = vec![0u32; N_SETS];
    let mut chosen = vec![0f64; N_SETS];
    let mut all = Moves::new();
    let mut m = Moves::new();
    let mut p = [0f32; 72];
    for _ in 0..deals {
        let mut s = State::new(&ru, &mut rng);
        s.turn = rng.below(players as u32) as u8;
        s.legal(&ru, &mut all);
        for a in all.as_slice() {
            if let Action::SetUp(x) = a {
                avail[set_index(&unpack(*x))] += 1;
            }
        }
        base.strategy(&ru, &s, &mut m, &mut p);
        for i in 0..m.n {
            if let Action::SetUp(x) = m.a[i] {
                chosen[set_index(&unpack(x))] += p[i] as f64;
            }
        }
    }
    let a: Vec<String> = avail.iter().map(|v| v.to_string()).collect();
    let c: Vec<String> = chosen.iter().map(|v| format!("{:.3}", v)).collect();
    format!("{{\"players\":{},\"deals\":{},\"avail\":[{}],\"chosen\":[{}]}}", players, deals, a.join(","), c.join(","))
}

/// Rows of the spot grid: the 13 ranks, then "pick up the pile".
pub const SPOT_ROWS: usize = NR + 1;
/// Columns: nothing to beat (empty pile, or only 3s on it), then the rank to beat.
pub const SPOT_COLS: usize = NR + 1;

/// What the solver does in play, for the web app's spot grid. Plays `games` games with
/// every seat on the table strategy and looks at each decision made from the hand.
/// Decisions are split by phase (0 = cards left in the deck, 1 = deck empty) and by what
/// the pile demands (column 0 = nothing to beat: an empty pile or only 3s, column 1 + r = rank r must be beaten; a 7
/// means "7 or lower"). For each row (a rank, or picking up) `avail` counts the decisions
/// in which that move was legal and `freq` adds up the probability the strategy gave it.
/// Forced pick-ups (no card could be played) are left out of the "pick up" row.
/// Both are flat arrays indexed [phase][column][row]; batches can be added together.
pub fn spot_batch(players: usize, games: usize, seed: u64, table: &'static Table) -> String {
    let ru = Rules::house(players);
    let base = TablePolicy { table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
    let mut rng = Rng::new(seed);
    let cells = 2 * SPOT_COLS * SPOT_ROWS;
    let mut freq = vec![0f64; cells];
    let mut avail = vec![0u32; cells];
    let mut m = Moves::new();
    let mut p = [0f32; 72];
    for _ in 0..games {
        let mut s = State::new(&ru, &mut rng);
        while !s.is_over() {
            let seat = s.turn as usize;
            base.strategy(&ru, &s, &mut m, &mut p);
            if s.stage == PLAY && s.zone(seat) == Zone::Hand {
                let phase = if s.deck_n > 0 { 0 } else { 1 };
                let col = (s.eff + 1) as usize;
                let at = |row: usize| (phase * SPOT_COLS + col) * SPOT_ROWS + row;
                for r in 0..NR {
                    if s.hand[seat][r] > 0 && s.can_play(&ru, r) {
                        avail[at(r)] += 1;
                    }
                }
                // picking up counts only when it was a choice: a card could have been played
                let choice = (0..NR).any(|r| s.hand[seat][r] > 0 && s.can_play(&ru, r));
                if s.pile_n > 0 && choice {
                    avail[at(NR)] += 1;
                }
                for i in 0..m.n {
                    match m.a[i] {
                        Action::Play { rank, .. } => freq[at(rank as usize)] += p[i] as f64,
                        Action::Pickup if choice => freq[at(NR)] += p[i] as f64,
                        _ => {}
                    }
                }
            }
            let a = if m.n == 1 { m.a[0] } else { m.a[rng.sample(&p[..m.n])] };
            s.apply(&ru, a, &mut rng);
        }
    }
    let f: Vec<String> = freq.iter().map(|v| format!("{:.3}", v)).collect();
    let a: Vec<String> = avail.iter().map(|v| v.to_string()).collect();
    format!("{{\"players\":{},\"games\":{},\"freq\":[{}],\"avail\":[{}]}}", players, games, f.join(","), a.join(","))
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
    fn faceup_batch_covers_every_set_and_tens_win_more() {
        let json = faceup_batch(2, 40, 11, table(2));
        let grab = |name: &str| -> Vec<u32> {
            let start = json.find(&format!("\"{}\":[", name)).unwrap() + name.len() + 4;
            let end = start + json[start..].find(']').unwrap();
            json[start..end].split(',').map(|v| v.parse().unwrap()).collect()
        };
        let (wins, draws) = (grab("wins"), grab("draws"));
        assert_eq!(wins.len(), N_SETS);
        assert_eq!(draws.len(), N_SETS);
        assert!(wins.iter().zip(&draws).all(|(w, d)| w + d <= 40));
        // sets are in order a <= b <= c: index 0 is 2-2-2; sets of 4/5/6 are the first
        // with a = 2 (rank index 2); sets with two 10s start where a = b = 8
        let mut idx = 0;
        let (mut low, mut tens) = ((0u32, 0u32), (0u32, 0u32));
        for a in 0..NR {
            for b in a..NR {
                for c in b..NR {
                    if (2..=4).contains(&a) && c <= 4 {
                        low = (low.0 + wins[idx], low.1 + 40);
                    }
                    if a == R10 || b == R10 || c == R10 {
                        tens = (tens.0 + wins[idx], tens.1 + 40);
                    }
                    idx += 1;
                }
            }
        }
        assert_eq!(idx, N_SETS);
        assert!(tens.0 as f64 / tens.1 as f64 > low.0 as f64 / low.1 as f64 + 0.1);
    }

    #[test]
    fn eval_hand_lists_every_split() {
        let mut six = [0u8; NR];
        for r in [R3, R3, R2, R10, 3, 9] {
            six[r] += 1;
        }
        let json = eval_hand(3, &six, 30, 4, table(3)).unwrap();
        // five ranks, one of them twice: 4 sets without a 3, 6 with one, 4 with both
        assert_eq!(json.matches("\"cards\":[").count(), 14);
        assert!(json.contains("\"grade\":0"));
        six[R3] += 3;
        assert!(eval_hand(3, &six, 30, 4, table(3)).is_err());
        assert!(eval_hand(3, &[0; NR], 30, 4, table(3)).is_err());
    }

    #[test]
    fn spot_batch_frequencies_are_consistent() {
        let json = spot_batch(2, 300, 3, table(2));
        let grab = |name: &str| -> Vec<f64> {
            let start = json.find(&format!("\"{}\":[", name)).unwrap() + name.len() + 4;
            let end = start + json[start..].find(']').unwrap();
            json[start..end].split(',').map(|v| v.parse().unwrap()).collect()
        };
        let (freq, avail) = (grab("freq"), grab("avail"));
        assert_eq!(freq.len(), 2 * SPOT_COLS * SPOT_ROWS);
        assert_eq!(avail.len(), freq.len());
        // a move is never chosen more often than it was available
        assert!(freq.iter().zip(&avail).all(|(f, a)| *f <= *a * 1.001 + 0.01));
        // an invisible 3 or a burning 10 is never the card to beat
        for phase in 0..2 {
            for r in [R3, R10] {
                let col = 1 + r;
                let from = (phase * SPOT_COLS + col) * SPOT_ROWS;
                assert!(avail[from..from + SPOT_ROWS].iter().all(|a| *a == 0.0));
            }
        }
        // on a 9 with cards left to draw, a playable 9 is used far more often than a playable 10
        let at = |col: usize, row: usize| col * SPOT_ROWS + row;
        let nine = freq[at(1 + 7, 7)] / avail[at(1 + 7, 7)];
        let ten = freq[at(1 + 7, R10)] / avail[at(1 + 7, R10)];
        assert!(nine > ten);
    }

    #[test]
    fn choice_batch_picks_one_set_per_deal() {
        let json = choice_batch(2, 2000, 8, table(2));
        let grab = |name: &str| -> Vec<f64> {
            let start = json.find(&format!("\"{}\":[", name)).unwrap() + name.len() + 4;
            let end = start + json[start..].find(']').unwrap();
            json[start..end].split(',').map(|v| v.parse().unwrap()).collect()
        };
        let (avail, chosen) = (grab("avail"), grab("chosen"));
        assert_eq!(avail.len(), N_SETS);
        // exactly one set is chosen in every deal
        assert!((chosen.iter().sum::<f64>() - 2000.0).abs() < 1.0);
        assert!(chosen.iter().zip(&avail).all(|(c, a)| *c <= *a * 1.001 + 0.01));
        // three 4s (index of a = b = c = 2) are almost never the choice when something else is possible
        let mut k = 0;
        let mut low = 0;
        for a in 0..NR {
            for b in a..NR {
                for c in b..NR {
                    if (a, b, c) == (2, 3, 4) {
                        low = k;
                    }
                    k += 1;
                }
            }
        }
        assert!(avail[low] > 0.0 && chosen[low] / avail[low] < 0.2);
    }

    #[test]
    fn think_probabilities_cover_the_legal_moves() {
        let mut g = Game::new(2, 11, table(2));
        let mut rng = Rng::new(5);
        let mut decisions = 0;
        while !g.s.is_over() && decisions < 300 {
            let json = g.think().unwrap();
            let mut legal = Moves::new();
            g.s.legal(&g.ru, &mut legal);
            assert_eq!(json.matches("\"i\":").count(), legal.n);
            // the played probabilities add up to one
            let total: f64 = json.split("\"p\":").skip(1).map(|t| t[..t.find('}').unwrap()].parse::<f64>().unwrap()).sum();
            assert!((total - 1.0).abs() < 0.01, "{}", json);
            assert!(json.contains("\"sees\":["));
            let a = legal.a[rng.below(legal.n as u32) as usize];
            g.apply_action(a);
            decisions += 1;
        }
        assert!(decisions > 20);
    }

    #[test]
    fn look_ahead_still_tells_moves_apart_near_the_action_limit() {
        let mut g = Game::new(2, 4, table(2));
        // the face-up choice, with the game's action count pushed to just under the limit
        g.s.ply = g.ru.max_plies - 2;
        let json = g.evaluate(g.s.turn as usize, 60).unwrap();
        let wins: Vec<f64> = json.split("\"win\":").skip(1).map(|t| t[..t.find(',').unwrap()].parse().unwrap()).collect();
        assert!(wins.len() > 3);
        let (lo, hi) = wins.iter().fold((100.0f64, 0.0f64), |(l, h), w| (l.min(*w), h.max(*w)));
        assert!(hi - lo > 3.0, "all moves scored alike: {:?}", wins);
        // the real game keeps its own count
        assert_eq!(g.s.ply, g.ru.max_plies - 2);
    }
}
