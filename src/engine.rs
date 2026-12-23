//! Palace (Shithead) game engine.
//!
//! Cards are tracked by rank only (suits never matter). Rank index 0..12 is 2..Ace.
//! Hidden cards that nobody has seen (the draw deck and every face-down card) are
//! kept as one exchangeable `pool`: drawing from the deck or flipping a face-down card
//! is a uniform draw from that pool. This is exactly equivalent to shuffling up front,
//! and it makes exact enumeration and re-sampling of hidden information easy.

pub const NR: usize = 13;
pub const MAXP: usize = 4;
pub const R2: usize = 0;
pub const R3: usize = 1;
pub const R7: usize = 5;
pub const R10: usize = 8;
pub const RA: usize = 12;

pub fn rank_name(r: usize) -> &'static str {
    ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"][r]
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rules {
    pub n_players: usize,
    pub hand_size: u8,
    pub n_up: u8,
    pub n_down: u8,
    /// copies of each rank in the deck
    pub deck: [u8; NR],
    /// 2 can be played on anything and anything can be played on it
    pub reset2: bool,
    /// 3 can be played on anything and is invisible (next player must beat the card under it)
    pub invis3: bool,
    /// 10 can be played on anything, burns the pile, same player goes again
    pub burn10: bool,
    /// after a 7 the next player must play 7 or lower (or a special)
    pub seven_low: bool,
    /// four of a rank on top of the pile burn it, the player completing it goes again
    pub four_burn: bool,
    /// a player may take the pile even when holding a legal play
    pub voluntary_pickup: bool,
    /// before play each player chooses which of their dealt cards go face-up
    pub swap: bool,
    /// face-up cards matching the rank of the last hand card(s) may be played with them
    pub last_up_with_hand: bool,
    /// game is declared a draw after this many actions
    pub max_plies: u16,
    pub random_start: bool,
    /// maintain per-player observation hashes (needed only by the exact small-game solver)
    pub track_obs: bool,
}

impl Rules {
    /// The user's house rules, full 52-card deck.
    pub fn house(n_players: usize) -> Rules {
        Rules {
            n_players,
            hand_size: 3,
            n_up: 3,
            n_down: 3,
            deck: [4; NR],
            reset2: true,
            invis3: true,
            burn10: true,
            seven_low: true,
            four_burn: true,
            voluntary_pickup: true,
            swap: true,
            last_up_with_hand: true,
            max_plies: 400,
            random_start: true,
            track_obs: false,
        }
    }

    /// A miniature two-player Palace small enough to solve and check exactly:
    /// 8 cards (two each of 2, 5, 10, A), one face-down, one face-up, two in hand,
    /// no draw deck, declared a draw after 16 actions.
    pub fn tiny() -> Rules {
        let mut deck = [0u8; NR];
        for r in [R2, 3, R10, RA] {
            deck[r] = 2;
        }
        Rules {
            n_players: 2,
            hand_size: 2,
            n_up: 1,
            n_down: 1,
            deck,
            max_plies: 16,
            random_start: false,
            track_obs: true,
            ..Rules::house(2)
        }
    }

    pub fn deck_total(&self) -> u32 {
        self.deck.iter().map(|&c| c as u32).sum()
    }
    pub fn is_special(&self, r: usize) -> bool {
        (self.reset2 && r == R2) || (self.invis3 && r == R3) || (self.burn10 && r == R10)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Action {
    /// Setup: packed counts (4 bits per rank) of the cards to place face-up.
    SetUp(u64),
    /// Play `n` cards of `rank` from the hand plus `up` cards of that rank from the face-up row.
    Play { rank: u8, n: u8, up: u8 },
    /// Take the whole pile into the hand.
    Pickup,
    /// Face-up row, nothing playable: take the pile plus one face-up card of this rank.
    PickupTake(u8),
    /// Flip a face-down card blind.
    Flip,
}

pub fn pack(c: &[u8; NR]) -> u64 {
    let mut x = 0u64;
    for r in 0..NR {
        x |= (c[r] as u64) << (4 * r);
    }
    x
}
pub fn unpack(x: u64) -> [u8; NR] {
    let mut c = [0u8; NR];
    for r in 0..NR {
        c[r] = ((x >> (4 * r)) & 15) as u8;
    }
    c
}

pub fn cards_str(c: &[u8; NR]) -> String {
    let mut v = Vec::new();
    for r in 0..NR {
        for _ in 0..c[r] {
            v.push(rank_name(r));
        }
    }
    if v.is_empty() {
        "-".to_string()
    } else {
        v.join(" ")
    }
}

impl Action {
    pub fn describe(&self) -> String {
        match *self {
            Action::SetUp(x) => format!("put face-up: {}", cards_str(&unpack(x))),
            Action::Play { rank, n, up } => {
                let r = rank_name(rank as usize);
                if up == 0 {
                    format!("play {}x {}", n, r)
                } else if n == 0 {
                    format!("play {}x {} (face-up)", up, r)
                } else {
                    format!("play {}x {} from hand + {}x face-up", n, r, up)
                }
            }
            Action::Pickup => "pick up the pile".to_string(),
            Action::PickupTake(r) => format!("pick up the pile and take face-up {}", rank_name(r as usize)),
            Action::Flip => "flip a face-down card".to_string(),
        }
    }
}

/// Small fixed-capacity action list (no heap allocation in hot loops).
#[derive(Clone)]
pub struct Moves {
    pub n: usize,
    pub a: [Action; 72],
}
impl Moves {
    pub fn new() -> Moves {
        Moves { n: 0, a: [Action::Flip; 72] }
    }
    #[inline]
    pub fn push(&mut self, a: Action) {
        self.a[self.n] = a;
        self.n += 1;
    }
    pub fn clear(&mut self) {
        self.n = 0;
    }
    pub fn as_slice(&self) -> &[Action] {
        &self.a[..self.n]
    }
    pub fn contains(&self, a: Action) -> bool {
        self.as_slice().contains(&a)
    }
    pub fn push_unique(&mut self, a: Action) -> bool {
        if self.contains(a) {
            false
        } else {
            self.push(a);
            true
        }
    }
}

/// Source of chance outcomes.
pub trait Chance {
    /// pick a rank with probability proportional to its count
    fn pick(&mut self, w: &[u8; NR]) -> usize;
    fn pick_uniform(&mut self, n: usize) -> usize;
}

/// xoshiro256++
#[derive(Clone)]
pub struct Rng {
    s: [u64; 4],
}
impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut s = [0u64; 4];
        for i in 0..4 {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            s[i] = x ^ (x >> 31);
        }
        Rng { s }
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let r = self.s[0].wrapping_add(self.s[3]).rotate_left(23).wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }
    #[inline]
    pub fn below(&mut self, n: u32) -> u32 {
        (((self.next_u64() >> 32) * n as u64) >> 32) as u32
    }
    #[inline]
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// sample an index from a probability vector
    pub fn sample(&mut self, p: &[f32]) -> usize {
        let x = self.f32();
        let mut acc = 0.0;
        for (i, &q) in p.iter().enumerate() {
            acc += q;
            if x < acc {
                return i;
            }
        }
        // numerical slack: last index with positive probability
        (0..p.len()).rev().find(|&i| p[i] > 0.0).unwrap_or(p.len() - 1)
    }
}
impl Chance for Rng {
    #[inline]
    fn pick(&mut self, w: &[u8; NR]) -> usize {
        let total: u32 = w.iter().map(|&c| c as u32).sum();
        debug_assert!(total > 0);
        let mut x = self.below(total);
        for r in 0..NR {
            let c = w[r] as u32;
            if x < c {
                return r;
            }
            x -= c;
        }
        unreachable!()
    }
    #[inline]
    fn pick_uniform(&mut self, n: usize) -> usize {
        self.below(n as u32) as usize
    }
}

pub const SETUP: u8 = 0;
pub const PLAY: u8 = 1;
pub const OVER: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Zone {
    Hand,
    Up,
    Down,
    Out,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct State {
    pub hand: [[u8; NR]; MAXP],
    pub up: [[u8; NR]; MAXP],
    /// cards in a hand that every player has seen (picked up from the pile or the face-up row)
    pub known: [[u8; NR]; MAXP],
    pub hand_n: [u8; MAXP],
    pub up_n: [u8; MAXP],
    pub down_n: [u8; MAXP],
    /// cards nobody has seen: the draw deck plus all face-down cards
    pub pool: [u8; NR],
    pub deck_n: u8,
    pub pile: [u8; NR],
    pub pile_n: u8,
    /// literal top rank of the pile (-1 if empty) and how many of it are stacked on top
    pub top: i8,
    pub run: u8,
    /// rank that must be beaten: top card ignoring invisible 3s (-1 = anything goes)
    pub eff: i8,
    pub burned: [u8; NR],
    pub turn: u8,
    pub stage: u8,
    /// winner index, or -1 (none yet / draw by move cap)
    pub winner: i8,
    pub ply: u16,
    pub obs: [u64; MAXP],
}

#[inline]
fn mix(h: u64, x: u64) -> u64 {
    let mut z = (h ^ x).wrapping_mul(0x9E3779B97F4A7C15);
    z ^= z >> 29;
    z = z.wrapping_mul(0xBF58476D1CE4E5B9);
    z ^ (z >> 32)
}

impl State {
    pub fn new<C: Chance>(ru: &Rules, ch: &mut C) -> State {
        let mut s = State {
            hand: [[0; NR]; MAXP],
            up: [[0; NR]; MAXP],
            known: [[0; NR]; MAXP],
            hand_n: [0; MAXP],
            up_n: [0; MAXP],
            down_n: [0; MAXP],
            pool: ru.deck,
            deck_n: 0,
            pile: [0; NR],
            pile_n: 0,
            top: -1,
            run: 0,
            eff: -1,
            burned: [0; NR],
            turn: 0,
            stage: SETUP,
            winner: -1,
            ply: 0,
            obs: [0; MAXP],
        };
        let n = ru.n_players;
        let per = ru.hand_size + ru.n_up + ru.n_down;
        assert!(per as u32 * n as u32 <= ru.deck_total(), "not enough cards");
        s.deck_n = (ru.deck_total() - per as u32 * n as u32) as u8;
        for p in 0..n {
            let to_hand = if ru.swap { ru.hand_size + ru.n_up } else { ru.hand_size };
            for _ in 0..to_hand {
                let r = ch.pick(&s.pool);
                s.pool[r] -= 1;
                s.hand[p][r] += 1;
                s.hand_n[p] += 1;
            }
            if !ru.swap {
                for _ in 0..ru.n_up {
                    let r = ch.pick(&s.pool);
                    s.pool[r] -= 1;
                    s.up[p][r] += 1;
                    s.up_n[p] += 1;
                }
            }
            s.down_n[p] = ru.n_down;
        }
        if ru.track_obs {
            for p in 0..n {
                s.obs[p] = mix(p as u64 + 1, pack(&s.hand[p]));
            }
        }
        if !ru.swap || ru.n_up == 0 {
            s.begin_play(ru, ch);
        }
        s
    }

    fn begin_play<C: Chance>(&mut self, ru: &Rules, ch: &mut C) {
        self.stage = PLAY;
        self.turn = if ru.random_start { ch.pick_uniform(ru.n_players) as u8 } else { 0 };
        if ru.track_obs {
            for p in 0..ru.n_players {
                let mut h = self.obs[p];
                for q in 0..ru.n_players {
                    h = mix(h, pack(&self.up[q]));
                }
                self.obs[p] = mix(h, self.turn as u64);
            }
        }
    }

    #[inline]
    pub fn is_over(&self) -> bool {
        self.stage == OVER
    }

    #[inline]
    pub fn zone(&self, p: usize) -> Zone {
        if self.hand_n[p] > 0 {
            Zone::Hand
        } else if self.up_n[p] > 0 {
            Zone::Up
        } else if self.down_n[p] > 0 {
            Zone::Down
        } else {
            Zone::Out
        }
    }

    /// May a card of rank `r` be played on the current pile?
    #[inline]
    pub fn can_play(&self, ru: &Rules, r: usize) -> bool {
        if self.eff < 0 || ru.is_special(r) {
            return true;
        }
        let e = self.eff as usize;
        if ru.seven_low && e == R7 {
            r <= R7
        } else {
            r >= e
        }
    }

    /// Utility for player p at the end: +1 win, 0 draw, losers share -1.
    pub fn utility(&self, ru: &Rules, p: usize) -> f32 {
        if self.winner < 0 {
            0.0
        } else if self.winner as usize == p {
            1.0
        } else {
            -1.0 / (ru.n_players as f32 - 1.0)
        }
    }

    pub fn legal(&self, ru: &Rules, out: &mut Moves) {
        out.clear();
        if self.stage == OVER {
            return;
        }
        let p = self.turn as usize;
        if self.stage == SETUP {
            let mut cur = [0u8; NR];
            gen_subsets(&self.hand[p], 0, ru.n_up, &mut cur, out);
            return;
        }
        match self.zone(p) {
            Zone::Hand => {
                let h = &self.hand[p];
                for r in 0..NR {
                    if h[r] > 0 && self.can_play(ru, r) {
                        for n in 1..=h[r] {
                            out.push(Action::Play { rank: r as u8, n, up: 0 });
                        }
                        if ru.last_up_with_hand && self.deck_n == 0 && h[r] == self.hand_n[p] {
                            for u in 1..=self.up[p][r] {
                                out.push(Action::Play { rank: r as u8, n: h[r], up: u });
                            }
                        }
                    }
                }
                if self.pile_n > 0 && (ru.voluntary_pickup || out.n == 0) {
                    out.push(Action::Pickup);
                }
            }
            Zone::Up => {
                let u = &self.up[p];
                for r in 0..NR {
                    if u[r] > 0 && self.can_play(ru, r) {
                        for n in 1..=u[r] {
                            out.push(Action::Play { rank: r as u8, n: 0, up: n });
                        }
                    }
                }
                if out.n == 0 {
                    for r in 0..NR {
                        if u[r] > 0 {
                            out.push(Action::PickupTake(r as u8));
                        }
                    }
                }
            }
            Zone::Down => out.push(Action::Flip),
            Zone::Out => {}
        }
    }

    fn take_pile(&mut self, p: usize) {
        for r in 0..NR {
            self.hand[p][r] += self.pile[r];
            self.known[p][r] += self.pile[r];
        }
        self.hand_n[p] += self.pile_n;
        self.pile = [0; NR];
        self.pile_n = 0;
        self.top = -1;
        self.run = 0;
        self.eff = -1;
    }

    /// Put `cnt` cards of rank r on the pile; returns true if the pile burned.
    fn put(&mut self, ru: &Rules, r: usize, cnt: u8) -> bool {
        self.pile[r] += cnt;
        self.pile_n += cnt;
        if self.top == r as i8 {
            self.run += cnt;
        } else {
            self.top = r as i8;
            self.run = cnt;
        }
        if !(ru.invis3 && r == R3) {
            self.eff = r as i8;
        }
        if (ru.burn10 && r == R10) || (ru.four_burn && self.run >= 4) {
            for q in 0..NR {
                self.burned[q] += self.pile[q];
            }
            self.pile = [0; NR];
            self.pile_n = 0;
            self.top = -1;
            self.run = 0;
            self.eff = -1;
            true
        } else {
            false
        }
    }

    fn next_turn(&mut self, ru: &Rules) {
        self.turn = ((self.turn as usize + 1) % ru.n_players) as u8;
    }

    fn after_play(&mut self, ru: &Rules, p: usize, burned: bool) {
        if self.hand_n[p] == 0 && self.up_n[p] == 0 && self.down_n[p] == 0 {
            self.stage = OVER;
            self.winner = p as i8;
        } else if !burned {
            self.next_turn(ru);
        }
    }

    fn note_public(&mut self, ru: &Rules, code: u64) {
        if ru.track_obs {
            for q in 0..ru.n_players {
                self.obs[q] = mix(self.obs[q], code);
            }
        }
    }

    /// Apply an action for the player to move. The action must be legal.
    pub fn apply<C: Chance>(&mut self, ru: &Rules, a: Action, ch: &mut C) {
        debug_assert!(self.stage != OVER);
        let p = self.turn as usize;
        self.ply += 1;
        match a {
            Action::SetUp(x) => {
                let c = unpack(x);
                for r in 0..NR {
                    debug_assert!(self.hand[p][r] >= c[r]);
                    self.hand[p][r] -= c[r];
                    self.up[p][r] += c[r];
                    self.hand_n[p] -= c[r];
                    self.up_n[p] += c[r];
                }
                if ru.track_obs {
                    self.obs[p] = mix(self.obs[p], x ^ 0x5E70);
                }
                if p + 1 == ru.n_players {
                    self.begin_play(ru, ch);
                } else {
                    self.turn += 1;
                }
                return;
            }
            Action::Play { rank, n, up } => {
                let r = rank as usize;
                debug_assert!(self.can_play(ru, r));
                debug_assert!(self.hand[p][r] >= n && self.up[p][r] >= up);
                self.hand[p][r] -= n;
                self.hand_n[p] -= n;
                self.known[p][r] = self.known[p][r].saturating_sub(n);
                self.up[p][r] -= up;
                self.up_n[p] -= up;
                self.note_public(ru, 0x1000 + ((p as u64) << 16) + ((r as u64) << 8) + ((n as u64) << 4) + up as u64);
                let burned = self.put(ru, r, n + up);
                // draw back up to the hand size
                let mut drawn = [0u8; NR];
                while self.hand_n[p] < ru.hand_size && self.deck_n > 0 {
                    let d = ch.pick(&self.pool);
                    self.pool[d] -= 1;
                    self.deck_n -= 1;
                    self.hand[p][d] += 1;
                    self.hand_n[p] += 1;
                    drawn[d] += 1;
                }
                if ru.track_obs {
                    self.obs[p] = mix(self.obs[p], pack(&drawn) ^ 0xD4A3);
                }
                self.after_play(ru, p, burned);
            }
            Action::Pickup => {
                debug_assert!(self.pile_n > 0);
                self.note_public(ru, 0x2000 + p as u64);
                self.take_pile(p);
                self.next_turn(ru);
            }
            Action::PickupTake(rank) => {
                let r = rank as usize;
                self.note_public(ru, 0x3000 + ((p as u64) << 8) + r as u64);
                self.up[p][r] -= 1;
                self.up_n[p] -= 1;
                self.hand[p][r] += 1;
                self.hand_n[p] += 1;
                self.known[p][r] += 1;
                self.take_pile(p);
                self.next_turn(ru);
            }
            Action::Flip => {
                let r = ch.pick(&self.pool);
                self.pool[r] -= 1;
                self.down_n[p] -= 1;
                self.note_public(ru, 0x4000 + ((p as u64) << 8) + r as u64);
                if self.can_play(ru, r) {
                    let burned = self.put(ru, r, 1);
                    self.after_play(ru, p, burned);
                } else {
                    self.hand[p][r] += 1;
                    self.hand_n[p] += 1;
                    self.known[p][r] += 1;
                    self.take_pile(p);
                    self.next_turn(ru);
                }
            }
        }
        if self.stage != OVER && self.ply >= ru.max_plies {
            self.stage = OVER;
            self.winner = -1;
        }
    }

    /// Re-sample everything `observer` cannot know: the unseen parts of the other players'
    /// hands are redrawn from all cards the observer has not seen. (Deck and face-down
    /// cards are already lazily random.) Uniform over holdings consistent with what was seen.
    pub fn determinize(&self, ru: &Rules, observer: usize, rng: &mut Rng) -> State {
        let mut s = self.clone();
        let mut unseen = s.pool;
        let mut need = [0u8; MAXP];
        for q in 0..ru.n_players {
            if q == observer {
                continue;
            }
            for r in 0..NR {
                let hid = s.hand[q][r] - s.known[q][r];
                unseen[r] += hid;
                need[q] += hid;
                s.hand[q][r] = s.known[q][r];
            }
        }
        for q in 0..ru.n_players {
            for _ in 0..need[q] {
                let r = rng.pick(&unseen);
                unseen[r] -= 1;
                s.hand[q][r] += 1;
            }
        }
        s.pool = unseen;
        s
    }

    /// Like `determinize`, but for a player who does not count cards: they only use what
    /// is on the table right now (their own hand and everyone's face-up cards). Cards
    /// already played, burned, or seen being picked up by an opponent are forgotten, so
    /// the opponents' hands are redrawn from a full deck minus the visible cards. The
    /// result is only used for simulated play-outs (it does not conserve cards).
    pub fn determinize_forgetful(&self, ru: &Rules, observer: usize, rng: &mut Rng) -> State {
        let mut s = self.clone();
        let mut unseen = ru.deck;
        for r in 0..NR {
            unseen[r] -= s.hand[observer][r].min(unseen[r]);
            for q in 0..ru.n_players {
                unseen[r] -= s.up[q][r].min(unseen[r]);
            }
        }
        for q in 0..ru.n_players {
            if q == observer {
                continue;
            }
            s.hand[q] = [0; NR];
            s.known[q] = [0; NR];
            for _ in 0..s.hand_n[q] {
                let r = rng.pick(&unseen);
                unseen[r] -= 1;
                s.hand[q][r] += 1;
            }
        }
        s.pool = unseen;
        s
    }

    /// Internal consistency check used by tests.
    pub fn check(&self, ru: &Rules) {
        let n = ru.n_players;
        for r in 0..NR {
            let mut t = self.pool[r] + self.pile[r] + self.burned[r];
            for p in 0..n {
                t += self.hand[p][r] + self.up[p][r];
                assert!(self.known[p][r] <= self.hand[p][r]);
            }
            assert_eq!(t, ru.deck[r], "rank {} not conserved", r);
        }
        let pool_n: u32 = self.pool.iter().map(|&c| c as u32).sum();
        let down: u32 = (0..n).map(|p| self.down_n[p] as u32).sum();
        assert_eq!(pool_n, self.deck_n as u32 + down);
        for p in 0..n {
            assert_eq!(self.hand_n[p] as u32, self.hand[p].iter().map(|&c| c as u32).sum::<u32>());
            assert_eq!(self.up_n[p] as u32, self.up[p].iter().map(|&c| c as u32).sum::<u32>());
            if self.stage == PLAY && self.deck_n > 0 {
                assert!(self.hand_n[p] >= ru.hand_size, "hand below size while deck remains");
            }
        }
        let pile_n: u32 = self.pile.iter().map(|&c| c as u32).sum();
        assert_eq!(pile_n, self.pile_n as u32);
        if self.pile_n == 0 {
            assert!(self.top < 0 && self.eff < 0);
        }
    }
}

fn gen_subsets(h: &[u8; NR], r: usize, left: u8, cur: &mut [u8; NR], out: &mut Moves) {
    if left == 0 {
        out.push(Action::SetUp(pack(cur)));
        return;
    }
    if r == NR {
        return;
    }
    let rest: u8 = h[r..].iter().sum();
    if rest < left {
        return;
    }
    for k in (0..=h[r].min(left)).rev() {
        cur[r] = k;
        gen_subsets(h, r + 1, left - k, cur, out);
    }
    cur[r] = 0;
}
