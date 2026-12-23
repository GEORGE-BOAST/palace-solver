//! Browser bindings for the Palace engine and solver.
//!
//! `api` is plain Rust (tested natively with `cargo test`). The `extern "C"` functions
//! at the bottom are a thin layer over it for `wasm32-unknown-unknown`: numbers in, JSON
//! text out through a shared output buffer. No wasm-bindgen, no dependencies.
//!
//! Hidden information: `Game::view(seat)` only ever contains what that seat may know.
//! Pass `seat = -1` (watch mode) to see everything.

pub mod api;

use api::*;
use std::cell::RefCell;

struct Ctx {
    tables: [Option<&'static palace::table::Table>; 5],
    games: Vec<Option<Game>>,
    out: Vec<u8>,
}

thread_local! {
    static CTX: RefCell<Ctx> = RefCell::new(Ctx { tables: [None; 5], games: Vec::new(), out: Vec::new() });
}

fn emit(c: &mut Ctx, s: String) -> u32 {
    c.out = s.into_bytes();
    c.out.len() as u32
}

fn err(c: &mut Ctx, msg: &str) -> u32 {
    emit(c, format!("{{\"error\":\"{}\"}}", msg))
}

/// Allocate `n` bytes inside the module (for passing a strategy table in).
#[no_mangle]
pub extern "C" fn pal_alloc(n: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` must come from `pal_alloc(n)` with the same `n`.
#[no_mangle]
pub unsafe extern "C" fn pal_free(p: *mut u8, n: usize) {
    drop(Vec::from_raw_parts(p, 0, n.max(1)));
}

/// Pointer to the text produced by the last call that returned a length.
#[no_mangle]
pub extern "C" fn pal_out_ptr() -> *const u8 {
    CTX.with(|c| c.borrow().out.as_ptr())
}

/// Load a strategy table (the bytes of `blueprint-Np.bin`) for games with `players`
/// players. Returns the number of decision points loaded, or 0 if the bytes are not a table.
///
/// # Safety
/// `p..p+len` must be readable.
#[no_mangle]
pub unsafe extern "C" fn pal_load_table(players: u32, p: *const u8, len: usize) -> u32 {
    if !(2..=4).contains(&players) {
        return 0;
    }
    let bytes = std::slice::from_raw_parts(p, len);
    match table_from_bytes(bytes) {
        Ok(t) => {
            let n = t.len() as u32;
            // tables live for the life of the page; a reload leaks the old one (rare)
            let t: &'static palace::table::Table = Box::leak(Box::new(t));
            CTX.with(|c| c.borrow_mut().tables[players as usize] = Some(t));
            n
        }
        Err(_) => 0,
    }
}

/// Start a game under the house rules. Returns a game handle (0 on bad input).
#[no_mangle]
pub extern "C" fn pal_new_game(players: u32, seed_lo: u32, seed_hi: u32) -> u32 {
    if !(2..=4).contains(&players) {
        return 0;
    }
    CTX.with(|c| {
        let mut c = c.borrow_mut();
        let table = match c.tables[players as usize] {
            Some(t) => t,
            None => {
                // no table loaded: an empty one makes the table player fall back to the casual heuristic
                let t: &'static palace::table::Table = Box::leak(Box::new(palace::table::Table::new()));
                c.tables[players as usize] = Some(t);
                t
            }
        };
        let g = Game::new(players as usize, ((seed_hi as u64) << 32) | seed_lo as u64, table);
        match c.games.iter().position(|g| g.is_none()) {
            Some(i) => {
                c.games[i] = Some(g);
                i as u32 + 1
            }
            None => {
                c.games.push(Some(g));
                c.games.len() as u32
            }
        }
    })
}

#[no_mangle]
pub extern "C" fn pal_free_game(h: u32) {
    CTX.with(|c| {
        let mut c = c.borrow_mut();
        if h >= 1 && (h as usize) <= c.games.len() {
            c.games[h as usize - 1] = None;
        }
    })
}

fn with_game(h: u32, f: impl FnOnce(&mut Game) -> Result<String, &'static str>) -> u32 {
    CTX.with(|c| {
        let mut c = c.borrow_mut();
        let r = match c.games.get_mut((h as usize).wrapping_sub(1)).and_then(|g| g.as_mut()) {
            Some(g) => f(g),
            None => Err("no such game"),
        };
        match r {
            Ok(s) => emit(&mut c, s),
            Err(e) => err(&mut c, e),
        }
    })
}

/// What `seat` can see (JSON). `seat = -1` shows everything (watch mode).
#[no_mangle]
pub extern "C" fn pal_view(h: u32, seat: i32) -> u32 {
    with_game(h, |g| g.view(seat))
}

/// Apply legal move number `index` (as listed in the view's `moves`). Returns the event (JSON).
#[no_mangle]
pub extern "C" fn pal_apply(h: u32, index: u32) -> u32 {
    with_game(h, |g| g.apply_index(index as usize))
}

/// Let a built-in player move for whoever is to act. `policy`: 0 solver table,
/// 1 solver with rollout search (`samples` rollouts per move), 2 casual heuristic,
/// 3 lowest card, 4 random. Returns the event (JSON).
#[no_mangle]
pub extern "C" fn pal_step(h: u32, policy: u32, samples: u32) -> u32 {
    with_game(h, |g| g.step(policy, samples as usize))
}

/// Estimate the win chance of every legal move for `seat`, which must be the seat to act.
#[no_mangle]
pub extern "C" fn pal_evaluate(h: u32, seat: u32, samples: u32) -> u32 {
    with_game(h, |g| g.evaluate(seat as usize, samples as usize))
}

/// How the table strategy sees the position of the seat to act: the facts it looks at
/// and its probability for every legal move (see `api::Game::think`).
#[no_mangle]
pub extern "C" fn pal_think(h: u32) -> u32 {
    with_game(h, |g| g.think())
}

fn table_for(c: &Ctx, players: u32) -> Option<&'static palace::table::Table> {
    if (2..=4).contains(&players) {
        c.tables[players as usize]
    } else {
        None
    }
}

/// Wins and draws of every face-up set over `games` games each (see `api::faceup_batch`).
/// Slow for large `games`: call it in small batches and add the results up.
#[no_mangle]
pub extern "C" fn pal_faceup_batch(players: u32, games: u32, seed_lo: u32, seed_hi: u32) -> u32 {
    CTX.with(|c| {
        let mut c = c.borrow_mut();
        match table_for(&c, players) {
            Some(t) => {
                let s = faceup_batch(players as usize, games.min(10_000) as usize, ((seed_hi as u64) << 32) | seed_lo as u64, t);
                emit(&mut c, s)
            }
            None => err(&mut c, "strategy table not loaded"),
        }
    })
}

/// Win chance of every way to split six given cards into face-up and hand. `cards` packs
/// the six ranks (0 = 2 ... 12 = ace), four bits each.
#[no_mangle]
pub extern "C" fn pal_eval_hand(players: u32, cards: u32, samples: u32, seed_lo: u32, seed_hi: u32) -> u32 {
    CTX.with(|c| {
        let mut c = c.borrow_mut();
        let Some(t) = table_for(&c, players) else {
            return err(&mut c, "strategy table not loaded");
        };
        let mut six = [0u8; palace::engine::NR];
        for k in 0..6 {
            let r = ((cards >> (4 * k)) & 15) as usize;
            if r >= palace::engine::NR {
                return err(&mut c, "no such rank");
            }
            six[r] += 1;
        }
        match eval_hand(players as usize, &six, samples as usize, ((seed_hi as u64) << 32) | seed_lo as u64, t) {
            Ok(s) => emit(&mut c, s),
            Err(e) => err(&mut c, e),
        }
    })
}

/// What the solver plays in each in-game spot, over `games` self-play games
/// (see `api::spot_batch`). Call it in batches and add the results up.
#[no_mangle]
pub extern "C" fn pal_spot_batch(players: u32, games: u32, seed_lo: u32, seed_hi: u32) -> u32 {
    CTX.with(|c| {
        let mut c = c.borrow_mut();
        match table_for(&c, players) {
            Some(t) => {
                let s = spot_batch(players as usize, games.min(100_000) as usize, ((seed_hi as u64) << 32) | seed_lo as u64, t);
                emit(&mut c, s)
            }
            None => err(&mut c, "strategy table not loaded"),
        }
    })
}

/// Which face-up set the solver's strategy chooses, over `deals` random deals
/// (see `api::choice_batch`).
#[no_mangle]
pub extern "C" fn pal_choice_batch(players: u32, deals: u32, seed_lo: u32, seed_hi: u32) -> u32 {
    CTX.with(|c| {
        let mut c = c.borrow_mut();
        match table_for(&c, players) {
            Some(t) => {
                let s = choice_batch(players as usize, deals.min(1_000_000) as usize, ((seed_hi as u64) << 32) | seed_lo as u64, t);
                emit(&mut c, s)
            }
            None => err(&mut c, "strategy table not loaded"),
        }
    })
}
