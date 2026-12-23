//! Shared regret / average-strategy table.
use crate::abs::Abstraction;
use crate::engine::*;
use crate::policy::{heuristic_action, Policy};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{Read, Write};
use std::sync::RwLock;

#[derive(Default)]
pub struct IdHasher(u64);
impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _b: &[u8]) {
        unreachable!()
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
}
type Map = HashMap<u64, Box<[f32]>, BuildHasherDefault<IdHasher>>;

const SHARD_BITS: u32 = 10;

/// key -> [regrets (n) | average-strategy sums (n) | optional extra blocks of n]
pub struct Table {
    shards: Vec<RwLock<Map>>,
    /// number of n-sized blocks per node (2, or 4 for the value-table trainer)
    pub blocks: usize,
}

pub fn regret_match(r: &[f32], out: &mut [f32]) {
    let mut sum = 0.0;
    for &x in r {
        if x > 0.0 {
            sum += x;
        }
    }
    if sum > 0.0 {
        for (o, &x) in out.iter_mut().zip(r) {
            *o = if x > 0.0 { x / sum } else { 0.0 };
        }
    } else {
        let u = 1.0 / r.len() as f32;
        for o in out.iter_mut() {
            *o = u;
        }
    }
}

impl Table {
    pub fn new() -> Table {
        Table::with_blocks(2)
    }
    pub fn with_blocks(blocks: usize) -> Table {
        Table { shards: (0..1 << SHARD_BITS).map(|_| RwLock::new(Map::default())).collect(), blocks }
    }
    #[inline]
    fn shard(&self, key: u64) -> &RwLock<Map> {
        &self.shards[(key >> (64 - SHARD_BITS)) as usize]
    }
    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.read().unwrap().len()).sum()
    }
    /// Current (regret-matching) strategy. Returns false if the node does not exist yet.
    #[inline]
    pub fn current(&self, key: u64, out: &mut [f32]) -> bool {
        let g = self.shard(key).read().unwrap();
        match g.get(&key) {
            Some(v) => {
                let n = out.len();
                regret_match(&v[..n], out);
                true
            }
            None => false,
        }
    }
    /// Average strategy. Returns false if the node is missing or has no weight.
    pub fn average(&self, key: u64, out: &mut [f32]) -> bool {
        let g = self.shard(key).read().unwrap();
        match g.get(&key) {
            Some(v) => {
                let n = out.len();
                if v.len() != self.blocks * n {
                    return false;
                }
                let sum: f32 = v[n..2 * n].iter().sum();
                if sum <= 0.0 {
                    return false;
                }
                for i in 0..n {
                    out[i] = v[n + i] / sum;
                }
                true
            }
            None => false,
        }
    }
    /// Mutate a node (created with `init` regrets if absent).
    #[inline]
    pub fn update<F: FnOnce(&mut [f32]), I: FnOnce(&mut [f32])>(&self, key: u64, n: usize, init: I, f: F) {
        let mut g = self.shard(key).write().unwrap();
        let v = g.entry(key).or_insert_with(|| {
            let mut b = vec![0f32; self.blocks * n].into_boxed_slice();
            init(&mut b[..n]);
            b
        });
        debug_assert_eq!(v.len(), self.blocks * n);
        f(v);
    }
    pub fn for_each<F: FnMut(u64, &[f32])>(&self, mut f: F) {
        for s in &self.shards {
            for (k, v) in s.read().unwrap().iter() {
                f(*k, v);
            }
        }
    }

    /// Save the average strategy, quantised to one byte per action. Nodes whose
    /// accumulated weight is below `min_weight` are dropped (the player falls back to
    /// the casual heuristic there).
    pub fn save(&self, path: &str, min_weight: f32) -> std::io::Result<usize> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"PALBP1\0\0");
        let mut count = 0usize;
        self.for_each(|k, v| {
            let n = v.len() / self.blocks;
            let sum: f32 = v[n..2 * n].iter().sum();
            if sum < min_weight || sum <= 0.0 {
                return;
            }
            buf.extend_from_slice(&k.to_le_bytes());
            buf.push(n as u8);
            for i in 0..n {
                buf.push((v[n + i] / sum * 255.0).round() as u8);
            }
            count += 1;
        });
        std::fs::File::create(path)?.write_all(&buf)?;
        Ok(count)
    }
    pub fn load(path: &str) -> std::io::Result<Table> {
        let mut buf = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut buf)?;
        assert!(&buf[..6] == b"PALBP1", "not a blueprint file");
        let t = Table::new();
        let mut i = 8;
        while i < buf.len() {
            let k = u64::from_le_bytes(buf[i..i + 8].try_into().unwrap());
            let n = buf[i + 8] as usize;
            let mut v = vec![0f32; 2 * n].into_boxed_slice();
            for j in 0..n {
                v[n + j] = buf[i + 9 + j] as f32;
            }
            t.shard(k).write().unwrap().insert(k, v);
            i += 9 + n;
        }
        Ok(t)
    }
}

/// Plays the table's average strategy over an abstraction.
pub struct TablePolicy<'a, A: Abstraction> {
    pub table: &'a Table,
    pub abs: A,
    /// probabilities below this are treated as zero (removes residual training noise)
    pub purify: f32,
    pub label: String,
}
impl<'a, A: Abstraction> TablePolicy<'a, A> {
    /// candidate actions and their probabilities at this state
    pub fn strategy(&self, ru: &Rules, s: &State, m: &mut Moves, p: &mut [f32; 72]) -> bool {
        let key = self.abs.key_actions(ru, s, m);
        let n = m.n;
        if n == 1 {
            p[0] = 1.0;
            return true;
        }
        if !self.table.average(key, &mut p[..n]) {
            let h = heuristic_action(ru, s);
            let idx = m.as_slice().iter().position(|&a| a == h).unwrap_or(0);
            for x in p[..n].iter_mut() {
                *x = 0.0;
            }
            p[idx] = 1.0;
            return false;
        }
        if self.purify > 0.0 {
            let mx = p[..n].iter().cloned().fold(0.0, f32::max);
            let thr = self.purify.min(mx);
            let mut sum = 0.0;
            for x in p[..n].iter_mut() {
                if *x < thr {
                    *x = 0.0;
                }
                sum += *x;
            }
            for x in p[..n].iter_mut() {
                *x /= sum;
            }
        }
        true
    }
}
impl<'a, A: Abstraction> Policy for TablePolicy<'a, A> {
    fn choose(&self, ru: &Rules, s: &State, rng: &mut Rng) -> Action {
        let mut m = Moves::new();
        let mut p = [0f32; 72];
        self.strategy(ru, s, &mut m, &mut p);
        if m.n == 1 {
            return m.a[0];
        }
        m.a[rng.sample(&p[..m.n])]
    }
    fn name(&self) -> String {
        self.label.clone()
    }
}
