use palace::abs::*;
use palace::engine::*;
use palace::exact::*;
use palace::table::*;
use palace::train::*;
use palace::eval::*;
use palace::policy::*;
use palace::search::*;
use std::time::Instant;

fn arg<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn blueprint_path(n: usize) -> String {
    format!("strategy/blueprint-{}p.bin", n)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("exact") => cmd_exact(&args),
        Some("train") => cmd_train(&args),
        Some("eval") => cmd_eval(&args),
        Some("play") => cmd_play(&args),
        Some("study") => cmd_study(&args),
        _ => eprintln!("usage: palace exact | train | eval | study | play   (see README)"),
    }
}

fn cmd_exact(args: &[String]) {
    let ru = Rules::tiny();
    let cfr_iters: u32 = arg(args, "--cfr-iters", 200);
    let t0 = Instant::now();
    let d = deals(&ru);
    println!("deals: {}", d.len());
    let mut tree = Tree::build(&ru);
    println!("tree: {} nodes, {} infosets, built in {:.1?}", tree.n_nodes(), tree.n_infosets(), t0.elapsed());
    for t in 1..=cfr_iters {
        tree.iterate(t);
        if [1, 2, 5, 10, 20, 50, 100, 200].contains(&t) {
            let avg = tree.average();
            let f = |s: &State, m: &mut Moves, p: &mut [f32; 72]| {
                let k = ExactAbs.key_actions(&ru, s, m);
                match avg.get(&k) { Some(v) => p[..m.n].copy_from_slice(v), None => for x in p[..m.n].iter_mut() { *x = 1.0 / m.n as f32 } }
            };
            let (e, b0, b1) = exploitability(&ru, &f);
            println!("iter {:4}: exploitability {:.5}  (BR seat0 {:+.4}, BR seat1 {:+.4})  {:.1?}", t, e, b0, b1, t0.elapsed());
        }
    }
    // reference points: how exploitable are the simple players in this mini-game?
    let h = |s: &State, m: &mut Moves, p: &mut [f32; 72]| {
        s.legal(&ru, m);
        let a = palace::policy::heuristic_action(&ru, s);
        for i in 0..m.n { p[i] = if m.a[i] == a { 1.0 } else { 0.0 } }
    };
    let (e, b0, b1) = exploitability(&ru, &h);
    println!("casual heuristic: exploitability {:.4} (BR {:+.4} / {:+.4})", e, b0, b1);
    let r = |s: &State, m: &mut Moves, p: &mut [f32; 72]| {
        s.legal(&ru, m);
        for i in 0..m.n { p[i] = 1.0 / m.n as f32 }
    };
    let (e, b0, b1) = exploitability(&ru, &r);
    println!("uniform random:   exploitability {:.4} (BR {:+.4} / {:+.4})", e, b0, b1);

    // the sampled self-play trainers, checked exactly here
    let which: String = arg(args, "--only", "all".to_string());
    for (name, coarse, qt) in [
        ("probe trainer, lossless info sets", false, false),
        ("value-table trainer, lossless info sets", false, true),
        ("value-table trainer, coarse abstraction", true, true),
    ] {
        if which != "all" && !name.starts_with(which.as_str()) { continue; }
        let table = Table::with_blocks(if qt { 4 } else { 2 });
        let total = if qt { 64_000_000u64 } else { 4_000_000 };
        let mut done = 0u64;
        for target in [total / 16, total / 4, total] {
            let cfg = TrainCfg { iters: target - done, threads: 3, explore: if qt { 0.1 } else { 0.25 }, seed: target, heuristic_prior: false, single_deviation: false };
            match (coarse, qt) {
                (false, false) => train(&ru, &ExactAbs, &table, &cfg, |_| {}),
                (false, true) => train_q(&ru, &ExactAbs, &table, &cfg, |_| {}),
                (true, _) => train_q(&ru, &CoarseAbs, &table, &cfg, |_| {}),
            }
            done = target;
            let (e, b0, b1) = if coarse {
                let pol = TablePolicy { table: &table, abs: CoarseAbs, purify: 0.0, label: String::new() };
                exploitability(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| { pol.strategy(&ru, s, m, p); })
            } else {
                let pol = TablePolicy { table: &table, abs: ExactAbs, purify: 0.0, label: String::new() };
                exploitability(&ru, &|s: &State, m: &mut Moves, p: &mut [f32; 72]| { pol.strategy(&ru, s, m, p); })
            };
            println!("{}: {:>9} games, {} info sets: exploitability {:.4} (BR {:+.4} / {:+.4})  {:.1?}", name, done, table.len(), e, b0, b1, t0.elapsed());
        }
    }
}

fn cmd_train(args: &[String]) {
    let n: usize = arg(args, "--players", 2);
    let iters: u64 = arg(args, "--iters", 1_000_000);
    let threads: usize = arg(args, "--threads", 3);
    let out: String = arg(args, "--out", blueprint_path(n));
    let min_w: f32 = arg(args, "--min-weight", 0.0);
    let ru = Rules::house(n);
    let table = Table::with_blocks(4);
    let cfg = TrainCfg { iters, threads, explore: arg(args, "--explore", 0.05), seed: arg(args, "--seed", 1), heuristic_prior: true, single_deviation: arg(args, "--single-dev", 0) == 1 };
    let t0 = Instant::now();
    let last = std::sync::atomic::AtomicU64::new(0);
    train_q(&ru, &CoarseAbs, &table, &cfg, |t| {
        let step = (iters / 20).max(1);
        let prev = last.load(std::sync::atomic::Ordering::Relaxed);
        if t / step > prev / step {
            last.store(t, std::sync::atomic::Ordering::Relaxed);
            println!("  {:>10} / {} games  {:.0?}  ({:.0} games/s)", t, iters, t0.elapsed(), t as f64 / t0.elapsed().as_secs_f64());
        }
    });
    println!("trained {} games in {:.0?}; {} info sets", iters, t0.elapsed(), table.len());
    std::fs::create_dir_all("strategy").ok();
    let kept = table.save(&out, min_w).unwrap();
    println!("saved {} info sets to {}", kept, out);
}

fn cmd_eval(args: &[String]) {
    let n: usize = arg(args, "--players", 2);
    let games: u64 = arg(args, "--games", 20_000);
    let threads: usize = arg(args, "--threads", 3);
    let search: usize = arg(args, "--search", 0);
    let path: String = arg(args, "--blueprint", blueprint_path(n));
    let ru = Rules::house(n);
    let table = Table::load(&path).expect("blueprint file (run `palace train` first)");
    let bp = TablePolicy { table: &table, abs: CoarseAbs, purify: arg(args, "--purify", 0.1), label: "solver".into() };
    let sp = SearchPolicy { base: &bp, samples: search };
    let hero: &dyn Policy = if search > 0 { &sp } else { &bp };
    println!("{} players, hero = {} ({} info sets). Chance level is {:.1}%.", n, hero.name(), table.len(), 100.0 / n as f64);
    let opps: [&dyn Policy; 3] = [&RandomP, &LowestP, &HeuristicP];
    for o in opps {
        let r = play_match(&ru, hero, o, games, threads, 11);
        println!("  vs {:<17} {}", o.name(), r.line());
    }
    if search > 0 {
        let r = play_match(&ru, hero, &bp, games, threads, 12);
        println!("  vs {:<17} {}", bp.name(), r.line());
    }
}

fn cmd_play(args: &[String]) {
    let n: usize = arg(args, "--players", 2);
    let samples: usize = arg(args, "--samples", 600);
    let path: String = arg(args, "--blueprint", blueprint_path(n));
    let seed: u64 = arg(args, "--seed", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64);
    let ru = Rules::house(n);
    let table = Table::load(&path).expect("blueprint file (run `palace train` first)");
    let bp = TablePolicy { table: &table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
    let sp = SearchPolicy { base: &bp, samples: arg(args, "--opp-samples", 150) };
    let opp: String = arg(args, "--opp", "search".to_string());
    let o: &dyn Policy = match opp.as_str() { "casual" => &HeuristicP, "table" => &bp, _ => &sp };
    palace::play::play(&ru, &bp, o, samples, seed);
}

fn cmd_study(args: &[String]) {
    let n: usize = arg(args, "--players", 2);
    let threads: usize = arg(args, "--threads", 3);
    let path: String = arg(args, "--blueprint", blueprint_path(n));
    let what: String = arg(args, "--what", "all".to_string());
    let ru = Rules::house(n);
    let table = Table::load(&path).expect("blueprint file (run `palace train` first)");
    let bp = TablePolicy { table: &table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
    if what == "all" || what == "setup" {
        palace::study::study_setup(&ru, &bp, arg(args, "--deals", 3000), arg(args, "--samples", 300), threads);
    }
    if what == "all" || what == "play" {
        palace::study::study_play(&ru, &bp, arg(args, "--games", 3000), arg(args, "--samples", 300), threads, arg(args, "--rate", 0.15));
    }
}
