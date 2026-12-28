use palace::abs::*;
use palace::engine::*;
use palace::exact::*;
use palace::table::*;
use palace::train::*;
use palace::eval::*;
use palace::policy::*;
use palace::search::*;
use palace::nn::*;
use palace::nntrain;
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
        Some("ladder") => cmd_ladder(&args),
        Some("first") => cmd_first(&args),
        Some("counting") => cmd_counting(&args),
        Some("nn-train") => cmd_nn_train(&args),
        Some("nn-bench") => cmd_nn_bench(&args),
        Some("nn-exact") => cmd_nn_exact(&args),
        Some("nn-study") => cmd_nn_study(&args),
        Some("nn-feat") => cmd_nn_feat(&args),
        _ => eprintln!("usage: palace exact | train | eval | study | play | nn-train | nn-bench | nn-exact | nn-feat | nn-study   (see README)"),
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
    if args.iter().any(|a| a == "--net") {
        return cmd_eval_net(args);
    }
    let ru = Rules::house(n);
    let table = Table::load(&path).expect("blueprint file (run `palace train` first)");
    let bp = TablePolicy { table: &table, abs: CoarseAbs, purify: arg(args, "--purify", 0.1), label: "solver".into() };
    let sp = SearchPolicy { base: &bp, samples: search };
    let hero: &dyn Policy = if search > 0 { &sp } else { &bp };
    println!("{} players, hero = {} ({} info sets). Chance level is {:.1}%.", n, hero.name(), table.len(), 100.0 / n as f64);
    let opps: Vec<&dyn Policy> = if search > 0 { vec![&HeuristicP] } else { vec![&RandomP, &LowestP, &HeuristicP] };
    for o in opps {
        let r = play_match(&ru, hero, o, games, threads, 11);
        println!("  vs {:<17} {}", o.name(), r.line());
    }
    if search > 0 {
        let r = play_match(&ru, hero, &bp, games, threads, 12);
        println!("  vs {:<17} {}", bp.name(), r.line());
    }
}

/// `palace eval --net FILE`: a network as the hero.
///   (no other option)   against random, lowest-card, the casual heuristic and the table
///   --search S          the hero is the rollout search with the network as its base
///                       policy; against the casual heuristic, the bare network and the table
///   --opp-search S2     only one match: the hero against the rollout search on the table
///   --rules tiny        the mini-game (baselines only; there is no table for it)
/// A PI network samples from its output after `--purify` (default 0.1); a Q network
/// plays its best-scoring move.
fn cmd_eval_net(args: &[String]) {
    let tiny = arg(args, "--rules", "house".to_string()) == "tiny";
    let n: usize = if tiny { 2 } else { arg(args, "--players", 2) };
    let games: u64 = arg(args, "--games", 20_000);
    let threads: usize = arg(args, "--threads", 3).clamp(1, nntrain::MAX_THREADS);
    let search: usize = arg(args, "--search", 0);
    let opp_search: usize = arg(args, "--opp-search", 0);
    let net_path: String = arg(args, "--net", String::new());
    let ru = if tiny { Rules::tiny() } else { Rules::house(n) };
    let net = match Net::load_for(&net_path, &ru) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("{}", e);
            std::process::exit(1);
        }
    };
    let kind = if net.kind == KIND_Q { "Q network, best-scoring move".to_string() } else { format!("PI network, purify {}", arg(args, "--purify", 0.1f32)) };
    let nn = NnPolicy { net: &net, purify: arg(args, "--purify", 0.1), label: format!("network ({})", kind) };
    let nn_search = SearchPolicy { base: &nn, samples: search };
    let hero: &dyn Policy = if search > 0 { &nn_search } else { &nn };
    println!("{} players{}, hero = {} [{}, {} weights, trained on {} games]. Chance level is {:.1}%.", n, if tiny { " (mini-game)" } else { "" }, hero.name(), net_path, net.n_weights(), net.games, 100.0 / n as f64);
    let table = if tiny { None } else { Table::load(&arg(args, "--blueprint", blueprint_path(n))).ok() };
    let bp = table.as_ref().map(|t| TablePolicy { table: t, abs: CoarseAbs, purify: 0.1, label: "solver table".into() });
    if opp_search > 0 {
        match &bp {
            Some(bp) => {
                let opp = SearchPolicy { base: bp, samples: opp_search };
                let r = play_match(&ru, hero, &opp, games, threads, 14);
                println!("  vs {:<34} {}", opp.name(), r.line());
            }
            None => eprintln!("--opp-search needs the table file (strategy/blueprint-{}p.bin)", n),
        }
        return;
    }
    let mut opps: Vec<&dyn Policy> = if search > 0 { vec![&HeuristicP, &nn] } else { vec![&RandomP, &LowestP, &HeuristicP] };
    match &bp {
        Some(bp) => opps.push(bp),
        None if !tiny => println!("  (no table file found, so no match against the table)"),
        None => {}
    }
    for (i, o) in opps.into_iter().enumerate() {
        let r = play_match(&ru, hero, o, games, threads, 11 + i as u64);
        println!("  vs {:<34} {}", o.name(), r.line());
    }
}

fn fail<T>(r: Result<T, String>) -> T {
    match r {
        Ok(x) => x,
        Err(e) => {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    }
}

/// `palace nn-train`: train a Q and a PI network by self-play (docs/neural-solver-spec.md).
fn cmd_nn_train(args: &[String]) {
    let cfg = fail(nntrain::Cfg::from_args(&args[2..]));
    fail(nntrain::train(&cfg));
    if let Some(mb) = nntrain::rss_mb() {
        println!("resident memory at exit: {:.0} MB", mb);
    }
}

/// `palace nn-bench`: speed of self-play, of the learner and of the whole loop.
fn cmd_nn_bench(args: &[String]) {
    let cfg = fail(nntrain::Cfg::from_args(&args[2..]));
    fail(nntrain::bench(&cfg, arg(args, "--bench-secs", 5.0)));
}

/// `palace nn-exact --pi FILE --q FILE`: exact mini-game exploitability of two networks,
/// each played as it plays in a game (one answer per information set), plus a walk of
/// the whole tree that proves the answers use no hidden information.
fn cmd_nn_exact(args: &[String]) {
    let ru = Rules::tiny();
    let pi = fail(Net::load_for(&arg(args, "--pi", "strategy/nn/tiny-pi.pnn".to_string()), &ru));
    let q = fail(Net::load_for(&arg(args, "--q", "strategy/nn/tiny-q.pnn".to_string()), &ru));
    if pi.kind != KIND_PI || q.kind != KIND_Q {
        fail::<()>(Err("--pi needs a PI network and --q a Q network".into()));
    }
    let t0 = Instant::now();
    let r = nntrain::tiny_exploitability(&q, &pi);
    for (name, (e, b0, b1)) in ["PI, purify 0.1 (headline)", "PI, raw", "greedy Q"].iter().zip(r) {
        println!("{:<26} exploitability {:.4} (BR {:+.4} / {:+.4})", name, e, b0, b1);
    }
    println!("{}", nntrain::infoset_line(&nntrain::tiny_infoset_check(&q, &pi)));
    println!("networks trained on {} games; checked in {:.1?}. Reference: coarse table 0.083, casual heuristic 0.107, uniform random 0.54.", pi.games, t0.elapsed());
}

/// `palace nn-feat [--games 4000000] [--seeds 3] [--threads 3] [--eps 0.05] [--step 0.01]`:
/// the mini-game with a table keyed by the whole `Obs` in place of the network
/// (src/nnfeat.rs). Exit code 1 if gate 2 of the spec is not met.
fn cmd_nn_feat(args: &[String]) {
    let threads: usize = arg(args, "--threads", 3);
    let ok = palace::nnfeat::report(arg(args, "--games", 4_000_000), arg(args, "--seeds", 3), threads.clamp(1, 6), arg(args, "--eps", 0.05), arg(args, "--step", 0.01));
    if !ok {
        std::process::exit(1);
    }
}

/// `palace nn-study --net FILE [--what all|endgame] [--games 20000] [--rate 0.05] [--samples 40] [--secs 3000]
/// [--threads 3]`: where the value network and the strategy table choose different moves,
/// and which is right by rollouts (src/nnstudy.rs).
fn cmd_nn_study(args: &[String]) {
    let n: usize = arg(args, "--players", 2);
    let ru = Rules::house(n);
    let net = fail(Net::load_for(&arg(args, "--net", "strategy/nn/2p-aws-q.pnn".to_string()), &ru));
    if net.kind != KIND_Q {
        fail::<()>(Err("--net needs a Q (value) network".into()));
    }
    let table = Table::load(&arg(args, "--blueprint", blueprint_path(n))).expect("blueprint file");
    let bp = TablePolicy { table: &table, abs: CoarseAbs, purify: 0.1, label: "table".into() };
    let np = NnPolicy { net: &net, purify: 0.0, label: "network".into() };
    let cfg = palace::nnstudy::StudyCfg {
        games: arg(args, "--games", 20_000),
        rate: arg(args, "--rate", 0.05),
        samples: arg(args, "--samples", 40),
        secs: arg(args, "--secs", 3000),
        threads: arg::<usize>(args, "--threads", 3).clamp(1, 64),
        seed: arg(args, "--seed", 11),
    };
    if arg(args, "--what", "all".to_string()) == "endgame" {
        palace::nnstudy::endgame(&ru, &np, &bp, &cfg);
    } else {
        palace::nnstudy::study(&ru, &np, &bp, &cfg);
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

/// Human-followable rules, added one at a time, each measured against the casual
/// heuristic and against the solver's table.
fn cmd_ladder(args: &[String]) {
    use palace::rules_player::*;
    let n: usize = arg(args, "--players", 2);
    let games: u64 = arg(args, "--games", 40_000);
    let threads: usize = arg(args, "--threads", 3);
    let ru = Rules::house(n);
    let table = Table::load(&blueprint_path(n)).expect("blueprint file");
    let bp = TablePolicy { table: &table, abs: CoarseAbs, purify: 0.1, label: "solver".into() };
    let mut sets: Vec<RuleSet> = Vec::new();
    let mut r = RuleSet::casual();
    r.label = "0. casual baseline (10/2/3 face-up, lowest card, specials last, 10 on big piles)".into();
    sets.push(r.clone());
    r.up_order = [2, 4, 1, 5, 0, 6, 3, 7, 8];
    r.label = "1. + face-up order 10, A, 3, K, 2, then high cards (7 above 8/9)".into();
    sets.push(r.clone());
    r.special_order = [R2, R3, R10];
    r.ten_first_pile = 99;
    r.label = "2. + forced to use a special: 2 first, then 3, keep the 10 for last".into();
    sets.push(r.clone());
    r.dump_last_specials = true;
    r.label = "3. + last hand cards all the same special: play them all at once".into();
    sets.push(r.clone());
    r.split_min_rank = 12;
    r.label = "4. + never play two aces together (one at a time)".into();
    sets.push(r.clone());
    r.vol_min_rank = 12;
    r.vol_max_pile = 8;
    r.vol_min_deck = 7;
    r.label = "5. + while 7+ cards remain in the deck: pick up a pile of 8 or fewer rather than play an ace".into();
    sets.push(r.clone());
    r.keep_ten_max_pile = 8;
    r.label = "6. + only a 10 playable, pile of 8 or fewer, deck not empty: pick up, keep the 10".into();
    sets.push(r.clone());
    // Endgame rules read off the neural network (FINDINGS, "The endgame"). They build on
    // step 6; the variants below still start from step 6.
    let mut e = r.clone();
    e.end_high_vs_blind = true;
    e.label = "8. + deck empty, opponent flipping face-down cards: play your highest ordinary card".into();
    sets.push(e.clone());
    e.end_force_pickup = true;
    e.label = "9. + deck empty, all the opponent's cards in view: play the lowest card they cannot answer".into();
    sets.push(e.clone());
    e.end_force_special = true;
    e.label = "10. + ... or, failing that, the lowest card they can answer only with a 2, 3 or 10".into();
    sets.push(e.clone());
    e.end_seven_first = true;
    e.label = "11. + deck empty: play a 7 ahead of your 4s, 5s and 6s".into();
    sets.push(e.clone());
    for (name, f) in [
        ("11a. (variant) steps 0-6 plus step 8 only", (|x: &mut RuleSet| x.end_high_vs_blind = true) as fn(&mut RuleSet)),
        ("11b. (variant) steps 0-6 plus step 9 only", |x| x.end_force_pickup = true),
        ("11c. (variant) steps 0-6 plus step 10 only", |x| x.end_force_special = true),
        ("11d. (variant) steps 0-6 plus step 11 only", |x| x.end_seven_first = true),
        ("11e. (variant) steps 0-6 plus steps 9, 10 and 11 (no step 8)", |x| { x.end_force_pickup = true; x.end_force_special = true; x.end_seven_first = true }),
        ("11f. (variant) 11e, playing one copy of the chosen card, not all", |x| { x.end_force_pickup = true; x.end_force_special = true; x.end_seven_first = true; x.end_one_copy = true }),
        ("11g. (variant) step 8 only, highest card that is not an ace", |x| { x.end_high_vs_blind = true; x.end_blind_max_rank = 11 }),
        ("11h. (variant) step 8 only, one copy of the highest card", |x| { x.end_high_vs_blind = true; x.end_one_copy = true }),
        ("11i. (variant) step 8 only, one copy of the highest card that is not an ace", |x| { x.end_high_vs_blind = true; x.end_one_copy = true; x.end_blind_max_rank = 11 }),
    ] {
        let mut x = r.clone();
        f(&mut x);
        x.label = name.into();
        sets.push(x);
    }
    let variants: Vec<(&str, Box<dyn Fn(&mut RuleSet)>)> = vec![
        ("7a. (variant) step 5 also for kings", Box::new(|x| x.vol_min_rank = 11)),
        ("7b. (variant) step 5 also for kings and queens/jacks", Box::new(|x| x.vol_min_rank = 9)),
        ("7c. (variant) step 5 for any pile size", Box::new(|x| x.vol_max_pile = 60)),
        ("7d. (variant) step 5 only while 13+ in deck", Box::new(|x| x.vol_min_deck = 13)),
        ("7d2. (variant) step 5 while 3+ in deck", Box::new(|x| x.vol_min_deck = 3)),
        ("7e. (variant) step 6 for any pile size", Box::new(|x| x.keep_ten_max_pile = 60)),
        ("7f. (variant) early (13+ in deck), no ordinary play, pile of 8 or fewer: pick up rather than spend any special", Box::new(|x| { x.save_special_max_pile = 8; x.save_min_deck = 13 })),
        ("7g. (variant) early: pick up any pile of 3 or fewer holding a 2, 3 or 10", Box::new(|x| { x.vol_goodie_max_pile = 3; x.vol_goodie_min_deck = 13 })),
        ("7h. (variant) early: pick up any pile of 8 or fewer holding a 2, 3 or 10", Box::new(|x| { x.vol_goodie_max_pile = 8; x.vol_goodie_min_deck = 13 })),
        ("7i. (variant) never split aces after all", Box::new(|x| x.split_min_rank = 99)),
        ("7j. (variant) also play kings one at a time", Box::new(|x| x.split_min_rank = 11)),
        ("7k. (variant) spend a 2 or 3 before an ace", Box::new(|x| x.special_over_rank = 12)),
        ("7l. (variant) burn any pile of 9+ with a 10 even with an ordinary play", Box::new(|x| x.ten_early_pile = 9)),
        ("7m. (variant) opponent nearly out: play highest card, not lowest", Box::new(|x| x.block_when_opp_close = true)),
        ("7n. (variant) forced special order 3, 2, 10 instead", Box::new(|x| x.special_order = [R3, R2, R10])),
    ];
    for (name, f) in variants {
        let mut x = r.clone();
        f(&mut x);
        x.label = name.into();
        sets.push(x);
    }
    println!("{} players, {} games per match. Win rate of the rule set (chance = {:.1}%):", n, games, 100.0 / n as f64);
    // optional third column: against a value network
    let net_path: String = arg(args, "--net", String::new());
    let net = if net_path.is_empty() { None } else { Some(fail(Net::load_for(&net_path, &ru))) };
    let np = net.as_ref().map(|n| NnPolicy { net: n, purify: 0.0, label: "network".into() });
    println!("{:<112} {:>22} {:>22}{}", "", "vs casual heuristic", "vs solver table", if np.is_some() { "             vs network" } else { "" });
    for rs in sets {
        let pl = RulesPlayer(rs.clone());
        let a = play_match(&ru, &pl, &HeuristicP, games, threads, 21);
        let b = play_match(&ru, &pl, &bp, games, threads, 22);
        let f = |m: MatchResult| { let (lo, hi) = m.ci(); format!("{:5.1}% ({:.1}-{:.1})", 100.0 * m.rate(), 100.0 * lo, 100.0 * hi) };
        let third = np.as_ref().map_or(String::new(), |q| format!(" {:>22}", f(play_match(&ru, &pl, q, games, threads, 23))));
        println!("{:<112} {:>22} {:>22}{}", rs.label, f(a), f(b), third);
    }
}

/// How much is going first worth? Identical players in every seat; wins by turn order.
fn cmd_first(args: &[String]) {
    let n: usize = arg(args, "--players", 2);
    let games: u64 = arg(args, "--games", 200_000);
    let ru = Rules::house(n);
    let table = Table::load(&blueprint_path(n)).expect("blueprint file");
    let bp = TablePolicy { table: &table, abs: CoarseAbs, purify: 0.1, label: "solver table".into() };
    let pols: [&dyn Policy; 3] = [&bp, &HeuristicP, &RandomP];
    println!("{} players, {} games each, the same player in every seat. Win rate by position in the turn order:", n, games);
    for pol in pols {
        let mut wins = [0u64; 4];
        let mut rng = Rng::new(77);
        for _ in 0..games {
            let mut s = State::new(&ru, &mut rng);
            let mut starter = usize::MAX;
            while !s.is_over() {
                if s.stage == PLAY && starter == usize::MAX {
                    starter = s.turn as usize;
                }
                let a = pol.choose(&ru, &s, &mut rng);
                s.apply(&ru, a, &mut rng);
            }
            if s.winner >= 0 {
                wins[(s.winner as usize + n - starter) % n] += 1;
            }
        }
        let cells: Vec<String> = (0..n).map(|i| { let (lo, hi) = wilson(wins[i], games); format!("{}: {:.1}% ({:.1}-{:.1})", ["1st", "2nd", "3rd", "4th"][i], 100.0 * wins[i] as f64 / games as f64, 100.0 * lo, 100.0 * hi) }).collect();
        println!("  {:<17} {}", pol.name(), cells.join("   "));
    }
}

/// How much is card counting worth? The look-ahead player with and without memory of
/// played, burned and picked-up cards (2 players).
fn cmd_counting(args: &[String]) {
    let n: usize = arg(args, "--players", 2);
    let games: u64 = arg(args, "--games", 1500);
    let threads: usize = arg(args, "--threads", 4);
    let samples: usize = arg(args, "--search", 80);
    let ru = Rules::house(n);
    let table = Table::load(&blueprint_path(n)).expect("blueprint file");
    let bp = TablePolicy { table: &table, abs: CoarseAbs, purify: 0.1, label: "solver table".into() };
    let count = SearchPolicy { base: &bp, samples };
    let forget = ForgetfulSearch { base: &bp, samples };
    println!("{} players, {} rollouts per move.", n, samples);
    let r = play_match(&ru, &count, &forget, games, threads, 31);
    println!("  counting look-ahead vs non-counting look-ahead: {}", r.line());
    let r = play_match(&ru, &forget, &bp, games, threads, 32);
    println!("  non-counting look-ahead vs solver table:        {}", r.line());
    let r = play_match(&ru, &forget, &HeuristicP, games, threads, 33);
    println!("  non-counting look-ahead vs casual heuristic:    {}", r.line());
}
