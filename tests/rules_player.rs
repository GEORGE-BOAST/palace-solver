use palace::engine::*;
use palace::policy::*;
use palace::rules_player::*;

/// The "casual" rule set must reproduce the casual heuristic (they may differ only in
/// which of two simultaneous four-of-a-kind burns to take).
#[test]
fn casual_ruleset_matches_heuristic() {
    let ru = Rules::house(2);
    let mut rng = Rng::new(5);
    let rp = RulesPlayer(RuleSet::casual());
    let mut diffs = 0;
    let mut total = 0;
    for _ in 0..2000 {
        let mut s = State::new(&ru, &mut rng);
        while !s.is_over() {
            let a = HeuristicP.choose(&ru, &s, &mut rng);
            let b = rp.choose(&ru, &s, &mut rng);
            total += 1;
            if a != b {
                diffs += 1;
                if diffs <= 5 {
                    eprintln!("DIFF heur={:?} rules={:?} hand={} up={} pile_n={} top={} eff={} run={} deck={}", a, b, cards_str(&s.hand[s.turn as usize]), cards_str(&s.up[s.turn as usize]), s.pile_n, s.top, s.eff, s.run, s.deck_n);
                }
            }
            s.apply(&ru, a, &mut rng);
        }
    }
    assert!(diffs * 1000 < total, "{} of {} decisions differ", diffs, total);
}
