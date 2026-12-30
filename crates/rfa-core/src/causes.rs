//! Do big market moves come more often on the days of a certain cause?
//!
//! Days are compared inside strata (the caller uses one weekday in one quarter), so a
//! nervous year or a busy weekday can't pass for a cause. Counts in, numbers out. Nothing
//! here draws at random, so the same input gives the same answer on every computer.

use std::collections::BTreeMap;

use crate::{CoreError, np_sum, sample_std};

/// When a move counts as big, against the instrument's own past.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveRule {
    /// Multiple of the standard deviation of the returns before it.
    pub size: f64,
    /// How many earlier returns that takes in, and the fewest it needs.
    pub window: usize,
    pub min_history: usize,
    /// A hit this many sessions or fewer after the last start belongs to that move.
    pub gap: usize,
}

/// One session on which the move was big.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BigMove {
    pub session: usize,
    /// Log return from the close before.
    pub change: f64,
    /// Its size in units of the normal daily move.
    pub multiple: f64,
    /// False when it belongs to a move that started a few sessions earlier.
    pub starts: bool,
}

/// The normal daily move before return `i`: the spread of the returns before it. `None`
/// when there are too few, or when the price never moved.
fn normal_move(returns: &[f64], i: usize, rule: &MoveRule) -> Option<f64> {
    let before = &returns[i.saturating_sub(rule.window)..i];
    if before.len() < rule.min_history {
        return None;
    }
    let normal = sample_std(before);
    (normal > 0.0).then_some(normal)
}

fn log_returns(closes: &[f64]) -> Result<Vec<f64>, CoreError> {
    if closes.iter().any(|c| !(c.is_finite() && *c > 0.0)) {
        return Err(CoreError("closes must be positive numbers"));
    }
    Ok(closes.windows(2).map(|w| libm::log(w[1] / w[0])).collect())
}

fn check_rule(rule: &MoveRule) -> Result<(), CoreError> {
    if !(rule.size.is_finite() && rule.size > 0.0)
        || rule.min_history < 2
        || rule.window < rule.min_history
    {
        return Err(CoreError("invalid big-move rule"));
    }
    Ok(())
}

/// Every session on which the price moved at least `size` times its own normal daily move.
/// The normal move uses earlier sessions only.
pub fn big_moves(closes: &[f64], rule: &MoveRule) -> Result<Vec<BigMove>, CoreError> {
    check_rule(rule)?;
    let returns = log_returns(closes)?;
    let mut moves = Vec::new();
    let mut start: Option<usize> = None;
    for (i, &change) in returns.iter().enumerate() {
        let Some(normal) = normal_move(&returns, i, rule) else {
            continue;
        };
        if change.abs() >= rule.size * normal {
            let session = i + 1;
            let starts = start.is_none_or(|s| session - s > rule.gap);
            if starts {
                start = Some(session);
            }
            moves.push(BigMove {
                session,
                change,
                multiple: change.abs() / normal,
                starts,
            });
        }
    }
    Ok(moves)
}

/// The move of one session in normal daily moves, with its sign. `None` when it can't be
/// judged.
pub fn day_multiple(
    closes: &[f64],
    session: usize,
    rule: &MoveRule,
) -> Result<Option<f64>, CoreError> {
    check_rule(rule)?;
    let returns = log_returns(closes)?;
    if session > returns.len() {
        return Err(CoreError("no such session"));
    }
    Ok(session
        .checked_sub(1)
        .and_then(|i| normal_move(&returns, i, rule).map(|normal| returns[i] / normal)))
}

/// How much of a market's move on one session a second price of nearly the same thing went
/// along with: its move, scaled by how the two moved together over the `window` sessions
/// before, as a share of the market's. About 1 when both saw it, near 0 when the move is in
/// one price only, as when a payout is missing from the file.
///
/// Both series hold the same sessions. `None` when it can't tell: fewer than `min_history`
/// sessions before, or a correlation over them below `least_match`, because a price that
/// goes its own way on other days says nothing by going its own way on this one.
pub fn carried_share(
    closes: &[f64],
    second: &[f64],
    session: usize,
    window: usize,
    min_history: usize,
    least_match: f64,
) -> Result<Option<f64>, CoreError> {
    if closes.len() != second.len() || session == 0 || session >= closes.len() {
        return Err(CoreError(
            "two prices need the same sessions and the day among them",
        ));
    }
    if min_history < 2 || window < min_history || !(least_match > 0.0 && least_match <= 1.0) {
        return Err(CoreError("invalid limits for a second price"));
    }
    let ours = log_returns(closes)?;
    let theirs = log_returns(second)?;
    let day = session - 1;
    let from = day.saturating_sub(window);
    let (y, x) = (&ours[from..day], &theirs[from..day]);
    if x.len() < min_history || ours[day] == 0.0 {
        return Ok(None);
    }
    let away = |values: &[f64]| -> Vec<f64> {
        let mean = np_sum(values) / values.len() as f64;
        values.iter().map(|v| v - mean).collect()
    };
    let product = |a: &[f64], b: &[f64]| -> f64 {
        np_sum(&a.iter().zip(b).map(|(a, b)| a * b).collect::<Vec<f64>>())
    };
    let (dx, dy) = (away(x), away(y));
    let (xx, yy, xy) = (product(&dx, &dx), product(&dy, &dy), product(&dx, &dy));
    let same_thing = xx > 0.0 && yy > 0.0 && xy >= least_match * (xx * yy).sqrt();
    Ok(same_thing.then(|| xy / xx * theirs[day] / ours[day]))
}

/// What a day is to one cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Left out: another cause fell on it, or it can't be judged.
    Out,
    /// An ordinary day to compare with.
    Plain,
    /// A day of the cause, and of no other.
    Cause,
}

/// Days of one stratum: all of them, those of the cause, the big ones, and both at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Stratum {
    pub days: u64,
    pub cause: u64,
    pub big: u64,
    pub both: u64,
}

/// Count each stratum. One without a day of the cause, or without a plain day, says nothing
/// and is left out.
pub fn strata(labels: &[i64], roles: &[Role], big: &[bool]) -> Result<Vec<Stratum>, CoreError> {
    if labels.len() != roles.len() || labels.len() != big.len() {
        return Err(CoreError("labels, roles and big must have equal lengths"));
    }
    let mut cells: BTreeMap<i64, Stratum> = BTreeMap::new();
    for ((label, role), big) in labels.iter().zip(roles).zip(big) {
        if *role == Role::Out {
            continue;
        }
        let cell = cells.entry(*label).or_default();
        let cause = *role == Role::Cause;
        cell.days += 1;
        cell.cause += u64::from(cause);
        cell.big += u64::from(*big);
        cell.both += u64::from(cause && *big);
    }
    Ok(cells
        .into_values()
        .filter(|c| c.cause > 0 && c.cause < c.days)
        .collect())
}

/// Counts over all strata, described and not tested.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    pub cause_days: u64,
    pub big_moves: u64,
    /// Big moves that the plain days of the same strata would give on as many days.
    pub usual: f64,
    /// Big moves beyond an even spread over all days of each stratum.
    pub extra: f64,
}

pub fn look(cells: &[Stratum]) -> Look {
    let sum = |f: fn(&Stratum) -> f64| np_sum(&cells.iter().map(f).collect::<Vec<f64>>());
    let big_moves: u64 = cells.iter().map(|c| c.both).sum();
    Look {
        cause_days: cells.iter().map(|c| c.cause).sum(),
        big_moves,
        usual: sum(|c| (c.cause * (c.big - c.both)) as f64 / (c.days - c.cause) as f64),
        extra: big_moves as f64 - sum(|c| (c.cause * c.big) as f64 / c.days as f64),
    }
}

/// How often chance alone gives at least as many big moves on days of the cause.
///
/// Exact, for a cause whose dates were set in advance: inside each stratum every choice of
/// as many days is equally likely (a hypergeometric count), and the strata add up.
pub fn chance(cells: &[Stratum]) -> f64 {
    let observed: usize = cells.iter().map(|c| c.both as usize).sum();
    let mut total = vec![1.0];
    for cell in cells {
        let one = hypergeometric(cell);
        let mut next = vec![0.0; total.len() + one.len() - 1];
        for (i, p) in total.iter().enumerate() {
            for (j, q) in one.iter().enumerate() {
                next[i + j] += p * q;
            }
        }
        total = next;
    }
    // Smallest first, so that a tiny chance keeps its digits.
    total[observed..].iter().rev().sum::<f64>().min(1.0)
}

/// Chances of 0, 1, 2, ... big days among the days of the cause.
fn hypergeometric(cell: &Stratum) -> Vec<f64> {
    let (days, cause, big) = (cell.days, cell.cause, cell.big);
    let low = (cause + big).saturating_sub(days);
    let high = cause.min(big);
    let mut weights = vec![0.0; high as usize + 1];
    let mut weight = 1.0;
    for k in low..=high {
        weights[k as usize] = weight;
        // Ratio of neighbours. `low` makes the last factor at least 1.
        weight *=
            ((cause - k) * (big - k)) as f64 / ((k + 1) * (days + k + 1 - cause - big)) as f64;
    }
    let total: f64 = weights.iter().sum();
    weights.iter().map(|w| w / total).collect()
}

/// Big moves beyond an even spread, in units of their standard deviation.
pub fn score(cells: &[Stratum]) -> f64 {
    let expected = |c: &Stratum| (c.cause * c.big) as f64 / c.days as f64;
    let gap: Vec<f64> = cells.iter().map(|c| c.both as f64 - expected(c)).collect();
    let spread: Vec<f64> = cells
        .iter()
        .map(|c| {
            let days = c.days as f64;
            expected(c) * (1.0 - c.big as f64 / days) * (c.days - c.cause) as f64 / (days - 1.0)
        })
        .collect();
    np_sum(&gap) / np_sum(&spread).max(1e-9).sqrt()
}

/// The score of a cause whose days come in runs, and its scores when its whole history is
/// slid in time by each of `shifts` sessions. Runs stay together, so they can't pass for
/// evidence.
///
/// `known` marks the sessions on which the cause can be judged; only those slide, and wrap
/// round at the end. `usable` marks the ones that are then counted.
pub fn slide_scores(
    labels: &[i64],
    known: &[bool],
    usable: &[bool],
    cause: &[bool],
    big: &[bool],
    shifts: &[usize],
) -> Result<(f64, Vec<f64>), CoreError> {
    let n = labels.len();
    if [known.len(), usable.len(), cause.len(), big.len()] != [n; 4] {
        return Err(CoreError("every series must have one value a session"));
    }
    let at: Vec<usize> = (0..n).filter(|&i| known[i]).collect();
    if shifts.iter().any(|&s| s >= at.len()) {
        return Err(CoreError("a slide must be shorter than the history"));
    }
    let slid = |shift: usize| -> Result<f64, CoreError> {
        let mut roles = vec![Role::Out; n];
        for (j, &i) in at.iter().enumerate() {
            if usable[i] {
                let from = at[(j + at.len() - shift) % at.len()];
                roles[i] = if cause[from] {
                    Role::Cause
                } else {
                    Role::Plain
                };
            }
        }
        Ok(score(&strata(labels, &roles, big)?))
    };
    let observed = slid(0)?;
    let scores = shifts.iter().map(|&s| slid(s)).collect::<Result<_, _>>()?;
    Ok((observed, scores))
}

/// Was a daily count loud? True when it beats all but `allow` of the counts on the same
/// weekday in the `weeks` weeks before. Ranks only, so a later change of scale can't matter.
/// `None` when it, or one of those, is missing (NaN).
pub fn loud_days(
    counts: &[f64],
    weeks: usize,
    allow: usize,
) -> Result<Vec<Option<bool>>, CoreError> {
    if weeks <= allow {
        return Err(CoreError("more weeks than allowed exceptions are needed"));
    }
    Ok((0..counts.len())
        .map(|i| {
            if i < 7 * weeks || counts[i].is_nan() {
                return None;
            }
            let mut above = 0;
            for week in 1..=weeks {
                let past = counts[i - 7 * week];
                if past.is_nan() {
                    return None;
                }
                above += usize::from(past >= counts[i]);
            }
            Some(above <= allow)
        })
        .collect())
}

/// The fewest hits in `days` days that chance alone reaches at most `alpha` of the time,
/// when each day is a hit with chance `rate`. `None` when even all days wouldn't do.
pub fn unusual_count(days: u32, rate: f64, alpha: f64) -> Result<Option<u32>, CoreError> {
    if !(rate > 0.0 && rate < 1.0 && alpha > 0.0 && alpha < 1.0) {
        return Err(CoreError("rate and alpha must lie between 0 and 1"));
    }
    let mut chances = vec![1.0];
    for _ in 0..days {
        let mut next = vec![0.0; chances.len() + 1];
        for (k, p) in chances.iter().enumerate() {
            next[k] += p * (1.0 - rate);
            next[k + 1] += p * rate;
        }
        chances = next;
    }
    let mut tail = 0.0;
    let mut least = None;
    for k in (0..chances.len()).rev() {
        tail += chances[k];
        if tail > alpha {
            break;
        }
        least = Some(k as u32);
    }
    Ok(least)
}

/// What a reason given for a move says one market should have done that day.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Expected {
    Up,
    Down,
    Quiet,
}

/// What the market did, seen from that reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seen {
    /// It made a big move the right way. The reason was told to explain that, so it is no
    /// new evidence.
    MadeTheMove,
    Agrees,
    Against,
    /// It should have moved and hardly did.
    Flat,
}

/// When the event of a reason came.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    Before,
    Unknown,
    After,
}

/// How far a reason has come through the tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Standing {
    /// Its event came after the move, or a second price shows there was no such move.
    RuledOut,
    /// Another market went against it. Something else may have happened that day too, so
    /// this counts against the reason and doesn't rule it out.
    Strained,
    /// Nothing decides.
    Open,
    /// Before the move, another market agrees and none goes against it, and it wasn't in
    /// the news on most other days. Still no proof.
    HoldsSoFar,
}

/// The limits, in normal daily moves, and the share of quiet days above which a story is a
/// standing condition and can't say why this day was different.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReasonRule {
    pub big: f64,
    pub push: f64,
    pub quiet: f64,
    pub standing_share: f64,
}

/// Weigh one reason given for a big move: what each market did against what the reason says
/// (`markets` holds both, the move in normal daily moves), and where that leaves it.
///
/// `possible` is false when a second price shows there was no such move, `None` when nobody
/// looked. `quiet_days` is how many days without a big move were looked at, and on how many
/// of them the same story was in the news.
pub fn weigh_reason(
    order: Order,
    possible: Option<bool>,
    markets: &[(Expected, f64)],
    quiet_days: Option<(u64, u64)>,
    rule: &ReasonRule,
) -> Result<(Vec<Seen>, Standing), CoreError> {
    if !(rule.push > 0.0
        && rule.push < rule.big
        && rule.quiet > 0.0
        && rule.quiet < rule.big
        && rule.big.is_finite()
        && (0.0..=1.0).contains(&rule.standing_share))
    {
        return Err(CoreError("invalid limits for weighing a reason"));
    }
    if markets.iter().any(|(_, multiple)| !multiple.is_finite()) {
        return Err(CoreError("a market's move must be a number"));
    }
    if quiet_days.is_some_and(|(days, with_it)| days == 0 || with_it > days) {
        return Err(CoreError(
            "a story can't be on more days than were looked at",
        ));
    }
    let seen: Vec<Seen> = markets
        .iter()
        .map(|&(expected, multiple)| {
            let right_way = match expected {
                Expected::Up => multiple,
                Expected::Down => -multiple,
                Expected::Quiet if multiple.abs() < rule.quiet => return Seen::Agrees,
                Expected::Quiet => return Seen::Against,
            };
            if right_way <= -rule.push {
                Seen::Against
            } else if right_way >= rule.big {
                Seen::MadeTheMove
            } else if right_way >= rule.push {
                Seen::Agrees
            } else {
                Seen::Flat
            }
        })
        .collect();
    let rare = quiet_days
        .is_some_and(|(days, with_it)| with_it as f64 <= rule.standing_share * days as f64);
    let standing = if order == Order::After || possible == Some(false) {
        Standing::RuledOut
    } else if seen.contains(&Seen::Against) {
        Standing::Strained
    } else if order == Order::Before && seen.contains(&Seen::Agrees) && rare {
        Standing::HoldsSoFar
    } else {
        Standing::Open
    };
    Ok((seen, standing))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULE: MoveRule = MoveRule {
        size: 3.0,
        window: 4,
        min_history: 4,
        gap: 2,
    };

    fn cell(days: u64, cause: u64, big: u64, both: u64) -> Stratum {
        Stratum {
            days,
            cause,
            big,
            both,
        }
    }

    #[test]
    fn a_big_move_is_judged_by_earlier_sessions_only() {
        // Steps of 1% up and down, then 10% up: the spread before it is about 1.15%.
        let mut closes = vec![1.0, 1.01, 1.0, 1.01, 1.0, 1.1];
        let moves = big_moves(&closes, &RULE).unwrap();
        assert_eq!(moves.len(), 1);
        assert_eq!((moves[0].session, moves[0].starts), (5, true));
        assert!((moves[0].multiple - 8.3).abs() < 0.1);
        // Later prices don't change it.
        closes.extend([5.0, 0.1]);
        assert_eq!(big_moves(&closes, &RULE).unwrap()[0], moves[0]);
        assert!(big_moves(&[1.0, 0.0], &RULE).is_err());
        // A price that never moved has no normal move to compare with.
        assert!(big_moves(&[1.0; 9], &RULE).unwrap().is_empty());
    }

    #[test]
    fn a_hit_soon_after_belongs_to_the_same_move() {
        let rule = MoveRule {
            size: 1.0,
            window: 2,
            min_history: 2,
            gap: 2,
        };
        let closes: Vec<f64> = [0.0, 0.01, 0.0, 0.1, -0.3, 0.9, -3.0, 9.0]
            .iter()
            .map(|x: &f64| x.exp())
            .collect();
        let starts: Vec<(usize, bool)> = big_moves(&closes, &rule)
            .unwrap()
            .iter()
            .map(|m| (m.session, m.starts))
            .collect();
        assert_eq!(
            starts,
            [(3, true), (4, false), (5, false), (6, true), (7, false)]
        );
    }

    #[test]
    fn strata_leave_out_days_and_empty_comparisons() {
        use Role::{Cause, Out, Plain};
        let cells = strata(
            &[1, 1, 1, 1, 2, 2, 3],
            &[Cause, Plain, Plain, Out, Cause, Cause, Plain],
            &[true, false, true, true, true, false, true],
        )
        .unwrap();
        assert_eq!(cells, [cell(3, 1, 2, 1)]);
        assert!(strata(&[1], &[Plain], &[]).is_err());
    }

    #[test]
    fn the_chance_is_exact() {
        // 2 of 5 days, 2 big: both by chance once in 10; at least one 7 times in 10.
        assert!((chance(&[cell(5, 2, 2, 2)]) - 0.1).abs() < 1e-15);
        assert!((chance(&[cell(5, 2, 2, 1)]) - 0.7).abs() < 1e-15);
        assert_eq!(chance(&[cell(5, 2, 2, 0)]), 1.0);
        // Two such strata: both full once in 100.
        assert!((chance(&[cell(5, 2, 2, 2), cell(5, 2, 2, 2)]) - 0.01).abs() < 1e-15);
        // More big days than plain days: at least one must fall on the cause.
        assert_eq!(chance(&[cell(4, 2, 3, 1)]), 1.0);
        assert!((chance(&[cell(4, 2, 3, 2)]) - 0.5).abs() < 1e-15);
        assert_eq!(chance(&[]), 1.0);
    }

    #[test]
    fn the_look_compares_with_plain_days() {
        let seen = look(&[cell(10, 2, 3, 2), cell(5, 1, 0, 0)]);
        assert_eq!((seen.cause_days, seen.big_moves), (3, 2));
        assert!((seen.usual - 0.25).abs() < 1e-15);
        assert!((seen.extra - 1.4).abs() < 1e-15);
    }

    #[test]
    fn a_slide_moves_the_cause_and_not_the_moves() {
        let labels = [1; 6];
        let known = [false, true, true, true, true, true];
        let big = [true, true, false, false, false, true];
        let cause = [true, true, false, false, false, false];
        let (observed, slid) =
            slide_scores(&labels, &known, &known, &cause, &big, &[1, 4]).unwrap();
        let fits = score(&[cell(5, 1, 2, 1)]);
        let misses = score(&[cell(5, 1, 2, 0)]);
        assert_eq!((observed, slid), (fits, vec![misses, fits]));
        assert!(slide_scores(&labels, &known, &known, &cause, &big, &[5]).is_err());
    }

    #[test]
    fn a_loud_day_beats_nearly_all_of_the_same_weekdays_before() {
        // Weekly counts 1, 2, 3 on one weekday; nothing on the others.
        let mut counts = vec![0.0; 22];
        (counts[0], counts[7], counts[14], counts[21]) = (1.0, 3.0, 2.0, 3.0);
        let loud = loud_days(&counts, 3, 1).unwrap();
        assert_eq!(loud[20], None);
        assert_eq!(loud[21], Some(true)); // one equal count is allowed
        assert_eq!(loud_days(&counts, 3, 0).unwrap()[21], Some(false));
        counts[7] = f64::NAN;
        assert_eq!(loud_days(&counts, 3, 1).unwrap()[21], None);
        assert!(loud_days(&counts, 2, 2).is_err());
    }

    #[test]
    fn an_unusual_count_is_rare_by_chance() {
        // Three coin flips: all heads 12.5% of the time, two or more half the time.
        assert_eq!(unusual_count(3, 0.5, 0.125).unwrap(), Some(3));
        assert_eq!(unusual_count(3, 0.5, 0.5).unwrap(), Some(2));
        assert_eq!(unusual_count(3, 0.5, 0.1).unwrap(), None);
        assert!(unusual_count(3, 1.0, 0.1).is_err());
    }

    #[test]
    fn the_size_of_one_day_matches_the_big_moves() {
        let closes = [1.0, 1.01, 1.0, 1.01, 1.0, 1.1, 1.0];
        let hit = big_moves(&closes, &RULE).unwrap()[0];
        assert_eq!(day_multiple(&closes, 5, &RULE).unwrap(), Some(hit.multiple));
        assert!(day_multiple(&closes, 6, &RULE).unwrap().unwrap() < 0.0);
        // Too little history, and no such day.
        assert_eq!(day_multiple(&closes, 4, &RULE).unwrap(), None);
        assert_eq!(day_multiple(&closes, 0, &RULE).unwrap(), None);
        assert!(day_multiple(&closes, 7, &RULE).is_err());
    }

    const LIMITS: ReasonRule = ReasonRule {
        big: 3.0,
        push: 0.5,
        quiet: 1.0,
        standing_share: 0.2,
    };

    #[test]
    fn other_markets_speak_for_or_against_a_reason() {
        use Expected::{Down, Quiet, Up};
        let markets = [
            (Up, 3.0),
            (Up, 0.5),
            (Down, 0.5),
            (Down, 0.49),
            (Quiet, -0.99),
            (Quiet, 1.0),
            (Down, 3.0),
        ];
        let (seen, standing) =
            weigh_reason(Order::Before, None, &markets, Some((10, 0)), &LIMITS).unwrap();
        use Seen::{Against, Agrees, Flat, MadeTheMove};
        assert_eq!(
            seen,
            [MadeTheMove, Agrees, Against, Flat, Agrees, Against, Against]
        );
        assert_eq!(standing, Standing::Strained);
    }

    #[test]
    fn only_time_or_a_false_price_rules_a_reason_out_and_nothing_proves_it() {
        use Expected::Up;
        let ask = |order, multiple, quiet| {
            weigh_reason(order, None, &[(Up, multiple)], quiet, &LIMITS)
                .unwrap()
                .1
        };
        let rare = Some((10, 2));
        assert_eq!(ask(Order::Before, 1.0, rare), Standing::HoldsSoFar);
        assert_eq!(ask(Order::After, 1.0, rare), Standing::RuledOut);
        assert_eq!(ask(Order::After, -1.0, rare), Standing::RuledOut);
        assert_eq!(ask(Order::Before, -1.0, rare), Standing::Strained);
        assert_eq!(ask(Order::Unknown, 1.0, rare), Standing::Open);
        let no_such_move = weigh_reason(Order::Before, Some(false), &[(Up, 1.0)], rare, &LIMITS);
        assert_eq!(no_such_move.unwrap().1, Standing::RuledOut);
        // The market the reason was told for is no evidence for it.
        assert_eq!(ask(Order::Before, 4.0, rare), Standing::Open);
        // In the news on too many quiet days, or nobody looked.
        assert_eq!(ask(Order::Before, 1.0, Some((10, 3))), Standing::Open);
        assert_eq!(ask(Order::Before, 1.0, None), Standing::Open);
        assert!(weigh_reason(Order::Before, None, &[(Up, f64::NAN)], None, &LIMITS).is_err());
        assert!(weigh_reason(Order::Before, None, &[], Some((0, 0)), &LIMITS).is_err());
        let upside_down = ReasonRule {
            push: 4.0,
            ..LIMITS
        };
        assert!(weigh_reason(Order::Before, None, &[], None, &upside_down).is_err());
    }

    #[test]
    fn a_second_price_shows_whether_the_move_was_real() {
        // The second price moves half as much, day by day, and shares the last move or not.
        let steps = [0.01, -0.02, 0.03, -0.01, 0.0, -0.1];
        let path = |scale: f64, last: f64| -> Vec<f64> {
            let mut level: f64 = 0.0;
            let mut out = vec![1.0];
            for (i, s) in steps.iter().enumerate() {
                level += if i == 5 { last } else { s * scale };
                out.push(level.exp());
            }
            out
        };
        let ours = path(1.0, -0.1);
        let share = |last| {
            carried_share(&ours, &path(0.5, last), 6, 5, 5, 0.8)
                .unwrap()
                .unwrap()
        };
        assert!((share(-0.05) - 1.0).abs() < 1e-12);
        assert!(share(0.0).abs() < 1e-12);
        assert!(share(0.01) < 0.0);
        assert_eq!(carried_share(&ours, &ours, 5, 5, 5, 0.8).unwrap(), None);
        assert_eq!(carried_share(&ours, &[1.0; 7], 6, 5, 5, 0.8).unwrap(), None);
        // It moves the other way on most days: not the same thing, so it can't tell.
        let stranger = path(-1.0, 0.0);
        assert_eq!(carried_share(&ours, &stranger, 6, 5, 5, 0.8).unwrap(), None);
        assert!(carried_share(&ours, &ours, 7, 5, 5, 0.8).is_err());
        assert!(carried_share(&ours, &ours[1..], 5, 5, 5, 0.8).is_err());
    }
}
