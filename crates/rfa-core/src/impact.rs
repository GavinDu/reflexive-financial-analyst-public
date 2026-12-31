//! How the effect of one kind of event on several markets grows and fades, day by day.
//!
//! No list of horizons. Every day after the news is measured, events whose days overlap are
//! separated from each other, and the markets share one path in time with a size of their
//! own. From that path come the day of fastest change, the peak, what is left at the end,
//! and the fastest stretch that could still be traded.
//!
//! The fastest stretch is only known afterwards, so `walk` picks it from earlier events and
//! takes the next one with it. `measure` does all of it again on the same calendar slid in
//! time, so the search for a good stretch is paid for. Nothing here draws at random.

use crate::{CoreError, np_sum, sample_std};

/// A day of an event that the other days explain this well can't be told apart from them.
const LEAST_OWN_SHARE: f64 = 0.05;

/// Daily moves of each market beyond what the broad market explains, sessions by markets.
#[derive(Debug, Clone, PartialEq)]
pub struct Excess {
    pub sessions: usize,
    pub markets: usize,
    /// The first session that can be judged. Everything before it is zero.
    pub first: usize,
    /// Return minus beta times the broad market.
    pub extra: Vec<f64>,
    /// The same in units of the market's own normal daily move.
    pub scaled: Vec<f64>,
    pub beta: Vec<f64>,
    pub normal: Vec<f64>,
}

/// Beta and the normal move of a session come from the `window` sessions before it only.
pub fn excess_moves(
    closes: &[f64],
    broad: &[f64],
    markets: usize,
    window: usize,
) -> Result<Excess, CoreError> {
    let sessions = broad.len();
    if markets == 0 || closes.len() != sessions * markets {
        return Err(CoreError("closes must be sessions by markets"));
    }
    if window < 20 || sessions < window + 2 {
        return Err(CoreError("too few sessions for this window"));
    }
    if closes
        .iter()
        .chain(broad)
        .any(|c| !(c.is_finite() && *c > 0.0))
    {
        return Err(CoreError("closes must be positive numbers"));
    }
    let change = |now: f64, before: f64| now / before - 1.0;
    let wide: Vec<f64> = (1..sessions)
        .map(|i| change(broad[i], broad[i - 1]))
        .collect();
    let first = window + 1;
    let mut out = Excess {
        sessions,
        markets,
        first,
        extra: vec![0.0; closes.len()],
        scaled: vec![0.0; closes.len()],
        beta: vec![0.0; closes.len()],
        normal: vec![0.0; closes.len()],
    };
    for m in 0..markets {
        let own: Vec<f64> = (1..sessions)
            .map(|i| change(closes[i * markets + m], closes[(i - 1) * markets + m]))
            .collect();
        for i in first..sessions {
            let (x, y) = (&wide[i - 1 - window..i - 1], &own[i - 1 - window..i - 1]);
            let (mx, my) = (np_sum(x) / window as f64, np_sum(y) / window as f64);
            let dot = |a: &[f64], ma: f64, b: &[f64], mb: f64| -> f64 {
                a.iter().zip(b).map(|(a, b)| (a - ma) * (b - mb)).sum()
            };
            let spread = dot(x, mx, x, mx);
            let beta = if spread > 0.0 {
                dot(x, mx, y, my) / spread
            } else {
                0.0
            };
            let rest: Vec<f64> = x.iter().zip(y).map(|(x, y)| y - beta * x).collect();
            let normal = sample_std(&rest);
            if normal <= 1e-12 {
                return Err(CoreError(
                    "a market never moved by itself, so it can't be scaled",
                ));
            }
            let at = i * markets + m;
            out.extra[at] = own[i - 1] - beta * wide[i - 1];
            out.scaled[at] = out.extra[at] / normal;
            out.beta[at] = beta;
            out.normal[at] = normal;
        }
    }
    Ok(out)
}

/// The effect of each day after an event, days 0 to `last_day` by markets, in normal daily
/// moves, for the first kind of `kinds`. The other kinds are there to be separated from it.
///
/// Least squares over all sessions up to `upto`, with the ordinary drift taken out. When no
/// days overlap this is the plain average over the events. `None` when some day was never
/// seen or can't be told apart from the days of other events.
pub fn daily_effect(
    excess: &Excess,
    kinds: &[Vec<usize>],
    last_day: usize,
    upto: usize,
) -> Option<Vec<f64>> {
    let mut totals = vec![0.0; excess.markets];
    add_sessions(excess, excess.first, upto, &mut totals);
    effect_given_totals(excess, kinds, last_day, upto, &totals)
}

/// Add the scaled moves of the sessions from `from` to `to` to a total for each market.
fn add_sessions(excess: &Excess, from: usize, to: usize, totals: &mut [f64]) {
    for session in from..=to {
        for (m, total) in totals.iter_mut().enumerate() {
            *total += excess.scaled[session * excess.markets + m];
        }
    }
}

fn effect_given_totals(
    excess: &Excess,
    kinds: &[Vec<usize>],
    last_day: usize,
    upto: usize,
    totals: &[f64],
) -> Option<Vec<f64>> {
    let (days, markets) = (last_day + 1, excess.markets);
    let sessions = (upto + 1).checked_sub(excess.first)?;
    let mut hits: Vec<(usize, usize)> = Vec::new();
    for (k, events) in kinds.iter().enumerate() {
        for &event in events {
            for day in 0..days {
                let session = event + day;
                if session >= excess.first && session <= upto {
                    hits.push((session, k * days + day));
                }
            }
        }
    }
    hits.sort_unstable();
    hits.dedup();
    let mut seen = vec![0.0; kinds.len() * days];
    for &(_, c) in &hits {
        seen[c] += 1.0;
    }
    if seen[..days].contains(&0.0) {
        return None;
    }
    // Days of other kinds that have not happened yet say nothing.
    let place: Vec<Option<usize>> = seen
        .iter()
        .scan(0, |next, &n| {
            Some((n > 0.0).then(|| {
                *next += 1;
                *next - 1
            }))
        })
        .collect();
    let used: Vec<f64> = seen.iter().copied().filter(|&n| n > 0.0).collect();
    let size = used.len();
    let all = sessions as f64;
    let mut gram = vec![0.0; size * size];
    let mut right = vec![0.0; size * markets];
    for i in 0..size {
        for j in 0..size {
            gram[i * size + j] = -used[i] * used[j] / all;
        }
        for m in 0..markets {
            right[i * markets + m] = -used[i] * totals[m] / all;
        }
    }
    for group in hits.chunk_by(|a, b| a.0 == b.0) {
        let row = &excess.scaled[group[0].0 * markets..(group[0].0 + 1) * markets];
        for &(_, a) in group {
            let i = place[a].expect("seen");
            for &(_, b) in group {
                gram[i * size + place[b].expect("seen")] += 1.0;
            }
            for (m, value) in row.iter().enumerate() {
                right[i * markets + m] += value;
            }
        }
    }
    solve(&mut gram, &mut right, size, markets)?;
    right.truncate(days * markets);
    Some(right)
}

/// Cholesky in place: `right` becomes the solution. `None` when a column is nearly made of
/// the others.
fn solve(gram: &mut [f64], right: &mut [f64], size: usize, wide: usize) -> Option<()> {
    for j in 0..size {
        let whole = gram[j * size + j];
        let mut own = whole;
        for k in 0..j {
            own -= gram[j * size + k] * gram[j * size + k];
        }
        if whole <= 0.0 || own < LEAST_OWN_SHARE * whole {
            return None;
        }
        let root = own.sqrt();
        gram[j * size + j] = root;
        for i in j + 1..size {
            let mut value = gram[i * size + j];
            for k in 0..j {
                value -= gram[i * size + k] * gram[j * size + k];
            }
            gram[i * size + j] = value / root;
        }
    }
    for w in 0..wide {
        for i in 0..size {
            let mut value = right[i * wide + w];
            for k in 0..i {
                value -= gram[i * size + k] * right[k * wide + w];
            }
            right[i * wide + w] = value / gram[i * size + i];
        }
        for i in (0..size).rev() {
            let mut value = right[i * wide + w];
            for k in i + 1..size {
                value -= gram[k * size + i] * right[k * wide + w];
            }
            right[i * wide + w] = value / gram[i * size + i];
        }
    }
    Some(())
}

/// A run of days after the news over which the effect changes. You are in from the close of
/// the day before `from` to the close of `to`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stretch {
    pub from: usize,
    pub to: usize,
    /// The change over it divided by the root of its length: a short sharp change and a
    /// long slow one are held to the same standard.
    pub strength: f64,
    /// Which way the shared path goes, 1 or -1.
    pub way: f64,
}

/// One path in time shared by all markets, and how strongly each market follows it.
#[derive(Debug, Clone, PartialEq)]
pub struct Curve {
    /// Squares add up to 1. The largest is positive.
    pub sizes: Vec<f64>,
    /// Change on each day after the news, in normal daily moves.
    pub daily: Vec<f64>,
    /// The part of all daily changes that one shared path explains, 0 to 1. It is 1 when
    /// the markets move exactly in proportion.
    pub in_step: f64,
    /// The day of the largest change, and the day the effect is largest.
    pub fastest: usize,
    pub peak: usize,
    pub peak_level: f64,
    pub end_level: f64,
    /// The first day after the peak with half of it or less left.
    pub half_gone: Option<usize>,
    pub stretch: Stretch,
}

/// `shortest` is the fewest days a stretch may have, because one day of an average over a
/// few events is mostly noise. A stretch starts on day 1 at the earliest: day 0 is over
/// before anyone can act at its close.
pub fn curve(effect: &[f64], markets: usize, shortest: usize) -> Result<Curve, CoreError> {
    let days = effect.len() / markets.max(1);
    if markets == 0 || days * markets != effect.len() || shortest == 0 || days < shortest + 1 {
        return Err(CoreError("too few days for the shortest stretch"));
    }
    let (sizes, in_step) = shared_sizes(effect, markets);
    let daily: Vec<f64> = effect
        .chunks_exact(markets)
        .map(|row| row.iter().zip(&sizes).map(|(e, s)| e * s).sum())
        .collect();
    let mut level = Vec::with_capacity(days);
    let mut sum = 0.0;
    for change in &daily {
        sum += change;
        level.push(sum);
    }
    let largest = |values: &[f64]| -> usize {
        (0..values.len()).fold(0, |best, i| {
            if values[i].abs() > values[best].abs() {
                i
            } else {
                best
            }
        })
    };
    let peak = largest(&level);
    let half_gone = (peak + 1..days).find(|&d| level[d] / level[peak] <= 0.5);
    let mut stretch = Stretch {
        from: 1,
        to: shortest,
        strength: -1.0,
        way: 1.0,
    };
    for from in 1..=days - shortest {
        for to in from + shortest - 1..days {
            let change = level[to] - level[from - 1];
            let strength = change.abs() / ((to - from + 1) as f64).sqrt();
            if strength > stretch.strength {
                stretch = Stretch {
                    from,
                    to,
                    strength,
                    way: if change < 0.0 { -1.0 } else { 1.0 },
                };
            }
        }
    }
    Ok(Curve {
        fastest: largest(&daily),
        peak,
        peak_level: level[peak],
        end_level: level[days - 1],
        half_gone,
        stretch,
        sizes,
        daily,
        in_step,
    })
}

/// The leading direction of the markets over the days, by repeated multiplication, and its
/// share of the total.
fn shared_sizes(effect: &[f64], markets: usize) -> (Vec<f64>, f64) {
    let mut cross = vec![0.0; markets * markets];
    for row in effect.chunks_exact(markets) {
        for i in 0..markets {
            for j in 0..markets {
                cross[i * markets + j] += row[i] * row[j];
            }
        }
    }
    let total: f64 = (0..markets).map(|i| cross[i * markets + i]).sum();
    let widest = (0..markets).fold(0, |best, i| {
        if cross[i * markets + i] > cross[best * markets + best] {
            i
        } else {
            best
        }
    });
    let mut sizes = vec![0.0; markets];
    sizes[widest] = 1.0;
    if total <= 0.0 {
        return (sizes, 0.0);
    }
    let mut lead = 0.0;
    for _ in 0..500 {
        let next: Vec<f64> = cross
            .chunks_exact(markets)
            .map(|row| row.iter().zip(&sizes).map(|(c, s)| c * s).sum())
            .collect();
        let length = next.iter().map(|v| v * v).sum::<f64>().sqrt();
        let moved: f64 = next
            .iter()
            .zip(&sizes)
            .map(|(n, s)| (n / length - s).abs())
            .sum();
        sizes = next.iter().map(|v| v / length).collect();
        lead = length;
        if moved < 1e-12 {
            break;
        }
    }
    let widest = (0..markets).fold(0, |best, i| {
        if sizes[i].abs() > sizes[best].abs() {
            i
        } else {
            best
        }
    });
    if sizes[widest] < 0.0 {
        sizes.iter_mut().for_each(|s| *s = -*s);
    }
    (sizes, (lead / total).min(1.0))
}

/// Everything that is set before a result is seen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactRule {
    /// The last day after the news that is measured.
    pub last_day: usize,
    pub shortest: usize,
    /// Earlier events, with all their days over, needed before one is traded.
    pub least_past: usize,
    /// The expected gain is pulled towards zero as if by this many events without one.
    pub shrink: f64,
    /// Cost of buying or selling, as a share of the amount, for each side.
    pub cost: f64,
    /// Sessions the old fixed way would hold, shown next to the stretch.
    pub fixed_hold: usize,
}

/// The next event, taken with what the earlier ones taught.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Taken {
    /// Session of day 0.
    pub event: usize,
    pub stretch: Stretch,
    /// Gain expected before costs, for one unit held in all markets together.
    pub expected: f64,
    pub cost: f64,
    /// Gain after costs. Zero when the expected gain didn't cover the cost and it stayed out.
    pub net: f64,
    pub entered: bool,
    /// Gain after costs of holding the same markets for `fixed_hold` sessions instead.
    pub fixed_net: f64,
}

/// Go through the events in order. Each sees only sessions up to the close of its own day 0.
///
/// Markets are held in proportion to how strongly they follow the shared path, less of a
/// restless one, one unit in all, with the broad market sold against them. An event that
/// comes while the last one is still held is passed over.
pub fn walk(excess: &Excess, kinds: &[Vec<usize>], rule: &ImpactRule) -> Vec<Taken> {
    let markets = excess.markets;
    let mut out = Vec::new();
    let mut busy = 0;
    let furthest = rule.last_day.max(rule.fixed_hold);
    let mut totals = vec![0.0; markets];
    let mut counted = excess.first;
    for &event in &kinds[0] {
        let past = kinds[0]
            .iter()
            .filter(|&&e| e >= excess.first && e + rule.last_day <= event)
            .count();
        if event < busy || past < rule.least_past || event + furthest >= excess.sessions {
            continue;
        }
        let known: Vec<Vec<usize>> = kinds
            .iter()
            .map(|k| k.iter().copied().filter(|&e| e <= event).collect())
            .collect();
        add_sessions(excess, counted, event, &mut totals);
        counted = event + 1;
        let Some(effect) = effect_given_totals(excess, &known, rule.last_day, event, &totals)
        else {
            continue;
        };
        let Ok(found) = curve(&effect, markets, rule.shortest) else {
            continue;
        };
        let normal = &excess.normal[event * markets..(event + 1) * markets];
        let beta = &excess.beta[event * markets..(event + 1) * markets];
        let raw: Vec<f64> = found.sizes.iter().zip(normal).map(|(s, n)| s / n).collect();
        let whole: f64 = raw.iter().map(|w| w.abs()).sum();
        let gain = |from: usize, to: usize, way: f64| -> f64 {
            (event + from..=event + to)
                .map(|s| {
                    let row = &excess.extra[s * markets..(s + 1) * markets];
                    raw.iter().zip(row).map(|(w, e)| w * e).sum::<f64>()
                })
                .sum::<f64>()
                * way
                / whole
        };
        let hedge: f64 = raw.iter().zip(beta).map(|(w, b)| w * b).sum::<f64>() / whole;
        let cost = 2.0 * rule.cost * (1.0 + hedge.abs());
        let s = found.stretch;
        let seen: f64 = (s.from..=s.to)
            .map(|d| {
                let row = &effect[d * markets..(d + 1) * markets];
                raw.iter()
                    .zip(row)
                    .zip(normal)
                    .map(|((w, e), n)| w * e * n)
                    .sum::<f64>()
            })
            .sum::<f64>()
            * s.way
            / whole;
        let expected = seen * past as f64 / (past as f64 + rule.shrink);
        let entered = expected > cost;
        let early: f64 = found.daily[1..=rule.fixed_hold.min(rule.last_day)]
            .iter()
            .sum();
        out.push(Taken {
            event,
            stretch: s,
            expected,
            cost,
            net: if entered {
                gain(s.from, s.to, s.way) - cost
            } else {
                0.0
            },
            entered,
            fixed_net: gain(1, rule.fixed_hold, if early < 0.0 { -1.0 } else { 1.0 }) - cost,
        });
        if entered {
            busy = event + s.to;
        }
    }
    out
}

/// Average gain in units of its own uncertainty. Zero when too few events were entered.
pub fn edge(taken: &[Taken]) -> f64 {
    let nets: Vec<f64> = taken.iter().map(|t| t.net).collect();
    if nets.len() < 2 {
        return 0.0;
    }
    let spread = sample_std(&nets);
    if spread <= 0.0 {
        return 0.0;
    }
    np_sum(&nets) / nets.len() as f64 / spread * (nets.len() as f64).sqrt()
}

/// What is compared with chance: size of the effect at its peak and at the end, the fastest
/// stretch, how far the markets move in step, and the gain on events not yet seen.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Marks {
    pub peak: f64,
    pub end: f64,
    pub strength: f64,
    pub in_step: f64,
    pub edge: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Measured {
    pub curve: Curve,
    pub taken: Vec<Taken>,
    pub marks: Marks,
    /// The same marks for the calendar slid by each shift that could be measured.
    pub slid: Vec<Marks>,
}

/// What became of an effect over the measured days.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Course {
    /// Chance alone gives an effect this large often enough.
    NoClearEffect,
    /// Still there on the last day.
    Lasts,
    /// Clear at its peak, and half or more of it gone by the last day.
    Fades,
    /// Clear at its peak, but the days measured don't say which.
    Undecided,
}

pub fn course(
    peak_chance: f64,
    end_chance: f64,
    left: f64,
    alpha: f64,
) -> Result<Course, CoreError> {
    if ![peak_chance, end_chance, alpha]
        .iter()
        .all(|p| (0.0..=1.0).contains(p))
        || !left.is_finite()
    {
        return Err(CoreError("chances must lie in [0, 1]"));
    }
    Ok(if peak_chance > alpha {
        Course::NoClearEffect
    } else if end_chance <= alpha {
        Course::Lasts
    } else if left <= 0.5 {
        Course::Fades
    } else {
        Course::Undecided
    })
}

impl Measured {
    /// How often a slid calendar gives at least as much, for each mark.
    pub fn chances(&self) -> Marks {
        let chance = |mark: fn(&Marks) -> f64| -> f64 {
            let own = mark(&self.marks);
            let reached = self.slid.iter().filter(|m| mark(m) >= own).count();
            (1 + reached) as f64 / (1 + self.slid.len()) as f64
        };
        Marks {
            peak: chance(|m| m.peak),
            end: chance(|m| m.end),
            strength: chance(|m| m.strength),
            in_step: chance(|m| m.in_step),
            edge: chance(|m| m.edge),
        }
    }
}

/// Measure the first kind of `kinds`, and again with its calendar slid by each of `shifts`
/// sessions, wrapping round at the end. A slide keeps the gaps between the events, so runs
/// of events can't pass for evidence. The other kinds stay where they are.
pub fn measure(
    excess: &Excess,
    kinds: &[Vec<usize>],
    rule: &ImpactRule,
    shifts: &[usize],
) -> Result<Option<Measured>, CoreError> {
    let span = excess.sessions.saturating_sub(excess.first);
    let sound = |x: f64| x.is_finite() && x >= 0.0;
    if rule.shortest == 0
        || rule.last_day < rule.shortest
        || rule.fixed_hold == 0
        || rule.fixed_hold > rule.last_day
        || rule.least_past < 2
        || !sound(rule.shrink)
        || !sound(rule.cost)
    {
        return Err(CoreError("invalid impact rule"));
    }
    if kinds.is_empty()
        || kinds.iter().any(|k| {
            k.windows(2).any(|w| w[0] >= w[1]) || k.last().is_some_and(|&e| e >= excess.sessions)
        })
    {
        return Err(CoreError(
            "each kind needs its sessions once, in order, inside the prices",
        ));
    }
    if shifts.iter().any(|&s| s >= span) {
        return Err(CoreError("a slide must be shorter than the history"));
    }
    let run = |kinds: &[Vec<usize>]| -> Option<(Curve, Vec<Taken>, Marks)> {
        let effect = daily_effect(excess, kinds, rule.last_day, excess.sessions - 1)?;
        let found = curve(&effect, excess.markets, rule.shortest).ok()?;
        let taken = walk(excess, kinds, rule);
        let marks = Marks {
            peak: found.peak_level.abs(),
            end: found.end_level.abs(),
            strength: found.stretch.strength,
            in_step: found.in_step,
            edge: edge(&taken),
        };
        Some((found, taken, marks))
    };
    let mut inside = kinds.to_vec();
    inside
        .iter_mut()
        .for_each(|k| k.retain(|&e| e >= excess.first));
    let Some((curve, taken, marks)) = run(&inside) else {
        return Ok(None);
    };
    let mut slid = Vec::with_capacity(shifts.len());
    let mut moved = inside.clone();
    for &shift in shifts {
        moved[0] = inside[0]
            .iter()
            .map(|&e| excess.first + (e - excess.first + shift) % span)
            .collect();
        moved[0].sort_unstable();
        if let Some((_, _, m)) = run(&moved) {
            slid.push(m);
        }
    }
    Ok(Some(Measured {
        curve,
        taken,
        marks,
        slid,
    }))
}

/// How much of a one-day shock is still in the price some sessions later: 1 when the price
/// stayed at the new level, 0 when it came all the way back, above 1 when it went further
/// the same way.
pub fn shock_kept(before: f64, after: f64, later: f64) -> Result<f64, CoreError> {
    if [before, after, later]
        .iter()
        .any(|p| !(p.is_finite() && *p > 0.0))
        || before == after
    {
        return Err(CoreError("a shock needs two different positive prices"));
    }
    Ok((later - before) / (after - before))
}

/// What happened after a shock, from what was kept of it 5 and, if known, 20 sessions later.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum After {
    /// Most of it was taken back.
    Absorbed,
    /// The price stayed near the new level.
    Persisted,
    /// It went on in the same direction by more than 1.2 times the shock.
    Amplified,
}

pub fn after_shock(kept_5: f64, kept_20: Option<f64>) -> Result<After, CoreError> {
    if !kept_5.is_finite() || kept_20.is_some_and(|k| !k.is_finite()) {
        return Err(CoreError("what was kept of a shock must be a number"));
    }
    let last = kept_20.unwrap_or(kept_5);
    Ok(if kept_5.max(last) > 2.2 {
        After::Amplified
    } else if last < 0.5 {
        After::Absorbed
    } else {
        After::Persisted
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prices of one session a row, from daily moves written by hand.
    fn excess(rows: &[Vec<f64>]) -> Excess {
        let markets = rows[0].len();
        let scaled: Vec<f64> = rows.concat();
        Excess {
            sessions: rows.len(),
            markets,
            first: 0,
            extra: scaled.iter().map(|x| x * 0.01).collect(),
            beta: vec![0.0; scaled.len()],
            normal: vec![0.01; scaled.len()],
            scaled,
        }
    }

    /// `events` at days, each adding `path` times each market's size.
    fn planted(sessions: usize, events: &[usize], path: &[f64], sizes: &[f64]) -> Excess {
        let mut rows = vec![vec![0.0; sizes.len()]; sessions];
        for &e in events {
            for (d, p) in path.iter().enumerate() {
                if e + d < sessions {
                    for (m, s) in sizes.iter().enumerate() {
                        rows[e + d][m] += p * s;
                    }
                }
            }
        }
        excess(&rows)
    }

    #[test]
    fn overlapping_events_are_taken_apart() {
        let path = [1.0, 0.5, 0.25, 0.0];
        // The second event of each pair comes two days after the first.
        let events = vec![10, 12, 40, 42, 70, 73, 100];
        let data = planted(130, &events, &path, &[2.0, -1.0]);
        let effect = daily_effect(&data, &[events], 3, 129).unwrap();
        // The ordinary drift is taken out by the intercept, so the path comes back exact.
        for (d, p) in path.iter().enumerate() {
            assert!((effect[2 * d] - 2.0 * p).abs() < 1e-9, "{effect:?}");
            assert!((effect[2 * d + 1] + p).abs() < 1e-9);
        }
    }

    #[test]
    fn another_kind_on_the_same_days_cannot_be_told_apart() {
        let events = vec![10, 40, 70];
        let data = planted(100, &events, &[1.0, 1.0], &[1.0]);
        let twice = [events.clone(), events.clone()];
        assert_eq!(daily_effect(&data, &twice, 1, 99), None);
        assert!(daily_effect(&data, &twice[..1], 1, 99).is_some());
        // A day that was never seen has no effect to report.
        assert_eq!(daily_effect(&data, &twice[..1], 1, 10), None);
    }

    #[test]
    fn markets_in_proportion_share_one_path() {
        let path = [0.5, 1.0, 1.0, 0.5, -1.0, -1.0, -1.0];
        let sizes = [0.6, -0.8];
        let effect: Vec<f64> = path
            .iter()
            .flat_map(|p| sizes.iter().map(move |s| p * s))
            .collect();
        let c = curve(&effect, 2, 2).unwrap();
        assert!((c.in_step - 1.0).abs() < 1e-9);
        // The largest size is positive, so the path is seen from that market.
        assert!((c.sizes[1] - 0.8).abs() < 1e-9 && (c.sizes[0] + 0.6).abs() < 1e-9);
        assert_eq!((c.peak, c.half_gone), (3, Some(5)));
        assert!((c.peak_level + 3.0).abs() < 1e-9 && c.end_level.abs() < 1e-9);
        // Day 0 is over before anyone can act, so the stretch starts later. The fade is
        // the fastest: 3 in 3 days.
        assert_eq!((c.stretch.from, c.stretch.to, c.stretch.way), (4, 6, 1.0));
    }

    #[test]
    fn markets_out_of_step_do_not_share_one_path() {
        let c = curve(&[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0], 2, 1).unwrap();
        assert!((c.in_step - 0.5).abs() < 1e-9);
    }

    const RULE: ImpactRule = ImpactRule {
        last_day: 4,
        shortest: 2,
        least_past: 3,
        shrink: 0.0,
        cost: 0.0005,
        fixed_hold: 2,
    };

    #[test]
    fn the_next_event_is_taken_with_the_earlier_ones_only() {
        let events: Vec<usize> = (1..9).map(|i| i * 20).collect();
        let mut data = planted(200, &events, &[2.0, 0.0, 1.0, 1.0, 0.0], &[1.0]);
        let taken = walk(&data, std::slice::from_ref(&events), &RULE);
        assert_eq!(taken.len(), 5);
        for t in &taken {
            // Days 2 and 3 rise by one normal move each; day 0 is not counted as a gain.
            assert_eq!((t.stretch.from, t.stretch.to, t.entered), (2, 3, true));
            assert!((t.net - (0.02 - 0.001)).abs() < 1e-4, "{t:?}");
            assert!((t.fixed_net - (0.01 - 0.001)).abs() < 1e-4);
        }
        // What happens after an event can't change how it was taken.
        for s in 81..200 {
            data.scaled[s] += 3.0;
            data.extra[s] += 0.03;
        }
        let again = walk(&data, &[events], &RULE);
        assert_eq!(again[0].stretch, taken[0].stretch);
        assert_eq!(again[0].expected, taken[0].expected);
        assert!(again[0].net > taken[0].net);
    }

    #[test]
    fn a_gain_smaller_than_the_cost_is_left_alone() {
        let events: Vec<usize> = (1..9).map(|i| i * 20).collect();
        let data = planted(200, &events, &[5.0, 0.0, 0.01, 0.01, 0.0], &[1.0]);
        let taken = walk(&data, &[events], &RULE);
        assert!(!taken.is_empty() && taken.iter().all(|t| !t.entered && t.net == 0.0));
        assert_eq!(edge(&taken), 0.0);
    }

    #[test]
    fn sliding_the_calendar_loses_the_effect() {
        let events: Vec<usize> = (1..12).map(|i| i * 17).collect();
        let mut data = planted(230, &events, &[1.0, 1.0, 1.0, 0.0, 0.0], &[1.0, 0.5]);
        // A small regular wobble, so that no market stands still.
        for (i, v) in data.scaled.iter_mut().enumerate() {
            let wobble = [0.3, -0.2, 0.1, -0.4, 0.2, 0.1, -0.1][i % 7];
            *v += wobble;
            data.extra[i] += 0.01 * wobble;
        }
        let shifts: Vec<usize> = (5..12).collect();
        let m = measure(&data, &[events], &RULE, &shifts).unwrap().unwrap();
        assert_eq!(m.slid.len(), 7);
        assert!(m.slid.iter().all(|s| s.peak < m.marks.peak));
        assert!(m.marks.end > 0.8 * m.marks.peak);
        assert_eq!(m.chances().peak, 1.0 / 8.0);
        assert!(measure(&data, &[vec![5, 5]], &RULE, &[]).is_err());
        assert!(measure(&data, &[vec![5, 230]], &RULE, &[]).is_err());
        assert!(measure(&data, &[vec![5]], &RULE, &[230]).is_err());
        assert_eq!(measure(&data, &[vec![]], &RULE, &[]).unwrap(), None);
    }

    #[test]
    fn beta_and_the_normal_move_use_earlier_sessions_only() {
        let broad: Vec<f64> = (0..40)
            .scan(100.0, |p, i| {
                *p *= 1.0 + [0.01, -0.02, 0.015, -0.005][i % 4];
                Some(*p)
            })
            .collect();
        let mut own: Vec<f64> = Vec::new();
        let mut price = 50.0;
        for i in 0..40 {
            let wide = if i == 0 {
                0.0
            } else {
                broad[i] / broad[i - 1] - 1.0
            };
            price *= 1.0 + 1.5 * wide + [0.002, -0.001, -0.001][i % 3];
            own.push(price);
        }
        let e = excess_moves(&own, &broad, 1, 24).unwrap();
        assert_eq!(e.first, 25);
        assert!((e.beta[30] - 1.5).abs() < 0.05, "{}", e.beta[30]);
        let mut later = own.clone();
        later[31..].iter_mut().for_each(|p| *p *= 1.5);
        let changed = excess_moves(&later, &broad, 1, 24).unwrap();
        assert_eq!(changed.beta[..=31], e.beta[..=31]);
        assert_eq!(changed.scaled[..31], e.scaled[..31]);
        assert!(changed.scaled[31] > e.scaled[31]);
        assert!(excess_moves(&own, &broad[..39], 1, 24).is_err());
        assert!(excess_moves(&vec![1.0; 40], &broad, 1, 24).is_err());
    }

    #[test]
    fn the_course_needs_a_clear_peak_first() {
        assert_eq!(course(0.2, 0.01, 1.0, 0.05).unwrap(), Course::NoClearEffect);
        assert_eq!(course(0.01, 0.01, 0.4, 0.05).unwrap(), Course::Lasts);
        assert_eq!(course(0.01, 0.2, -0.3, 0.05).unwrap(), Course::Fades);
        assert_eq!(course(0.01, 0.2, 0.8, 0.05).unwrap(), Course::Undecided);
        assert!(course(1.2, 0.2, 0.8, 0.05).is_err());
    }

    #[test]
    fn a_reversed_shock_is_not_a_kept_one() {
        assert_eq!(shock_kept(100.0, 97.0, 97.0).unwrap(), 1.0);
        assert_eq!(shock_kept(100.0, 97.0, 100.0).unwrap(), 0.0);
        assert_eq!(shock_kept(100.0, 97.0, 94.0).unwrap(), 2.0);
        assert!(shock_kept(100.0, 97.0, 104.0).unwrap() < 0.0);
        assert!(shock_kept(100.0, 100.0, 97.0).is_err());
        assert_eq!(after_shock(0.0, None).unwrap(), After::Absorbed);
        assert_eq!(after_shock(-1.5, Some(-1.0)).unwrap(), After::Absorbed);
        assert_eq!(after_shock(1.0, Some(0.2)).unwrap(), After::Absorbed);
        assert_eq!(after_shock(1.0, Some(1.1)).unwrap(), After::Persisted);
        assert_eq!(after_shock(1.0, Some(2.3)).unwrap(), After::Amplified);
        assert!(after_shock(f64::NAN, None).is_err());
    }
}
