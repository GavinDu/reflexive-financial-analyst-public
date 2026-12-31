//! Numerical primitives for portfolio backtests, and the rules that judge them.

use std::error::Error;
use std::fmt;

pub mod accounts;
pub mod allocation;
pub mod causes;
pub mod impact;
mod statistics;
pub use statistics::*;

/// An invalid input to a core calculation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreError(&'static str);

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl Error for CoreError {}

/// Calculate portfolio gross returns and one-way turnover from row-major panels.
///
/// Weights are aligned to the close panel and missing weights are treated as
/// zero. A row of weights earns the next row's price return. Missing price
/// returns contribute zero. The first row has zero gross return and turnover.
///
/// Both sums add up in the order the Python reference does, so the results are
/// the same floats: gross column by column, turnover pairwise ([`np_sum`]).
pub fn portfolio_series(
    weights: &[f64],
    close: &[f64],
    rows: usize,
    cols: usize,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or(CoreError("rows * cols overflows usize"))?;
    if weights.len() != expected || close.len() != expected {
        return Err(CoreError(
            "weights and close must each have rows * cols elements",
        ));
    }

    let mut gross = vec![0.0; rows];
    let mut turnover = vec![0.0; rows];
    let mut changes = vec![0.0; cols];

    for row in 0..rows {
        let mut gross_sum = 0.0;
        for col in 0..cols {
            let idx = row * cols + col;
            // Held weight earns this row: weights shifted by one, first row zero.
            let previous_weight = if row == 0 || weights[(row - 1) * cols + col].is_nan() {
                0.0
            } else {
                weights[(row - 1) * cols + col]
            };
            // Previous held weight, for turnover = |held.diff()|; held[-1] is zero.
            let previous_held = if row <= 1 || weights[(row - 2) * cols + col].is_nan() {
                0.0
            } else {
                weights[(row - 2) * cols + col]
            };
            let previous_close = if row == 0 {
                close[idx]
            } else {
                close[(row - 1) * cols + col]
            };
            let current_close = close[idx];
            let change = current_close / previous_close - 1.0;
            let asset_return = if change.is_nan() { 0.0 } else { change };

            let contribution = previous_weight * asset_return;
            if !contribution.is_nan() {
                gross_sum += contribution;
            }
            changes[col] = (previous_weight - previous_held).abs();
        }
        gross[row] = gross_sum;
        turnover[row] = np_sum(&changes);
    }

    Ok((gross, turnover))
}

/// Apply proportional transaction costs, with cost_bps in basis points.
pub fn net_returns(gross: &[f64], turnover: &[f64], cost_bps: f64) -> Result<Vec<f64>, CoreError> {
    if gross.len() != turnover.len() {
        return Err(CoreError("gross and turnover must have equal lengths"));
    }
    Ok(gross
        .iter()
        .zip(turnover)
        .map(|(g, t)| g - cost_bps / 10_000.0 * t)
        .collect())
}

/// Compound periodic net returns from an initial value of 1.0.
pub fn value_path(net: &[f64]) -> Vec<f64> {
    let mut value = 1.0;
    net.iter()
        .map(|r| {
            value *= 1.0 + r;
            value
        })
        .collect()
}

/// Holding value right after each session that reallocated.
///
/// Returns `(session index, value, turnover)` for every session with
/// turnover greater than `1e-12`, matching Python `reallocation_log`.
pub fn reallocation_log(
    value: &[f64],
    turnover: &[f64],
) -> Result<Vec<(usize, f64, f64)>, CoreError> {
    if value.len() != turnover.len() {
        return Err(CoreError("value and turnover must have equal lengths"));
    }
    Ok(value
        .iter()
        .zip(turnover)
        .enumerate()
        .filter(|(_, (_, t))| **t > 1e-12)
        .map(|(i, (v, t))| (i, *v, *t))
        .collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Candidate,
    Backtested,
    InReview,
    Promoted,
    Rejected,
}

impl Status {
    /// Parse a candidate status string matching the Python registry convention.
    pub fn parse(s: &str) -> Result<Self, CoreError> {
        match s {
            "candidate" => Ok(Self::Candidate),
            "backtested" => Ok(Self::Backtested),
            "in_review" => Ok(Self::InReview),
            "promoted" => Ok(Self::Promoted),
            "rejected" => Ok(Self::Rejected),
            _ => Err(CoreError("invalid status transition")),
        }
    }

    /// Return the exact Python registry status string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Candidate => "candidate",
            Self::Backtested => "backtested",
            Self::InReview => "in_review",
            Self::Promoted => "promoted",
            Self::Rejected => "rejected",
        }
    }
}

/// Advance a candidate status. `discard` and `integrate` are the paper pipeline's.
pub fn next_status(status: Status, event: &str) -> Result<Status, CoreError> {
    match (status, event) {
        (Status::Candidate | Status::Backtested, "backtest") => Ok(Status::Backtested),
        (Status::Candidate, "discard") => Ok(Status::Rejected),
        (Status::Backtested, "request_approval") => Ok(Status::InReview),
        (Status::Backtested, "integrate") => Ok(Status::Promoted),
        (Status::InReview, "reject") => Ok(Status::Rejected),
        (Status::InReview, "promote") => Ok(Status::Promoted),
        _ => Err(CoreError("invalid status transition")),
    }
}

/// The bars of a fate policy.
#[derive(Debug, Clone, Copy)]
pub struct FateBars {
    pub dsr_min: f64,
    pub alpha: f64,
    pub max_drawdown_worsening: f64,
    pub max_correlation: f64,
}

/// What the fate rule reads about a strategy. P-values are already family-adjusted.
#[derive(Debug, Clone, Copy)]
pub struct Judged {
    pub dsr: f64,
    pub net_sharpe: Option<f64>,
    pub p_standalone: f64,
    pub p_incremental: f64,
    pub drawdown_worsening: Option<f64>,
    pub correlation: Option<f64>,
    pub synthetic_book: bool,
    /// No main book, under a policy where that decides nothing.
    pub absent_book: bool,
    pub overlay: Option<JudgedOverlay>,
}

/// The same for a risk overlay, against its comparator at matched volatility.
#[derive(Debug, Clone, Copy)]
pub struct JudgedOverlay {
    pub p: f64,
    pub p_downside: f64,
    pub p_growth: f64,
    pub drawdown_gain: Option<f64>,
}

/// The fate of a strategy, before the fake-skill checks: `integrate`,
/// `keep_independent` or `discard`, with its reasons after the hard failures.
pub fn fate(hard_fail: &[String], x: &Judged, bars: &FateBars) -> (&'static str, Vec<String>) {
    let mut reasons = hard_fail.to_vec();
    let mut because = |code: &str| reasons.push(code.to_string());
    let failed = !hard_fail.is_empty();
    let standalone = x.dsr >= bars.dsr_min && x.p_standalone < bars.alpha;
    let fate = if failed {
        "discard"
    } else if let Some(o) = x.overlay {
        let shallower = o.drawdown_gain.is_some_and(|gain| gain >= 0.0);
        if o.p < bars.alpha && shallower {
            because("RISK_OVERLAY_LESS_DOWNSIDE_SAME_GROWTH");
            "integrate"
        } else {
            because("NO_USABLE_EDGE");
            if o.p_downside >= bars.alpha {
                because("OVERLAY_DOWNSIDE_NOT_LOWER_AT_MATCHED_VOL");
            }
            if o.p_growth >= bars.alpha {
                because("OVERLAY_GROWTH_SHORTFALL_NOT_RULED_OUT");
            }
            if o.p_downside < bars.alpha && o.p_growth < bars.alpha && o.p >= bars.alpha {
                because("NOT_SIGNIFICANT_AFTER_HOLM");
            }
            if !shallower {
                because("OVERLAY_DRAWDOWN_DEEPER_AT_MATCHED_VOL");
            }
            "discard"
        }
    } else if !standalone {
        because(if x.net_sharpe.is_some_and(|sharpe| sharpe < 0.0) {
            "BAD_PERFORMANCE"
        } else {
            "NO_USABLE_EDGE"
        });
        if x.dsr < bars.dsr_min {
            because("DEFLATED_SHARPE_BELOW_BAR");
        }
        if x.p_standalone >= bars.alpha {
            because("NOT_BETTER_THAN_B1_BASELINE");
        }
        "discard"
    } else if x.synthetic_book || x.absent_book {
        because("STANDALONE_EDGE"); // nothing to compare it with
        "keep_independent"
    } else if x.p_incremental < bars.alpha
        && x.drawdown_worsening
            .is_some_and(|worse| worse <= bars.max_drawdown_worsening)
    {
        because("IMPROVES_MAIN_FLOW");
        "integrate"
    } else if x
        .correlation
        .is_some_and(|corr| corr.abs() <= bars.max_correlation)
    {
        because("STANDALONE_EDGE_LOW_CORRELATION");
        "keep_independent"
    } else {
        because("REDUNDANT_WITH_MAIN");
        "discard"
    };
    if fate != "discard" {
        if x.synthetic_book {
            because("SYNTHETIC_MAIN_BOOK");
        }
        if x.absent_book {
            because("NO_MAIN_BOOK");
        }
    }
    (fate, reasons)
}

/// Reasons that end an exploration, whatever else speaks for the strategy.
const HARD_REJECT: [&str; 7] = [
    "UNGROUNDED_DIGEST",
    "SANDBOX_VIOLATION",
    "LOOKAHEAD_DETECTED",
    "EVALUATED_ON_DISCOVERY_DATA",
    "IN_SAMPLE_EVIDENCE",
    "RETURNS_DO_NOT_MATCH_SPEC",
    "OVERLAY_COMPARATOR_MISMATCH",
];

/// The decision of an exploration, with its reasons. `lean/PassRule.lean` proves
/// theorems about this rule, and `scripts/ci/lean_rules.py` compares the two.
///
/// `unclean` is the reason a model behind the signal may have seen the test days;
/// `kept` says that the fate rule kept the strategy.
pub fn explore_decision(
    reasons: &[String],
    unclean: Option<&str>,
    grade: &str,
    kept: bool,
    some_condition_supports: bool,
    some_production_gains: bool,
) -> (&'static str, Vec<String>) {
    let once = |codes: &mut dyn Iterator<Item = &str>| {
        let mut out: Vec<String> = Vec::new();
        for code in codes {
            if !out.iter().any(|seen| seen == code) {
                out.push(code.to_string());
            }
        }
        out
    };
    let reasons = once(&mut reasons.iter().map(String::as_str));
    let has = |codes: &[&str]| reasons.iter().any(|r| codes.contains(&r.as_str()));
    let first = |code: &str| {
        let mut out = vec![code.to_string()];
        out.extend(reasons.iter().cloned());
        out
    };
    let cutoff = "MODEL_CUTOFF_UNKNOWN";
    if has(&HARD_REJECT) {
        ("reject", reasons)
    } else if unclean.is_some() || has(&[cutoff]) {
        let first = first(unclean.unwrap_or(cutoff));
        (
            "insufficient_evidence",
            once(&mut first.iter().map(String::as_str)),
        )
    } else if has(&["NEWS_SCORED_AFTER_THE_FACT"]) {
        ("insufficient_evidence", reasons)
    } else if grade == "synthetic" {
        ("insufficient_evidence", first("SYNTHETIC_EVIDENCE"))
    } else if has(&["INSUFFICIENT_HOLDOUT"]) {
        ("insufficient_evidence", reasons)
    } else if has(&["REPLICATION_FAILED"]) {
        ("reject", reasons)
    } else if kept && grade != "post_publication_oos" {
        ("keep_watching", first("REPLICATION_ONLY"))
    } else if kept {
        ("candidate_for_approval", reasons)
    } else if some_condition_supports {
        ("evolve_and_retest", first("CONDITIONAL_EDGE_ONLY"))
    } else if some_production_gains {
        ("evolve_and_retest", first("COMPLEMENTS_PRODUCTION"))
    } else if has(&["COST_FRAGILE", "BAD_PERFORMANCE", "REDUNDANT_WITH_MAIN"]) {
        ("reject", reasons)
    } else {
        ("keep_watching", reasons)
    }
}

/// Check whether an axiom status transition `(prev, to)` is permitted.
pub fn axiom_transition_allowed(prev: Option<&str>, to: &str) -> bool {
    matches!(
        (prev, to),
        (None, "shadow")
            | (Some("shadow"), "probation")
            | (Some("probation"), "active")
            | (Some(_), "retired")
            | (Some("probation" | "active"), "shadow")
    )
}

/// Check whether an axiom status transition `(prev, to)` is a promotion.
pub fn axiom_is_promotion(prev: Option<&str>, to: &str) -> bool {
    matches!(
        (prev, to),
        (Some("shadow"), "probation") | (Some("probation"), "active")
    )
}

/// Reference to a snapshot manifest used for as-of selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotRef<'a> {
    pub generated_at: i64,
    pub snapshot_id: &'a str,
    pub supersedes: &'a [String],
    pub window: Option<(i64, i64)>,
    /// Who collected it. Snapshots that name no producer count as one source.
    pub producer: Option<&'a str>,
}

/// Each replaced snapshot id with the id of the first later snapshot that replaces it.
///
/// Takes the snapshots oldest first. A later one replaces those it names, and the last
/// one of exactly the same window: from the same producer, or from any when
/// `by_producer` is false.
pub fn replaced_snapshots<'a>(
    known: impl IntoIterator<Item = &'a SnapshotRef<'a>>,
    by_producer: bool,
) -> Vec<(&'a str, &'a str)> {
    use std::collections::{HashMap, HashSet};

    let mut replaced = Vec::new();
    let mut seen = HashSet::new();
    let mut latest = HashMap::new();
    for snap in known {
        let mut replace = |old: &'a str| {
            if seen.insert(old) {
                replaced.push((old, snap.snapshot_id));
            }
        };
        for old in snap.supersedes {
            replace(old);
        }
        if let Some(window) = snap.window {
            let producer = snap.producer.filter(|_| by_producer);
            if let Some(previous) = latest.insert((producer, window), snap.snapshot_id) {
                replace(previous);
            }
        }
    }
    replaced
}

/// Select snapshot indices visible as of `cutoff` (microseconds since Unix epoch).
pub fn select_snapshots_asof(
    snapshots: &[SnapshotRef<'_>],
    cutoff: Option<i64>,
    by_producer: bool,
) -> Vec<usize> {
    let mut known: Vec<usize> = (0..snapshots.len())
        .filter(|&i| cutoff.is_none_or(|cutoff| snapshots[i].generated_at <= cutoff))
        .collect();
    known.sort_by_key(|&i| (snapshots[i].generated_at, snapshots[i].snapshot_id));
    let replaced: std::collections::HashSet<&str> =
        replaced_snapshots(known.iter().map(|&i| &snapshots[i]), by_producer)
            .into_iter()
            .map(|(old, _)| old)
            .collect();
    known.retain(|&i| !replaced.contains(snapshots[i].snapshot_id));
    known
}

/// Maximum peak-to-trough drawdown of a value path, including initial value 1.
///
/// The result is non-positive, matching the Python max_drawdown convention.
pub fn max_drawdown(value: &[f64]) -> f64 {
    let mut peak: f64 = 1.0;
    let mut worst: f64 = 0.0;
    for &v in value {
        if v.is_nan() {
            continue;
        }
        peak = peak.max(v);
        if peak != 0.0 {
            worst = worst.min(v / peak - 1.0);
        }
    }
    worst
}

/// Result of simulating a portfolio across a row-major return and target-weight panel.
#[derive(Debug, Clone, PartialEq)]
pub struct SimOutput {
    /// Held weights after each row, flattened row-major.
    pub weights: Vec<f64>,
    pub returns: Vec<f64>,
    pub turnover: Vec<f64>,
    /// Transaction fee divided by NAV before the row.
    pub fees: Vec<f64>,
    pub equity: Vec<f64>,
}

/// Simulate portfolio returns, rebalancing, transaction costs and cash yield.
///
/// `interval_end` executes flagged trades after that row's returns; otherwise
/// trades execute before returns. Initially all capital is held as cash.
/// Sums over assets are pairwise ([`np_sum`]), as in the Python reference.
#[allow(clippy::too_many_arguments)] // Signature mirrors the specified simulation interface.
pub fn simulate(
    rv: &[f64],
    pv: &[f64],
    n: usize,
    m: usize,
    flags: &[bool],
    traded: &[bool],
    cost_bps: f64,
    borrow_bps: f64,
    risk_free: f64,
    interval_end: bool,
) -> Result<SimOutput, CoreError> {
    let expected = n.checked_mul(m).ok_or(CoreError("n * m overflows usize"))?;
    if rv.len() != expected || pv.len() != expected {
        return Err(CoreError("rv and pv must each have n * m elements"));
    }
    if flags.len() != n {
        return Err(CoreError("flags must have n elements"));
    }
    if traded.len() != m {
        return Err(CoreError("traded must have m elements"));
    }

    let daily_cash_yield = (1.0 + risk_free).powf(1.0 / 252.0) - 1.0;
    let mut cash = 1.0;
    let mut holdings = vec![0.0; m];
    let mut weights = Vec::with_capacity(expected);
    let mut returns = Vec::with_capacity(n);
    let mut turnovers = Vec::with_capacity(n);
    let mut fees = Vec::with_capacity(n);
    let mut equity = Vec::with_capacity(n);

    for t in 0..n {
        let nav_before = cash + np_sum(&holdings);
        if !nav_before.is_finite() || nav_before <= 0.0 {
            return Err(CoreError("portfolio NAV exhausted before trade"));
        }
        let mut turnover = 0.0;
        let mut fee = 0.0;

        if !interval_end && flags[t] {
            let desired = &pv[t * m..(t + 1) * m];
            let preweights: Vec<f64> = holdings.iter().map(|h| h / nav_before).collect();
            turnover = traded_change(desired, &preweights, traded);
            fee = nav_before * turnover * cost_bps / 10000.0;
            let nav_after_cost = nav_before - fee;
            if nav_after_cost <= 0.0 {
                return Err(CoreError("trading cost exhausts portfolio NAV"));
            }
            for (holding, desired) in holdings.iter_mut().zip(desired) {
                *holding = desired * nav_after_cost;
            }
            cash = (1.0 - np_sum(desired)) * nav_after_cost;
        }

        let explicit_cash = np_sum(
            &holdings
                .iter()
                .zip(traded)
                .filter(|(_, traded)| !**traded)
                .map(|(holding, _)| *holding)
                .collect::<Vec<f64>>(),
        );
        let interest_base = (cash + explicit_cash).min(nav_before - fee).max(0.0);
        let shorts: Vec<f64> = holdings
            .iter()
            .zip(traded)
            .filter(|(_, traded)| **traded)
            .map(|(holding, _)| (-holding).max(0.0))
            .collect();
        let borrow_fee = np_sum(&shorts) * borrow_bps / (252.0 * 10000.0);
        if !interval_end || t > 0 {
            cash += interest_base * daily_cash_yield - borrow_fee;
        }

        for (holding, asset_return) in holdings.iter_mut().zip(&rv[t * m..(t + 1) * m]) {
            *holding *= 1.0 + asset_return;
        }
        let nav_after_market = cash + np_sum(&holdings);
        if !nav_after_market.is_finite() || nav_after_market <= 0.0 {
            return Err(CoreError(
                "asset return or cash yield exhausts portfolio NAV",
            ));
        }

        if interval_end && flags[t] {
            let desired = &pv[t * m..(t + 1) * m];
            let preweights: Vec<f64> = holdings.iter().map(|h| h / nav_after_market).collect();
            turnover = traded_change(desired, &preweights, traded);
            fee = nav_after_market * turnover * cost_bps / 10000.0;
            let nav_after_cost = nav_after_market - fee;
            if nav_after_cost <= 0.0 {
                return Err(CoreError("trading cost exhausts portfolio NAV"));
            }
            for (holding, desired) in holdings.iter_mut().zip(desired) {
                *holding = desired * nav_after_cost;
            }
            cash = (1.0 - np_sum(desired)) * nav_after_cost;
        }

        let nav_end = cash + np_sum(&holdings);
        if !nav_end.is_finite() || nav_end <= 0.0 {
            return Err(CoreError("portfolio NAV exhausted after rebalance"));
        }
        weights.extend(holdings.iter().map(|holding| holding / nav_end));
        returns.push(nav_end / nav_before - 1.0);
        turnovers.push(turnover);
        fees.push(fee / nav_before);
        equity.push(nav_end);
    }

    Ok(SimOutput {
        weights,
        returns,
        turnover: turnovers,
        fees,
        equity,
    })
}

/// Sum of absolute weight changes over the assets that trade.
fn traded_change(desired: &[f64], held: &[f64], traded: &[bool]) -> f64 {
    let changes: Vec<f64> = desired
        .iter()
        .zip(held)
        .zip(traded)
        .filter(|(_, traded)| **traded)
        .map(|((desired, held), _)| (desired - held).abs())
        .collect();
    np_sum(&changes)
}

/// Sum using NumPy's pairwise summation order.
pub fn np_sum(x: &[f64]) -> f64 {
    if x.len() < 8 {
        return x.iter().fold(0.0, |sum, value| sum + value);
    }
    if x.len() <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&x[..8]);
        let end = x.len() - x.len() % 8;
        for i in (8..end).step_by(8) {
            for j in 0..8 {
                r[j] += x[i + j];
            }
        }
        let mut sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for value in &x[end..] {
            sum += value;
        }
        return sum;
    }
    let mut n2 = x.len() / 2;
    n2 -= n2 % 8;
    np_sum(&x[..n2]) + np_sum(&x[n2..])
}

/// Calculate a mean using NumPy's pairwise summation order.
pub fn np_mean(x: &[f64]) -> f64 {
    np_sum(x) / x.len() as f64
}

/// Resample centred observations using row-major moving-block starts.
pub fn block_bootstrap_means(
    centred: &[f64],
    starts: &[usize],
    n_boot: usize,
    nb: usize,
    block: usize,
) -> Result<Vec<f64>, CoreError> {
    let expected = n_boot
        .checked_mul(nb)
        .ok_or(CoreError("invalid bootstrap starts length"))?;
    if starts.len() != expected
        || block == 0
        || nb
            .checked_mul(block)
            .is_none_or(|size| size < centred.len())
    {
        return Err(CoreError("invalid bootstrap starts or block dimensions"));
    }
    let n = centred.len();
    let mut means = Vec::with_capacity(n_boot);
    for row in starts.chunks_exact(nb) {
        let mut sample = Vec::with_capacity(n);
        for &start in row {
            let end = start
                .checked_add(block)
                .ok_or(CoreError("bootstrap block exceeds series length"))?;
            if end > n {
                return Err(CoreError("bootstrap block exceeds series length"));
            }
            let take = block.min(n - sample.len());
            if take > 0 {
                sample.extend_from_slice(&centred[start..start + take]);
            }
        }
        if sample.len() != n {
            return Err(CoreError("bootstrap blocks do not cover series length"));
        }
        means.push(np_mean(&sample));
    }
    Ok(means)
}

fn sample_std(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return f64::NAN;
    }
    let mean = np_mean(x);
    let squared: Vec<f64> = x.iter().map(|value| (value - mean).powi(2)).collect();
    (np_sum(&squared) / (x.len() - 1) as f64).sqrt()
}

/// Scale the comparator to the overlay's sample volatility.
pub fn vol_match(x: &[f64], c: &[f64]) -> f64 {
    if x.len() != c.len() || x.len() < 2 {
        return f64::NAN;
    }
    let sx = sample_std(x);
    let sc = sample_std(c);
    if sx > 0.0 && sc > 0.0 {
        sx / sc
    } else {
        f64::NAN
    }
}

/// Return the volatility-matched comparator, or None for invalid paths.
pub fn matched(x: &[f64], c: &[f64]) -> Option<Vec<f64>> {
    if x.len() != c.len() {
        return None;
    }
    let k = vol_match(x, c);
    if !k.is_finite() {
        return None;
    }
    let result: Vec<f64> = c.iter().map(|value| k * value).collect();
    if result.iter().any(|value| *value <= -1.0) || x.iter().any(|value| *value <= -1.0) {
        None
    } else {
        Some(result)
    }
}

/// Comparator downside semivariance minus overlay downside semivariance.
pub fn overlay_downside_gain(x: &[f64], c: &[f64]) -> f64 {
    let Some(kc) = matched(x, c) else {
        return f64::NAN;
    };
    downside_semivariance(&kc) - downside_semivariance(x)
}

/// Overlay mean log-growth minus matched-comparator growth, plus the margin.
pub fn overlay_growth_gap(x: &[f64], c: &[f64], margin_daily: f64) -> f64 {
    let Some(kc) = matched(x, c) else {
        return f64::NAN;
    };
    let differences: Vec<f64> = x
        .iter()
        .zip(&kc)
        .map(|(overlay, comparator)| libm::log1p(*overlay) - libm::log1p(*comparator))
        .collect();
    np_mean(&differences) + margin_daily
}

/// Statistic evaluated by the paired percentile bootstrap.
#[derive(Debug, Clone, Copy)]
pub enum PairedStat {
    DownsideGain,
    GrowthGap(f64),
}

/// Count paired bootstrap samples whose statistic is non-finite or <= tol.
#[allow(clippy::too_many_arguments)]
pub fn paired_bootstrap_exceed(
    a: &[f64],
    b: &[f64],
    starts: &[usize],
    n_boot: usize,
    nb: usize,
    block: usize,
    stat: PairedStat,
    tol: f64,
) -> Result<usize, CoreError> {
    if a.len() != b.len() {
        return Err(CoreError("paired series must be aligned"));
    }
    let n = a.len();
    let expected = n_boot
        .checked_mul(nb)
        .ok_or(CoreError("invalid bootstrap starts length"))?;
    if starts.len() != expected || block == 0 || nb.checked_mul(block).is_none_or(|size| size < n) {
        return Err(CoreError("invalid bootstrap starts or block dimensions"));
    }
    let mut exceed = 0;
    for row in starts.chunks_exact(nb) {
        let mut sampled_a = Vec::with_capacity(n);
        let mut sampled_b = Vec::with_capacity(n);
        for &start in row {
            let end = start
                .checked_add(block)
                .ok_or(CoreError("bootstrap block exceeds series length"))?;
            if end > n {
                return Err(CoreError("bootstrap block exceeds series length"));
            }
            let take = block.min(n - sampled_a.len());
            if take > 0 {
                sampled_a.extend_from_slice(&a[start..start + take]);
                sampled_b.extend_from_slice(&b[start..start + take]);
            }
        }
        if sampled_a.len() != n {
            return Err(CoreError("bootstrap blocks do not cover series length"));
        }
        let value = match stat {
            PairedStat::DownsideGain => overlay_downside_gain(&sampled_a, &sampled_b),
            PairedStat::GrowthGap(margin) => overlay_growth_gap(&sampled_a, &sampled_b, margin),
        };
        if !value.is_finite() || value <= tol {
            exceed += 1;
        }
    }
    Ok(exceed)
}

/// The exact sum, rounded once, as Python's `math.fsum`. Finite numbers only.
pub fn exact_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in values {
        let mut kept = 0;
        for i in 0..partials.len() {
            let mut y = partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        partials.push(x);
    }
    let Some(mut hi) = partials.pop() else {
        return 0.0;
    };
    let mut lo = 0.0;
    while let Some(y) = partials.pop() {
        let x = hi;
        hi = x + y;
        lo = y - (hi - x);
        if lo != 0.0 {
            break;
        }
    }
    // Half a unit in the last place: round to even by the sign of what is left.
    if let Some(next) = partials.last()
        && ((lo < 0.0 && *next < 0.0) || (lo > 0.0 && *next > 0.0))
    {
        let y = lo * 2.0;
        let x = hi + y;
        if y == x - hi {
            hi = x;
        }
    }
    hi
}

/// One historical observation, with what it says about each hypothesis it names.
#[derive(Debug, Clone)]
pub struct Observation {
    /// Its place among all observation ids in alphabetical order.
    pub id_rank: usize,
    /// Its evidence family, numbered in alphabetical order.
    pub family: usize,
    /// P(it | hypothesis) / P(it | not that hypothesis), for a side it supports.
    pub ratio: f64,
    /// 0 to 1; shrinks the ratio toward no information.
    pub reliability: f64,
    /// A copy of another source gives way to an original one.
    pub copied: bool,
    /// Hypothesis, and whether it supports it (true) or contradicts it.
    pub says: Vec<(usize, bool)>,
}

/// An observation as one hypothesis uses it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Used {
    pub hypothesis: usize,
    pub observation: usize,
    pub supports: bool,
    pub ratio: f64,
    pub log_ratio: f64,
}

/// A family whose strongest observations point both ways, so that it counts for nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Contested {
    pub hypothesis: usize,
    pub family: usize,
    pub observations: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Belief {
    pub posterior: Vec<f64>,
    pub used: Vec<Used>,
    pub contested: Vec<Contested>,
}

/// Log weights of one observation for the sides it supports and contradicts.
///
/// The spec defines the ratio as P(O | H) / P(O | not H), and "not H" contains the other
/// side. Multiplying one side by the ratio and dividing the other by it would use the
/// observation twice: 3 to 1 becomes 9 to 1 between two rivals. These weights are the only
/// ones, relative to hypotheses it says nothing about, that move the odds of the supported
/// side against everything else by exactly the ratio, and those of the contradicted side by
/// exactly its inverse. `supported` and `contradicted` are the prior shares of the sides.
fn single_use_log_weights(log_ratio: f64, supported: f64, contradicted: f64) -> (f64, f64) {
    if supported == 0.0 || contradicted == 0.0 {
        return (log_ratio, -log_ratio);
    }
    let ratio = log_ratio.exp();
    (
        (ratio * (1.0 - contradicted) + contradicted).ln(),
        ((1.0 - supported) / ratio + supported).ln(),
    )
}

/// Bayes update of the hypotheses' `priors`. Each hypothesis uses the strongest
/// observation of each family, and each observation counts once.
pub fn bayes_update(priors: &[f64], observations: &[Observation]) -> Result<Belief, CoreError> {
    let mut used: Vec<Used> = Vec::new();
    let mut contested = Vec::new();
    for hypothesis in 0..priors.len() {
        let mut families: std::collections::BTreeMap<usize, Vec<Used>> = Default::default();
        for (observation, o) in observations.iter().enumerate() {
            for &(_, supports) in o.says.iter().filter(|(h, _)| *h == hypothesis) {
                let raw = if supports { o.ratio } else { 1.0 / o.ratio };
                if raw <= 0.0 {
                    return Err(CoreError("likelihood_ratio must be positive"));
                }
                let ratio = (o.reliability.clamp(0.0, 1.0) * raw.ln()).exp();
                families.entry(o.family).or_default().push(Used {
                    hypothesis,
                    observation,
                    supports,
                    ratio,
                    log_ratio: ratio.ln(),
                });
            }
        }
        for (family, candidates) in families {
            let strength = candidates
                .iter()
                .fold(0.0, |most: f64, x| most.max(x.log_ratio.abs()));
            let strongest: Vec<Used> = candidates
                .into_iter()
                .filter(|x| {
                    let size = x.log_ratio.abs();
                    (size - strength).abs() <= (1e-12 * strength.max(size)).max(1e-12)
                })
                .collect();
            if strongest.iter().any(|x| x.log_ratio > 0.0)
                && strongest.iter().any(|x| x.log_ratio < 0.0)
            {
                contested.push(Contested {
                    hypothesis,
                    family,
                    observations: strongest.iter().map(|x| x.observation).collect(),
                });
                continue;
            }
            used.extend(strongest.into_iter().min_by(|a, b| {
                let (x, y) = (&observations[a.observation], &observations[b.observation]);
                y.reliability
                    .total_cmp(&x.reliability)
                    .then(x.copied.cmp(&y.copied))
                    .then(x.id_rank.cmp(&y.id_rank))
            }));
        }
    }

    let mut mass: Vec<f64> = priors.iter().map(|p| p.ln()).collect();
    let total = exact_sum(priors.iter().copied());
    let mut order: Vec<usize> = (0..observations.len()).collect();
    order.sort_by_key(|&i| observations[i].id_rank);
    for i in order {
        let users: Vec<&Used> = used.iter().filter(|x| x.observation == i).collect();
        let Some(first) = users.first() else {
            continue;
        };
        let share = |side: bool| {
            exact_sum(
                users
                    .iter()
                    .filter(|x| x.supports == side)
                    .map(|x| priors[x.hypothesis]),
            ) / total
        };
        // Both sides carry the same stated ratio, with opposite signs.
        let log_ratio = if first.supports {
            first.log_ratio
        } else {
            -first.log_ratio
        };
        let (support, contradict) = single_use_log_weights(log_ratio, share(true), share(false));
        for x in users {
            mass[x.hypothesis] += if x.supports { support } else { contradict };
        }
    }
    // Relative to the largest, so that many families can't overflow.
    let highest = mass.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scaled: Vec<f64> = mass.iter().map(|x| (x - highest).exp()).collect();
    let total = exact_sum(scaled.iter().copied());
    if !total.is_finite() || total <= 0.0 {
        return Err(CoreError("evidence produced no valid posterior mass"));
    }
    Ok(Belief {
        posterior: scaled.iter().map(|x| x / total).collect(),
        used,
        contested,
    })
}

/// Holm step-down adjusted p-values, in the input order.
pub fn holm_adjust(p: &[f64]) -> Result<Vec<f64>, CoreError> {
    if p.iter().any(|v| !(0.0..=1.0).contains(v)) {
        return Err(CoreError("p-values must lie in [0, 1]"));
    }
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let mut adjusted = vec![0.0; p.len()];
    let mut running: f64 = 0.0;
    for (rank, &i) in order.iter().enumerate() {
        running = running.max(((p.len() - rank) as f64 * p[i]).min(1.0));
        adjusted[i] = running;
    }
    Ok(adjusted)
}

/// Net mean and Sharpe a year at each multiple of the cost, and the break-even cost in
/// basis points (infinite without trading).
pub fn cost_stress(
    gross: &[f64],
    turnover: &[f64],
    cost_bps: f64,
    multipliers: &[f64],
    periods: f64,
) -> Result<(Vec<(f64, f64)>, f64), CoreError> {
    if gross.len() != turnover.len() || turnover.iter().any(|t| *t < 0.0) {
        return Err(CoreError(
            "turnover must be non-negative and aligned to returns",
        ));
    }
    let stressed = multipliers
        .iter()
        .map(|m| {
            let net: Vec<f64> = gross
                .iter()
                .zip(turnover)
                .map(|(g, t)| g - t * cost_bps * m / 1e4)
                .collect();
            let (mean, sd) = (np_mean(&net), sample_std(&net));
            let sharpe = if sd > 0.0 {
                mean / sd * periods.sqrt()
            } else {
                f64::NAN
            };
            (mean * periods, sharpe)
        })
        .collect();
    let traded = np_mean(turnover);
    let breakeven = if traded > 0.0 {
        np_mean(gross) / traded * 1e4
    } else {
        f64::INFINITY
    };
    Ok((stressed, breakeven))
}

/// Least share of capital traded to reach each day's positions. See `least_trading` in
/// `skill_checks.py` for the reading; here `instrument[j]` numbers the instrument of
/// column `j` from 0, and `follows[t]` says that day `t + 1` is the session after day `t`.
pub fn least_trading(
    weights: &[f64],
    returns: &[f64],
    instrument: &[usize],
    follows: &[bool],
) -> Result<Vec<f64>, CoreError> {
    let m = instrument.len();
    let n = follows.len() + 1;
    if m == 0 || weights.len() != n * m || returns.len() != n * m {
        return Err(CoreError("dates and instruments must match the positions"));
    }
    let mut columns: Vec<Vec<usize>> = Vec::new();
    for (j, &name) in instrument.iter().enumerate() {
        if name > columns.len() {
            return Err(CoreError("instruments must be numbered as they come"));
        }
        if name == columns.len() {
            columns.push(Vec::new());
        }
        columns[name].push(j);
    }
    let mut out = vec![0.0; n];
    for t in (1..n).filter(|t| follows[t - 1]) {
        let held = &weights[(t - 1) * m..t * m];
        let moved = &returns[(t - 1) * m..t * m];
        let now = &weights[t * m..(t + 1) * m];
        let gains: Vec<f64> = held.iter().zip(moved).map(|(w, r)| w * r).collect();
        let grown = (1.0 + np_sum(&gains)).max(1e-9);
        for js in &columns {
            let mut least = f64::INFINITY;
            for &i in js {
                let drifted = held[i] * (1.0 + moved[i]) / grown;
                for &j in js {
                    least = least
                        .min((now[j] - held[i]).abs())
                        .min((now[j] - drifted).abs());
                }
            }
            out[t] += least;
        }
    }
    Ok(out)
}

fn mean_over_std(x: &[f64]) -> f64 {
    let sd = sample_std(x);
    if sd > 0.0 { np_mean(x) / sd } else { 0.0 }
}

/// The signal part's mean over its standard deviation, and how many of the slides of the
/// positions by `offsets` days do at least as well. See `slide_pvalue` in `skill_checks.py`.
pub fn slides(
    weights: &[f64],
    returns: &[f64],
    m: usize,
    offsets: &[usize],
) -> Result<(f64, usize), CoreError> {
    if m == 0 || weights.len() != returns.len() || !weights.len().is_multiple_of(m) {
        return Err(CoreError(
            "positions and returns must be aligned day by instrument panels",
        ));
    }
    let n = weights.len() / m;
    if offsets.iter().any(|k| *k > n) {
        return Err(CoreError("a slide is longer than the panel"));
    }
    let mut average = vec![0.0; m];
    for day in weights.chunks_exact(m) {
        for (sum, w) in average.iter_mut().zip(day) {
            *sum += w;
        }
    }
    let moving: Vec<f64> = weights
        .chunks_exact(m)
        .flat_map(|day| day.iter().zip(&average).map(|(w, sum)| w - sum / n as f64))
        .collect();
    let slid = |k: usize| {
        let mut gains = vec![0.0; m];
        let days: Vec<f64> = (0..n)
            .map(|t| {
                let from = (t + k) % n * m;
                let positions = &moving[from..from + m];
                for ((gain, w), r) in gains.iter_mut().zip(positions).zip(&returns[t * m..]) {
                    *gain = w * r;
                }
                np_sum(&gains)
            })
            .collect();
        mean_over_std(&days)
    };
    let observed = if n > 2 { slid(0) } else { 0.0 };
    let level = observed - 1e-12;
    let count = offsets.iter().filter(|k| slid(**k) >= level).count();
    Ok((observed, count))
}

pub fn bracket_tax(brackets: &[(f64, f64)], income: f64) -> f64 {
    if income <= 0.0 {
        return 0.0;
    }
    let mut total = 0.0;
    for (i, &(floor, rate)) in brackets.iter().enumerate() {
        let ceiling = if i + 1 < brackets.len() {
            brackets[i + 1].0
        } else {
            f64::INFINITY
        };
        if income > floor {
            let top = if income < ceiling { income } else { ceiling };
            total += (top - floor) * rate;
        }
    }
    total
}

pub fn marginal_bracket_rate(brackets: &[(f64, f64)], income: f64) -> Result<f64, CoreError> {
    if brackets.is_empty() {
        return Err(CoreError("empty brackets"));
    }
    let mut rate = brackets[0].1;
    for &(floor, r) in brackets {
        if income > floor {
            rate = r;
        }
    }
    Ok(rate)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NetCapital {
    pub ordinary_gain: f64,
    pub gain_28: f64,
    pub gain_pref: f64,
    pub loss_deduction: f64,
    pub carry_st_out: f64,
    pub carry_lt_out: f64,
    pub net_gain: f64,
}

pub fn net_capital(
    st: f64,
    lt28: f64,
    ltg: f64,
    limit: f64,
    carry_st: f64,
    carry_lt: f64,
) -> NetCapital {
    let st = st - carry_st;
    let ltg = ltg - carry_lt;
    let mut x = lt28;
    let mut y = ltg;
    let tot = x + y;
    let mut lt_loss = 0.0;
    if tot >= 0.0 {
        if x < 0.0 {
            x = 0.0;
            y = tot;
        } else if y < 0.0 {
            x = tot;
            y = 0.0;
        }
    } else {
        lt_loss = -tot;
        x = 0.0;
        y = 0.0;
    }

    let mut st_loss = 0.0;
    let mut net_st = st;
    if lt_loss > 0.0 && st > 0.0 {
        net_st = st - lt_loss;
        if net_st >= 0.0 {
            lt_loss = 0.0;
        } else {
            lt_loss = -net_st;
            net_st = 0.0;
        }
    }
    if net_st < 0.0 {
        st_loss = -net_st;
        net_st = 0.0;
        let mut need = st_loss;
        for attr in ["x", "y"] {
            let gain = if attr == "x" { x } else { y };
            let used = if gain < need { gain } else { need };
            if attr == "x" {
                x -= used;
            } else {
                y -= used;
            }
            need -= used;
        }
        st_loss = need;
    }

    let loss_total = st_loss + lt_loss;
    let deduction = if loss_total < limit {
        loss_total
    } else {
        limit
    };
    let use_st = if st_loss < deduction {
        st_loss
    } else {
        deduction
    };
    let use_lt = deduction - use_st;
    NetCapital {
        ordinary_gain: net_st,
        gain_28: x,
        gain_pref: y,
        loss_deduction: deduction,
        carry_st_out: st_loss - use_st,
        carry_lt_out: lt_loss - use_lt,
        net_gain: net_st + x + y - deduction,
    }
}

/// Year, month, day.
pub type Day = (i32, u32, u32);

/// Held for more than one year, so taxed as long-term. A lot of unknown age is not.
pub fn is_long_term(acquired: Option<Day>, sold: Day) -> bool {
    acquired.is_some_and(|(year, month, day)| {
        let day = if (month, day) == (2, 29) { 28 } else { day };
        sold > (year + 1, month, day)
    })
}

/// One tax lot. `basis` is the total cost.
#[derive(Debug, Clone, Copy)]
pub struct Lot {
    pub value: f64,
    pub basis: Option<f64>,
    pub acquired: Option<Day>,
}

/// Which lots to sell first.
#[derive(Debug, Clone, Copy)]
pub enum LotMethod {
    /// The least tax per dollar sold, at these rates on a gain.
    MinTax { short: f64, long: f64 },
    /// As `MinTax`, but a lot sold at a loss counts as untaxed, not as a saving: after a
    /// purchase within 30 days its loss can't be used, so lots that are free of tax go first.
    MinTaxLossesLast { short: f64, long: f64 },
    /// The oldest; lots of unknown age last.
    Fifo,
    /// The least gain per dollar sold.
    Hifo,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoldLot {
    pub lot: usize,
    pub amount: f64,
    pub gain: f64,
    pub long_term: bool,
}

/// The lots that raise `dollars`, in the order they are sold, and what is still missing.
/// An unknown basis counts as zero, so the whole sale is gain.
pub fn plan_sale(
    lots: &[Lot],
    dollars: f64,
    sold_on: Day,
    method: LotMethod,
) -> Result<(Vec<SoldLot>, f64), CoreError> {
    if lots
        .iter()
        .any(|lot| !lot.value.is_finite() || !lot.basis.unwrap_or(0.0).is_finite())
    {
        return Err(CoreError("lot values and costs must be finite"));
    }
    let gains: Vec<(f64, bool)> = lots
        .iter()
        .map(|lot| {
            let gain = if lot.value == 0.0 {
                0.0
            } else {
                (lot.value - lot.basis.unwrap_or(0.0)) / lot.value
            };
            (gain, is_long_term(lot.acquired, sold_on))
        })
        .collect();
    let mut order: Vec<usize> = (0..lots.len()).collect();
    let by = |key: &dyn Fn(usize) -> f64, a: &usize, b: &usize| {
        key(*a)
            .partial_cmp(&key(*b))
            .unwrap_or(std::cmp::Ordering::Equal)
    };
    match method {
        LotMethod::MinTax { short, long } => {
            let tax = |i: usize| (if gains[i].1 { long } else { short }) * gains[i].0;
            order.sort_by(|a, b| by(&tax, a, b));
        }
        LotMethod::MinTaxLossesLast { short, long } => {
            let tax = |i: usize| ((if gains[i].1 { long } else { short }) * gains[i].0).max(0.0);
            order.sort_by(|a, b| by(&tax, a, b));
        }
        LotMethod::Hifo => order.sort_by(|a, b| by(&|i| gains[i].0, a, b)),
        LotMethod::Fifo => {
            order.sort_by_key(|&i| (lots[i].acquired.is_none(), lots[i].acquired));
        }
    }
    let mut remaining = dollars.max(0.0);
    let mut sold = Vec::new();
    for lot in order {
        if remaining <= 1e-9 {
            break;
        }
        let amount = remaining.min(lots[lot].value);
        sold.push(SoldLot {
            lot,
            amount,
            gain: amount * gains[lot].0,
            long_term: gains[lot].1,
        });
        remaining -= amount;
    }
    Ok((sold, remaining))
}

/// A loss is a wash sale when the same thing was bought within 30 days, before or after.
/// `days_apart` are the days between the sale and each purchase.
pub fn is_wash_sale(loss: f64, days_apart: &[i64]) -> bool {
    loss < 0.0 && days_apart.iter().any(|days| days.abs() <= 30)
}

/// Cross-sectional signal weights, row-major.
///
/// Per row: NaN or |x| < threshold becomes 0; if long_only, negatives
/// become 0, else subtract the row mean (over ALL cols, zeros included);
/// scale = sum of |x| over the row; if scale is 0 the row stays all zeros,
/// else each x becomes x / scale * gross. The division comes first and the sums
/// add up column by column, as in the Python reference, so the floats are the same.
pub fn signal_weights(
    signal: &[f64],
    rows: usize,
    cols: usize,
    threshold: f64,
    gross: f64,
    long_only: bool,
) -> Result<Vec<f64>, CoreError> {
    let expected = rows
        .checked_mul(cols)
        .ok_or(CoreError("rows * cols overflows usize"))?;
    if signal.len() != expected {
        return Err(CoreError("signal must have rows * cols elements"));
    }
    let mut out = vec![0.0; expected];
    for row in 0..rows {
        let start = row * cols;
        let mut work: Vec<f64> = Vec::with_capacity(cols);
        let mut sum = 0.0;
        for col in 0..cols {
            let v = signal[start + col];
            let v = if v.is_nan() || v.abs() < threshold {
                0.0
            } else {
                v
            };
            work.push(v);
            sum += v;
        }
        if long_only {
            for v in work.iter_mut() {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
        } else if cols > 0 {
            let mean = sum / cols as f64;
            for v in work.iter_mut() {
                *v -= mean;
            }
        }
        let scale: f64 = work.iter().map(|v| v.abs()).sum();
        if scale == 0.0 {
            continue;
        }
        for (col, v) in work.iter().enumerate() {
            let weight = v / scale * gross;
            out[start + col] = if weight.is_nan() { 0.0 } else { weight };
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-12;

    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < EPS, "{a:?} != {e:?}");
        }
    }

    #[test]
    fn portfolio_series_matches_python_reference_with_missing_values() {
        let weights = [0.6, 0.4, 0.2, 0.8, f64::NAN, 0.5, 0.0, 0.0, 0.5, 0.5];
        let close = [
            100.0,
            50.0,
            110.0,
            45.0,
            f64::NAN,
            54.0,
            121.0,
            f64::NAN,
            133.1,
            48.6,
        ];

        let (gross, turnover) = portfolio_series(&weights, &close, 5, 2).unwrap();
        assert_close(&gross, &[0.0, 0.02, 0.16, 0.0, 0.0]);
        assert_close(&turnover, &[0.0, 1.0, 0.8, 0.5, 0.5]);

        let net = net_returns(&gross, &turnover, 5.0).unwrap();
        assert_close(&net, &[0.0, 0.0195, 0.1596, -0.00025, -0.00025]);

        let value = value_path(&net);
        assert_close(
            &value,
            &[1.0, 1.0195, 1.1822122, 1.18191664695, 1.1816211677882626],
        );
        assert!((max_drawdown(&value) - (-0.0004999374999999917)).abs() < EPS);
        let log = reallocation_log(&value, &turnover).unwrap();
        assert_eq!(log.len(), 4);
        for ((i, v, t), (ei, ev, et)) in log.iter().zip([
            (1, 1.0195, 1.0),
            (2, 1.1822122, 0.8),
            (3, 1.18191664695, 0.5),
            (4, 1.1816211677882626, 0.5),
        ]) {
            assert_eq!(*i, ei);
            assert!((v - ev).abs() < EPS, "{v:?} != {ev:?}");
            assert!((t - et).abs() < EPS, "{t:?} != {et:?}");
        }
    }

    #[test]
    fn reallocation_log_filters_tiny_turnover_and_rejects_misaligned_inputs() {
        assert_eq!(
            reallocation_log(&[1.0, 1.1], &[0.0, 1e-12]).unwrap(),
            Vec::<(usize, f64, f64)>::new()
        );
        assert!(reallocation_log(&[1.0], &[0.0, 1.0]).is_err());
    }

    #[test]
    fn weights_earn_the_next_session_only() {
        let weights = [1.0, 0.0, 0.0];
        let close = [100.0, 110.0, 99.0];
        let (gross, turnover) = portfolio_series(&weights, &close, 3, 1).unwrap();
        assert_close(&gross, &[0.0, 0.1, 0.0]);
        assert_close(&turnover, &[0.0, 1.0, 1.0]);
    }

    #[test]
    fn empty_and_zero_column_panels_are_valid() {
        let (gross, turnover) = portfolio_series(&[], &[], 0, 4).unwrap();
        assert!(gross.is_empty());
        assert!(turnover.is_empty());

        let (gross, turnover) = portfolio_series(&[], &[], 3, 0).unwrap();
        assert_eq!(gross, vec![0.0; 3]);
        assert_eq!(turnover, vec![0.0; 3]);
    }

    #[test]
    fn invalid_panel_lengths_return_errors() {
        assert!(portfolio_series(&[1.0], &[1.0], 2, 1).is_err());
        assert!(portfolio_series(&[], &[], usize::MAX, 2).is_err());
    }

    #[test]
    fn net_returns_reject_misaligned_inputs() {
        assert!(net_returns(&[0.1], &[], 5.0).is_err());
    }

    #[test]
    fn simulate_interval_start_rebalances_before_returns() {
        let result = simulate(
            &[0.1, 0.0, 0.0, 0.2, -0.1, 0.0],
            &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5],
            3,
            2,
            &[true, true, true],
            &[true, true],
            0.0,
            0.0,
            0.0,
            false,
        )
        .unwrap();

        // Start trades produce NAVs 1.1, 1.32, then 1.254 after market returns.
        assert_close(&result.equity, &[1.1, 1.32, 1.254]);
        assert_close(&result.returns, &[0.1, 0.2, -0.05]);
        assert_close(&result.turnover, &[1.0, 2.0, 1.0]);
        assert_close(&result.fees, &[0.0, 0.0, 0.0]);
        assert_close(
            &result.weights,
            &[1.0, 0.0, 0.0, 1.0, 0.594 / 1.254, 0.66 / 1.254],
        );
    }

    #[test]
    fn simulate_interval_end_rebalances_after_returns() {
        let result = simulate(
            &[0.1, 0.0, 0.0, 0.2, -0.1, 0.0],
            &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5],
            3,
            2,
            &[true, true, true],
            &[true, true],
            0.0,
            0.0,
            0.0,
            true,
        )
        .unwrap();

        // Each row earns returns on the holdings established at the prior close.
        assert_close(&result.equity, &[1.0, 1.0, 1.0]);
        assert_close(&result.returns, &[0.0, 0.0, 0.0]);
        assert_close(&result.turnover, &[1.0, 2.0, 1.0]);
        assert_close(&result.fees, &[0.0, 0.0, 0.0]);
        assert_close(&result.weights, &[1.0, 0.0, 0.0, 1.0, 0.5, 0.5]);
    }

    #[test]
    fn simulate_preserves_untraded_cash_column() {
        let result = simulate(
            &[0.0, 0.0],
            &[0.6, 0.4],
            1,
            2,
            &[true],
            &[true, false],
            0.0,
            0.0,
            0.0,
            false,
        )
        .unwrap();

        assert_close(&result.weights, &[0.6, 0.4]);
        assert_close(&result.turnover, &[0.6]);
        assert_close(&result.equity, &[1.0]);
    }

    #[test]
    fn simulate_rejects_trading_cost_that_exhausts_nav() {
        let error = simulate(
            &[0.0],
            &[1.0],
            1,
            1,
            &[true],
            &[true],
            10_000.0,
            0.0,
            0.0,
            false,
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "trading cost exhausts portfolio NAV");
    }

    #[test]
    fn simulate_rejects_length_mismatches() {
        let error =
            simulate(&[0.0], &[], 1, 1, &[true], &[true], 0.0, 0.0, 0.0, false).unwrap_err();
        assert_eq!(error.to_string(), "rv and pv must each have n * m elements");
    }

    #[test]
    fn value_and_drawdown_handle_empty_paths() {
        assert!(value_path(&[]).is_empty());
        assert_eq!(max_drawdown(&[],), 0.0);
        assert_eq!(max_drawdown(&[1.1, 1.2, 1.3]), 0.0);
        assert!((max_drawdown(&[1.1, 0.88, 1.0]) - (-0.2)).abs() < EPS);
    }

    #[test]
    fn numpy_sum_matches_plain_sum_and_is_deterministic() {
        for values in [
            (1..=5).map(f64::from).collect::<Vec<_>>(),
            (1..=20).map(f64::from).collect::<Vec<_>>(),
            (1..=300).map(f64::from).collect::<Vec<_>>(),
        ] {
            let expected: f64 = values.iter().sum();
            let actual = np_sum(&values);
            assert!((actual - expected).abs() < EPS);
            assert_eq!(actual, np_sum(&values));
        }
    }

    #[test]
    fn block_bootstrap_means_resamples_row_major_blocks() {
        let centred = [1.0, 2.0, 3.0, 4.0];
        let starts = [0, 2, 1, 0];
        let means = block_bootstrap_means(&centred, &starts, 2, 2, 2).unwrap();
        assert_close(&means, &[2.5, 2.0]);
    }

    #[test]
    fn paired_bootstrap_counts_nonpositive_growth_gaps() {
        let a = [0.1, -0.1, 0.2, -0.2];
        let b = a;
        let starts = [0, 2, 1, 0];
        let exceed =
            paired_bootstrap_exceed(&a, &b, &starts, 2, 2, 2, PairedStat::GrowthGap(0.0), 1e-12)
                .unwrap();
        assert_eq!(exceed, 2);
    }

    #[test]
    fn matched_rejects_overlay_total_loss() {
        assert!(matched(&[-1.1, 0.5], &[-2.0, 2.0]).is_none());
    }

    #[test]
    fn status_parse_and_as_str_round_trip() {
        let pairs = [
            (Status::Candidate, "candidate"),
            (Status::Backtested, "backtested"),
            (Status::InReview, "in_review"),
            (Status::Promoted, "promoted"),
            (Status::Rejected, "rejected"),
        ];
        for (status, label) in pairs {
            assert_eq!(status.as_str(), label);
            assert_eq!(Status::parse(label).unwrap(), status);
        }
        assert!(Status::parse("x").is_err());
    }

    #[test]
    fn next_status_transitions_and_rejects_invalid_pairs() {
        let statuses = [
            Status::Candidate,
            Status::Backtested,
            Status::InReview,
            Status::Promoted,
            Status::Rejected,
        ];
        let events = [
            "backtest",
            "discard",
            "request_approval",
            "integrate",
            "reject",
            "promote",
        ];
        let allowed = [
            (Status::Candidate, "backtest", Status::Backtested),
            (Status::Backtested, "backtest", Status::Backtested),
            (Status::Candidate, "discard", Status::Rejected),
            (Status::Backtested, "request_approval", Status::InReview),
            (Status::Backtested, "integrate", Status::Promoted),
            (Status::InReview, "reject", Status::Rejected),
            (Status::InReview, "promote", Status::Promoted),
        ];

        for (from, event, expected) in allowed {
            assert_eq!(next_status(from, event).unwrap(), expected);
        }

        for status in statuses {
            for event in events {
                let is_allowed = allowed
                    .iter()
                    .any(|(from, ev, _)| *from == status && *ev == event);
                let res = next_status(status, event);
                if is_allowed {
                    assert!(res.is_ok());
                } else {
                    let err = res.unwrap_err();
                    assert_eq!(err.to_string(), "invalid status transition");
                }
            }
        }

        for status in statuses {
            let err = next_status(status, "unknown_event").unwrap_err();
            assert_eq!(err.to_string(), "invalid status transition");
        }
    }

    #[test]
    fn select_snapshots_asof_rules_and_cutoff() {
        let s_a: Vec<String> = vec![];
        let s_b: Vec<String> = vec![];
        let s_c = vec!["a".to_string()];
        let s_d = vec!["b".to_string()];
        let snapshots = [
            SnapshotRef {
                generated_at: 10,
                snapshot_id: "a",
                supersedes: &s_a,
                window: Some((0, 5)),
                producer: None,
            },
            SnapshotRef {
                generated_at: 20,
                snapshot_id: "b",
                supersedes: &s_b,
                window: Some((0, 5)),
                producer: None,
            },
            SnapshotRef {
                generated_at: 30,
                snapshot_id: "c",
                supersedes: &s_c,
                window: None,
                producer: None,
            },
            SnapshotRef {
                generated_at: 40,
                snapshot_id: "d",
                supersedes: &s_d,
                window: None,
                producer: None,
            },
        ];

        // Cutoff excludes later snapshots.
        assert_eq!(select_snapshots_asof(&snapshots, Some(20), true), vec![1]);

        // Same-window re-collection drops earlier one; supersedes drops named one without window.
        assert_eq!(select_snapshots_asof(&snapshots, None, true), vec![2, 3]);

        // Superseding snapshot after cutoff does not drop anything.
        let s_late = vec!["x".to_string()];
        let late_snapshots = [
            SnapshotRef {
                generated_at: 10,
                snapshot_id: "x",
                supersedes: &s_a,
                window: None,
                producer: None,
            },
            SnapshotRef {
                generated_at: 50,
                snapshot_id: "y",
                supersedes: &s_late,
                window: None,
                producer: None,
            },
        ];
        assert_eq!(
            select_snapshots_asof(&late_snapshots, Some(20), true),
            vec![0]
        );

        // Ties on generated_at are ordered by snapshot_id.
        let tie_snapshots = [
            SnapshotRef {
                generated_at: 10,
                snapshot_id: "s2",
                supersedes: &s_a,
                window: None,
                producer: None,
            },
            SnapshotRef {
                generated_at: 10,
                snapshot_id: "s1",
                supersedes: &s_a,
                window: None,
                producer: None,
            },
        ];
        assert_eq!(
            select_snapshots_asof(&tie_snapshots, None, true),
            vec![1, 0]
        );
    }

    #[test]
    fn a_window_is_replaced_by_its_own_producer_only() {
        let none: Vec<String> = vec![];
        let snap = |generated_at, snapshot_id, producer| SnapshotRef {
            generated_at,
            snapshot_id,
            supersedes: &none,
            window: Some((0, 5)),
            producer,
        };
        let day = [
            snap(10, "a1", Some("a")),
            snap(20, "b1", Some("b")),
            snap(30, "a2", Some("a")),
            snap(40, "x1", None),
            snap(50, "x2", None),
        ];
        assert_eq!(
            replaced_snapshots(&day, true),
            vec![("a1", "a2"), ("x1", "x2")]
        );
        assert_eq!(select_snapshots_asof(&day, None, true), vec![1, 2, 4]);
        assert_eq!(select_snapshots_asof(&day, None, false), vec![4]);
    }

    #[test]
    fn axiom_transitions_and_promotions_match_table() {
        let prevs = [
            None,
            Some("shadow"),
            Some("probation"),
            Some("active"),
            Some("retired"),
            Some("x"),
        ];
        let tos = ["shadow", "probation", "active", "retired", "x"];
        let expected_allowed = [
            (None, "shadow"),
            (Some("shadow"), "probation"),
            (Some("probation"), "active"),
            (Some("shadow"), "retired"),
            (Some("probation"), "retired"),
            (Some("active"), "retired"),
            (Some("retired"), "retired"),
            (Some("x"), "retired"),
            (Some("probation"), "shadow"),
            (Some("active"), "shadow"),
        ];
        let expected_promotion = [(Some("shadow"), "probation"), (Some("probation"), "active")];

        for prev in prevs {
            for to in tos {
                let want_allowed = expected_allowed.contains(&(prev, to));
                let want_promo = expected_promotion.contains(&(prev, to));
                assert_eq!(
                    axiom_transition_allowed(prev, to),
                    want_allowed,
                    "allowed mismatch for prev={prev:?}, to={to:?}"
                );
                assert_eq!(
                    axiom_is_promotion(prev, to),
                    want_promo,
                    "promotion mismatch for prev={prev:?}, to={to:?}"
                );
            }
        }
    }

    #[test]
    fn fate_covers_edge_overlay_and_missing_book() {
        let bars = FateBars {
            dsr_min: 0.95,
            alpha: 0.05,
            max_drawdown_worsening: 0.02,
            max_correlation: 0.5,
        };
        let good = Judged {
            dsr: 0.99,
            net_sharpe: Some(1.5),
            p_standalone: 0.01,
            p_incremental: 0.01,
            drawdown_worsening: Some(0.0),
            correlation: Some(0.9),
            synthetic_book: false,
            absent_book: false,
            overlay: None,
        };
        assert_eq!(fate(&[], &good, &bars).0, "integrate");
        assert_eq!(fate(&["X".to_string()], &good, &bars).0, "discard");
        let redundant = Judged {
            p_incremental: 0.05,
            ..good
        };
        assert_eq!(fate(&[], &redundant, &bars).1, vec!["REDUNDANT_WITH_MAIN"]);
        let alone = Judged {
            absent_book: true,
            ..good
        };
        assert_eq!(
            fate(&[], &alone, &bars),
            (
                "keep_independent",
                vec!["STANDALONE_EDGE".to_string(), "NO_MAIN_BOOK".to_string()]
            )
        );
        let overlay = Judged {
            overlay: Some(JudgedOverlay {
                p: 0.01,
                p_downside: 0.01,
                p_growth: 0.01,
                drawdown_gain: None,
            }),
            ..good
        };
        assert_eq!(fate(&[], &overlay, &bars).0, "discard");
    }

    #[test]
    fn an_exploration_names_each_reason_once() {
        let reasons = ["A".to_string(), "B".to_string(), "A".to_string()];
        let got = explore_decision(&reasons, Some("B"), "synthetic", true, true, true);
        assert_eq!(
            got,
            (
                "insufficient_evidence",
                vec!["B".to_string(), "A".to_string()]
            )
        );
        let lookahead = ["LOOKAHEAD_DETECTED".to_string()];
        assert_eq!(
            explore_decision(&lookahead, Some("B"), "synthetic", true, true, true).0,
            "reject"
        );
    }

    #[test]
    fn an_exact_sum_keeps_what_plain_addition_loses() {
        assert_eq!(exact_sum([1e100, 1.0, -1e100]), 1.0);
        assert_eq!(exact_sum([0.1; 10]), 1.0);
        assert_eq!(exact_sum([]), 0.0);
        // Exactly half a unit, then a little more: rounds up, not to even.
        let unit = f64::EPSILON;
        assert_eq!(exact_sum([1.0, unit / 2.0, 1e-30]), 1.0 + unit);
        assert_eq!(exact_sum([1.0, unit / 2.0]), 1.0);
    }

    #[test]
    fn an_observation_that_names_both_rivals_counts_once() {
        let says = |says: Vec<(usize, bool)>| Observation {
            id_rank: 0,
            family: 0,
            ratio: 3.0,
            reliability: 1.0,
            copied: false,
            says,
        };
        let belief = bayes_update(&[0.5, 0.5], &[says(vec![(0, true), (1, false)])]).unwrap();
        assert!((belief.posterior[0] - 0.75).abs() < 1e-12);
        let mut other = says(vec![(0, false)]);
        other.id_rank = 1;
        let belief = bayes_update(&[0.5, 0.5], &[says(vec![(0, true)]), other]).unwrap();
        assert_eq!(belief.posterior, vec![0.5, 0.5]);
        assert_eq!(belief.contested[0].observations, vec![0, 1]);
        assert!(bayes_update(&[1.0], &[says(vec![(3, true)])]).is_ok());
    }

    #[test]
    fn a_lot_is_long_term_the_day_after_its_first_year() {
        assert!(!is_long_term(Some((2025, 11, 8)), (2026, 11, 8)));
        assert!(is_long_term(Some((2025, 11, 8)), (2026, 11, 9)));
        assert!(!is_long_term(Some((2024, 2, 29)), (2025, 2, 28)));
        assert!(is_long_term(Some((2024, 2, 29)), (2025, 3, 1)));
        assert!(!is_long_term(None, (2026, 11, 9)));
    }

    #[test]
    fn a_sale_picks_lots_by_method_and_reports_what_is_missing() {
        let lot = |value, basis, acquired| Lot {
            value,
            basis,
            acquired,
        };
        let lots = [
            lot(100.0, Some(50.0), None),
            lot(100.0, Some(120.0), Some((2026, 1, 1))),
            lot(100.0, None, Some((2020, 1, 1))),
        ];
        let picks = |method| {
            let (sold, missing) = plan_sale(&lots, 1000.0, (2026, 11, 8), method).unwrap();
            assert_eq!(missing, 700.0);
            sold.iter().map(|x| x.lot).collect::<Vec<_>>()
        };
        assert_eq!(picks(LotMethod::Fifo), vec![2, 1, 0]);
        assert_eq!(picks(LotMethod::Hifo), vec![1, 0, 2]);
        let rates = LotMethod::MinTax {
            short: 0.4,
            long: 0.1,
        };
        assert_eq!(picks(rates), vec![1, 2, 0]);
        assert!(plan_sale(&[lot(f64::NAN, None, None)], 1.0, (2026, 1, 1), rates).is_err());
        assert!(is_wash_sale(-1.0, &[-30]) && !is_wash_sale(-1.0, &[31]));
        assert!(!is_wash_sale(0.0, &[0]));
    }

    #[test]
    fn holm_steps_down_in_the_input_order() {
        let adjusted = holm_adjust(&[0.04, 0.01, 0.03]).unwrap();
        assert_eq!(adjusted, vec![0.06, 0.03, 0.06]);
        assert!(holm_adjust(&[f64::NAN]).is_err());
        assert!(holm_adjust(&[1.1]).is_err());
        assert!(holm_adjust(&[]).unwrap().is_empty());
    }

    #[test]
    fn cost_stress_without_trading_never_breaks_even() {
        let (rows, breakeven) = cost_stress(&[0.01, 0.03], &[0.0, 0.0], 5.0, &[1.0], 1.0).unwrap();
        assert_eq!(rows[0].0, 0.02);
        assert!(breakeven.is_infinite());
        assert!(cost_stress(&[0.01], &[-1.0], 5.0, &[1.0], 1.0).is_err());
    }

    #[test]
    fn least_trading_skips_gaps_and_moves_within_an_instrument() {
        // Two columns of instrument 0, one of instrument 1; no price moves.
        let weights = [0.5, 0.0, 0.5, 0.0, 0.5, 0.2, 0.0, 0.5, 0.0];
        let returns = [0.0; 9];
        let all = least_trading(&weights, &returns, &[0, 0, 1], &[true, true]).unwrap();
        assert_eq!(all, vec![0.0, 0.3, 0.2]);
        let gap = least_trading(&weights, &returns, &[0, 0, 1], &[false, true]).unwrap();
        assert_eq!(gap, vec![0.0, 0.0, 0.2]);
        assert!(least_trading(&weights, &returns, &[0, 2, 1], &[true, true]).is_err());
    }

    #[test]
    fn a_perfectly_timed_signal_beats_its_slides() {
        let returns = [0.01, -0.02, 0.03, -0.01, 0.02, -0.03];
        let weights = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        let (observed, count) = slides(&weights, &returns, 1, &[1, 3, 5]).unwrap();
        assert!(observed > 0.0);
        assert_eq!(count, 0);
        // A slide by an even number of days gives the same positions back.
        assert_eq!(slides(&weights, &returns, 1, &[2, 4]).unwrap().1, 2);
    }

    #[test]
    fn bracket_tax_and_marginal_rate_match_reference() {
        let brackets = [(0.0, 0.1), (10000.0, 0.2), (50000.0, 0.3)];
        assert!((bracket_tax(&brackets, 0.0) - 0.0).abs() < EPS);
        assert!((bracket_tax(&brackets, -5.0) - 0.0).abs() < EPS);
        assert!((bracket_tax(&brackets, 5000.0) - 500.0).abs() < EPS);
        assert!((bracket_tax(&brackets, 10000.0) - 1000.0).abs() < EPS);
        assert!((bracket_tax(&brackets, 30000.0) - 5000.0).abs() < EPS);
        assert!((bracket_tax(&brackets, 80000.0) - 18000.0).abs() < EPS);

        assert!((marginal_bracket_rate(&brackets, 5000.0).unwrap() - 0.1).abs() < EPS);
        assert!((marginal_bracket_rate(&brackets, 10000.0).unwrap() - 0.1).abs() < EPS);
        assert!((marginal_bracket_rate(&brackets, 10001.0).unwrap() - 0.2).abs() < EPS);
        assert_eq!(
            marginal_bracket_rate(&[], 1000.0),
            Err(CoreError("empty brackets"))
        );
    }

    #[test]
    fn net_capital_cases() {
        let a = net_capital(100.0, 50.0, 200.0, 3000.0, 0.0, 0.0);
        assert!((a.ordinary_gain - 100.0).abs() < EPS);
        assert!((a.gain_28 - 50.0).abs() < EPS);
        assert!((a.gain_pref - 200.0).abs() < EPS);
        assert!((a.loss_deduction - 0.0).abs() < EPS);

        let b = net_capital(-5000.0, 0.0, 0.0, 3000.0, 0.0, 0.0);
        assert!((b.loss_deduction - 3000.0).abs() < EPS);
        assert!((b.carry_st_out - 2000.0).abs() < EPS);

        let c = net_capital(1000.0, 0.0, -4000.0, 3000.0, 0.0, 0.0);
        assert!((c.ordinary_gain - 0.0).abs() < EPS);
        assert!((c.loss_deduction - 3000.0).abs() < EPS);
        assert!((c.carry_lt_out - 0.0).abs() < EPS);
    }

    #[test]
    fn signal_weights_zeroes_values_below_threshold_and_nan() {
        let out = signal_weights(&[0.05, f64::NAN, 0.4, 0.2], 1, 4, 0.1, 1.0, true).unwrap();
        assert_close(&out, &[0.0, 0.0, 2.0 / 3.0, 1.0 / 3.0]);
    }

    #[test]
    fn signal_weights_long_only_drops_negatives() {
        let out = signal_weights(&[0.3, -0.2, 0.1], 1, 3, 0.0, 1.0, true).unwrap();
        assert_close(&out, &[0.75, 0.0, 0.25]);
    }

    #[test]
    fn signal_weights_demeans_over_all_columns_when_not_long_only() {
        let out = signal_weights(&[0.3, 0.1, 0.0, -0.2], 1, 4, 0.0, 2.0, false).unwrap();
        assert_close(&out, &[5.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0, -5.0 / 6.0]);
        assert!((out.iter().sum::<f64>()).abs() < EPS);
        assert!((out.iter().map(|v| v.abs()).sum::<f64>() - 2.0).abs() < EPS);
    }

    #[test]
    fn signal_weights_all_zero_row_stays_zero() {
        let out = signal_weights(&[0.0, f64::NAN, 0.0], 1, 3, 0.0, 2.0, false).unwrap();
        assert_close(&out, &[0.0, 0.0, 0.0]);
    }

    /// Values whose plain and pairwise sums differ, so a change of order shows.
    fn uneven(n: usize) -> Vec<f64> {
        (0..n).map(|i| 0.1 / (i as f64 + 3.0)).collect()
    }

    #[test]
    fn turnover_adds_up_pairwise_from_eight_assets_on() {
        let target = uneven(40);
        let weights = [target.clone(), target.clone()].concat();
        let (_, turnover) = portfolio_series(&weights, &[100.0; 80], 2, 40).unwrap();
        assert_eq!(turnover[1], np_sum(&target));
        assert_ne!(turnover[1], target.iter().fold(0.0, |sum, v| sum + v));
    }

    #[test]
    fn signal_weights_divide_before_they_scale() {
        let signal = uneven(5);
        let scale = signal.iter().fold(0.0, |sum, v| sum + v);
        let out = signal_weights(&signal, 1, 5, 0.0, 0.7, true).unwrap();
        let expected: Vec<f64> = signal.iter().map(|v| v / scale * 0.7).collect();
        assert_eq!(out, expected);
    }

    #[test]
    fn signal_weights_rejects_wrong_length() {
        assert!(signal_weights(&[0.1, 0.2, 0.3], 2, 2, 0.0, 1.0, false).is_err());
    }
}
