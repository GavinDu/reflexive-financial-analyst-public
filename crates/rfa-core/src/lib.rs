//! Dependency-free numerical primitives for portfolio backtests.

use std::error::Error;
use std::fmt;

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

/// Advance a candidate status according to the registry transition rules.
pub fn next_status(status: Status, event: &str) -> Result<Status, CoreError> {
    match (status, event) {
        (Status::Candidate | Status::Backtested, "backtest") => Ok(Status::Backtested),
        (Status::Backtested, "request_approval") => Ok(Status::InReview),
        (Status::InReview, "reject") => Ok(Status::Rejected),
        (Status::InReview, "promote") => Ok(Status::Promoted),
        _ => Err(CoreError("invalid status transition")),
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
}

/// Select snapshot indices visible as of `cutoff` (microseconds since Unix epoch).
pub fn select_snapshots_asof(snapshots: &[SnapshotRef<'_>], cutoff: Option<i64>) -> Vec<usize> {
    use std::collections::{HashMap, HashSet};

    let mut kept_indices: Vec<usize> = snapshots
        .iter()
        .enumerate()
        .filter_map(|(idx, s)| match cutoff {
            Some(c) if s.generated_at > c => None,
            _ => Some(idx),
        })
        .collect();

    kept_indices.sort_by(|&a, &b| {
        let sa = &snapshots[a];
        let sb = &snapshots[b];
        (sa.generated_at, sa.snapshot_id).cmp(&(sb.generated_at, sb.snapshot_id))
    });

    let mut superseded: HashSet<&str> = HashSet::new();
    let mut latest_for_window: HashMap<(i64, i64), &str> = HashMap::new();

    for &idx in &kept_indices {
        let snap = &snapshots[idx];
        for id in snap.supersedes {
            superseded.insert(id.as_str());
        }
        if let Some(window) = snap.window {
            if let Some(&prev_id) = latest_for_window.get(&window) {
                superseded.insert(prev_id);
            }
            latest_for_window.insert(window, snap.snapshot_id);
        }
    }

    kept_indices
        .into_iter()
        .filter(|&idx| !superseded.contains(snapshots[idx].snapshot_id))
        .collect()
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
    let comparator: Vec<f64> = kc.iter().map(|value| value.min(0.0).powi(2)).collect();
    let overlay: Vec<f64> = x.iter().map(|value| value.min(0.0).powi(2)).collect();
    np_mean(&comparator) - np_mean(&overlay)
}

/// Overlay mean log-growth minus matched-comparator growth, plus the margin.
pub fn overlay_growth_gap(x: &[f64], c: &[f64], margin_daily: f64) -> f64 {
    let Some(kc) = matched(x, c) else {
        return f64::NAN;
    };
    let differences: Vec<f64> = x
        .iter()
        .zip(&kc)
        .map(|(overlay, comparator)| overlay.ln_1p() - comparator.ln_1p())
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

/// Inputs for the CVaR allocation linear program.
pub struct CvarInputs<'a> {
    pub r: &'a [f64],
    pub s: usize,
    pub n: usize,
    pub mu: &'a [f64],
    pub w_prev: &'a [f64],
    pub cost: &'a [f64],
    pub es_budget: f64,
    pub w_max: &'a [f64],
    pub w_min: &'a [f64],
    pub alpha: f64,
    pub turnover_cap: Option<f64>,
    pub sell_cost: &'a [f64],
    pub sell_allowed: &'a [bool],
}

/// Solve the CVaR allocation LP. Returns `None` when no solution is available.
pub fn cvar_lp(inp: &CvarInputs<'_>) -> Result<Option<Vec<f64>>, CoreError> {
    use microlp::{ComparisonOp, OptimizationDirection, Problem};

    let n = inp.n;
    let s = inp.s;
    if inp.r.len() != s.saturating_mul(n)
        || [
            inp.mu.len(),
            inp.w_prev.len(),
            inp.cost.len(),
            inp.w_max.len(),
            inp.w_min.len(),
            inp.sell_cost.len(),
            inp.sell_allowed.len(),
        ]
        .iter()
        .any(|&len| len != n)
    {
        return Err(CoreError("CVaR input length mismatch"));
    }

    let mut problem = Problem::new(OptimizationDirection::Minimize);
    let mut vars = Vec::with_capacity(3 * n + 1 + s);
    let mut w = Vec::with_capacity(n);
    let mut t = Vec::with_capacity(n);
    let mut u = Vec::with_capacity(s);
    let mut sell = Vec::with_capacity(n);

    for i in 0..n {
        let v = problem.add_var(-inp.mu[i], (inp.w_min[i], inp.w_max[i]));
        w.push(v);
        vars.push(v);
    }
    for &cost in inp.cost.iter().take(n) {
        let v = problem.add_var(cost, (0.0, f64::INFINITY));
        t.push(v);
        vars.push(v);
    }
    let zeta = problem.add_var(0.0, (f64::NEG_INFINITY, f64::INFINITY));
    vars.push(zeta);
    for _ in 0..s {
        let v = problem.add_var(0.0, (0.0, f64::INFINITY));
        u.push(v);
        vars.push(v);
    }
    for i in 0..n {
        let bounds = if inp.sell_allowed[i] {
            (0.0, f64::INFINITY)
        } else {
            (0.0, 0.0)
        };
        let v = problem.add_var(inp.sell_cost[i], bounds);
        sell.push(v);
        vars.push(v);
    }

    for (k, &u_k) in u.iter().enumerate().take(s) {
        let mut terms: Vec<_> = (0..n).map(|i| (w[i], -inp.r[k * n + i])).collect();
        terms.push((zeta, -1.0));
        terms.push((u_k, -1.0));
        problem.add_constraint(&terms, ComparisonOp::Le, 0.0);
    }

    let mut es_terms = vec![(zeta, 1.0)];
    let denominator = (1.0 - inp.alpha) * s as f64;
    for &v in &u {
        es_terms.push((v, 1.0 / denominator));
    }
    problem.add_constraint(&es_terms, ComparisonOp::Le, inp.es_budget);

    for i in 0..n {
        problem.add_constraint([(w[i], 1.0), (t[i], -1.0)], ComparisonOp::Le, inp.w_prev[i]);
        problem.add_constraint(
            [(w[i], -1.0), (t[i], -1.0)],
            ComparisonOp::Le,
            -inp.w_prev[i],
        );
    }
    if let Some(cap) = inp.turnover_cap {
        let terms: Vec<_> = t.iter().map(|&v| (v, 1.0)).collect();
        problem.add_constraint(&terms, ComparisonOp::Le, cap);
    }
    for i in 0..n {
        problem.add_constraint(
            [(w[i], -1.0), (sell[i], -1.0)],
            ComparisonOp::Le,
            -inp.w_prev[i],
        );
    }
    let terms: Vec<_> = w.iter().map(|&v| (v, 1.0)).collect();
    problem.add_constraint(&terms, ComparisonOp::Eq, 1.0);

    match problem.solve() {
        Ok(outcome) => match outcome.into_solution() {
            Ok(solution) => Ok(Some(vars.iter().map(|&v| solution.var_value(v)).collect())),
            Err(_) => Ok(None),
        },
        Err(_) => Ok(None),
    }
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
        let events = ["backtest", "request_approval", "reject", "promote"];
        let allowed = [
            (Status::Candidate, "backtest", Status::Backtested),
            (Status::Backtested, "backtest", Status::Backtested),
            (Status::Backtested, "request_approval", Status::InReview),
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
            },
            SnapshotRef {
                generated_at: 20,
                snapshot_id: "b",
                supersedes: &s_b,
                window: Some((0, 5)),
            },
            SnapshotRef {
                generated_at: 30,
                snapshot_id: "c",
                supersedes: &s_c,
                window: None,
            },
            SnapshotRef {
                generated_at: 40,
                snapshot_id: "d",
                supersedes: &s_d,
                window: None,
            },
        ];

        // Cutoff excludes later snapshots.
        assert_eq!(select_snapshots_asof(&snapshots, Some(20)), vec![1]);

        // Same-window re-collection drops earlier one; supersedes drops named one without window.
        assert_eq!(select_snapshots_asof(&snapshots, None), vec![2, 3]);

        // Superseding snapshot after cutoff does not drop anything.
        let s_late = vec!["x".to_string()];
        let late_snapshots = [
            SnapshotRef {
                generated_at: 10,
                snapshot_id: "x",
                supersedes: &s_a,
                window: None,
            },
            SnapshotRef {
                generated_at: 50,
                snapshot_id: "y",
                supersedes: &s_late,
                window: None,
            },
        ];
        assert_eq!(select_snapshots_asof(&late_snapshots, Some(20)), vec![0]);

        // Ties on generated_at are ordered by snapshot_id.
        let tie_snapshots = [
            SnapshotRef {
                generated_at: 10,
                snapshot_id: "s2",
                supersedes: &s_a,
                window: None,
            },
            SnapshotRef {
                generated_at: 10,
                snapshot_id: "s1",
                supersedes: &s_a,
                window: None,
            },
        ];
        assert_eq!(select_snapshots_asof(&tie_snapshots, None), vec![1, 0]);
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
    fn cvar_lp_prefers_the_higher_return_asset() {
        let n = 2;
        let s = 2;
        let r = vec![0.01, 0.0, -0.01, 0.0];
        let mu = vec![0.02, 0.0];
        let w_prev = vec![0.5, 0.5];
        let cost = vec![0.0, 0.0];
        let w_max = vec![1.0, 1.0];
        let w_min = vec![0.0, 0.0];
        let sell_cost = vec![0.0, 0.0];
        let sell_allowed = vec![true, true];
        let inp = CvarInputs {
            r: &r,
            s,
            n,
            mu: &mu,
            w_prev: &w_prev,
            cost: &cost,
            es_budget: 1.0,
            w_max: &w_max,
            w_min: &w_min,
            alpha: 0.95,
            turnover_cap: None,
            sell_cost: &sell_cost,
            sell_allowed: &sell_allowed,
        };
        let res = cvar_lp(&inp).expect("cvar_lp should succeed");
        let x = res.expect("should return Some");
        assert_eq!(x.len(), 3 * n + 1 + s);
        let w = &x[..n];
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(w[0] > 0.999);
    }

    #[test]
    fn cvar_lp_tight_budget_moves_weight_to_the_safe_asset() {
        let n = 2;
        let s = 2;
        let r = vec![-0.10, 0.0, -0.10, 0.0];
        let mu = vec![0.02, 0.0];
        let w_prev = vec![0.5, 0.5];
        let cost = vec![0.0, 0.0];
        let w_max = vec![1.0, 1.0];
        let w_min = vec![0.0, 0.0];
        let sell_cost = vec![0.0, 0.0];
        let sell_allowed = vec![true, true];
        let inp = CvarInputs {
            r: &r,
            s,
            n,
            mu: &mu,
            w_prev: &w_prev,
            cost: &cost,
            es_budget: 0.02,
            w_max: &w_max,
            w_min: &w_min,
            alpha: 0.95,
            turnover_cap: None,
            sell_cost: &sell_cost,
            sell_allowed: &sell_allowed,
        };
        let res = cvar_lp(&inp).expect("cvar_lp should succeed");
        let x = res.expect("should return Some");
        assert_eq!(x.len(), 3 * n + 1 + s);
        let w = &x[..n];
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(w[0] <= 0.2 + 1e-9);
        assert!(w[0] > 0.0);
    }

    #[test]
    fn cvar_lp_zero_turnover_cap_keeps_the_prior_book() {
        let n = 2;
        let s = 2;
        let r = vec![0.01, 0.0, -0.01, 0.0];
        let mu = vec![0.02, 0.0];
        let w_prev = vec![0.5, 0.5];
        let cost = vec![0.0, 0.0];
        let w_max = vec![1.0, 1.0];
        let w_min = vec![0.0, 0.0];
        let sell_cost = vec![0.0, 0.0];
        let sell_allowed = vec![true, true];
        let inp = CvarInputs {
            r: &r,
            s,
            n,
            mu: &mu,
            w_prev: &w_prev,
            cost: &cost,
            es_budget: 1.0,
            w_max: &w_max,
            w_min: &w_min,
            alpha: 0.95,
            turnover_cap: Some(0.0),
            sell_cost: &sell_cost,
            sell_allowed: &sell_allowed,
        };
        let res = cvar_lp(&inp).expect("cvar_lp should succeed");
        let x = res.expect("should return Some");
        assert_eq!(x.len(), 3 * n + 1 + s);
        let w = &x[..n];
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!((w[0] - 0.5).abs() < 1e-9);
        assert!((w[1] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn cvar_lp_infeasible_budget_returns_none() {
        let n = 1;
        let s = 2;
        let r = vec![-0.5, -0.5];
        let mu = vec![0.0];
        let w_prev = vec![1.0];
        let cost = vec![0.0];
        let w_max = vec![1.0];
        let w_min = vec![0.0];
        let sell_cost = vec![0.0];
        let sell_allowed = vec![true];
        let inp = CvarInputs {
            r: &r,
            s,
            n,
            mu: &mu,
            w_prev: &w_prev,
            cost: &cost,
            es_budget: 0.0,
            w_max: &w_max,
            w_min: &w_min,
            alpha: 0.95,
            turnover_cap: None,
            sell_cost: &sell_cost,
            sell_allowed: &sell_allowed,
        };
        let result = cvar_lp(&inp);
        assert!(matches!(result, Ok(None)));
    }

    #[test]
    fn cvar_lp_rejects_mismatched_lengths() {
        let n = 2;
        let s = 2;
        let r = vec![0.01, 0.0, -0.01, 0.0];
        let mu = vec![0.02];
        let w_prev = vec![0.5, 0.5];
        let cost = vec![0.0, 0.0];
        let w_max = vec![1.0, 1.0];
        let w_min = vec![0.0, 0.0];
        let sell_cost = vec![0.0, 0.0];
        let sell_allowed = vec![true, true];
        let inp = CvarInputs {
            r: &r,
            s,
            n,
            mu: &mu,
            w_prev: &w_prev,
            cost: &cost,
            es_budget: 1.0,
            w_max: &w_max,
            w_min: &w_min,
            alpha: 0.95,
            turnover_cap: None,
            sell_cost: &sell_cost,
            sell_allowed: &sell_allowed,
        };
        assert!(cvar_lp(&inp).is_err());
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
