//! PyO3 bindings for `rfa-core` value path.
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rfa_core::{accounts, allocation, causes, impact};

type PyArrayPair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
type PySimulateOutput<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

fn err(e: rfa_core::CoreError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn check_2d(
    weights: &PyReadonlyArray2<f64>,
    close: &PyReadonlyArray2<f64>,
) -> PyResult<(usize, usize)> {
    let w = weights.as_array().dim();
    let c = close.as_array().dim();
    if w != c {
        return Err(PyValueError::new_err(
            "weights and close must have the same shape",
        ));
    }
    Ok(w)
}

fn check_1d(a: &PyReadonlyArray1<f64>, b: &PyReadonlyArray1<f64>, what: &str) -> PyResult<()> {
    if a.len()? != b.len()? {
        return Err(PyValueError::new_err(format!(
            "{what} must have equal lengths"
        )));
    }
    Ok(())
}

// Copy in logical (row-major for 2-D) order so non-contiguous views work.
// `as_slice()` would reject non-contiguous arrays; `as_array()` iterates logically.
fn to_vec_2d(a: &PyReadonlyArray2<f64>) -> Vec<f64> {
    a.as_array().iter().copied().collect()
}

fn to_vec_1d(a: &PyReadonlyArray1<f64>) -> Vec<f64> {
    a.as_array().iter().copied().collect()
}

#[pyfunction]
fn portfolio_series<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray2<f64>,
    close: PyReadonlyArray2<f64>,
) -> PyResult<PyArrayPair<'py>> {
    let (rows, cols) = check_2d(&weights, &close)?;
    let w = to_vec_2d(&weights);
    let c = to_vec_2d(&close);
    let (gross, turnover) = rfa_core::portfolio_series(&w, &c, rows, cols).map_err(err)?;
    Ok((gross.into_pyarray(py), turnover.into_pyarray(py)))
}

#[pyfunction]
fn signal_weights<'py>(
    py: Python<'py>,
    signal_2d: PyReadonlyArray2<f64>,
    threshold: f64,
    gross: f64,
    long_only: bool,
) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
    let (rows, cols) = signal_2d.as_array().dim();
    let sig = to_vec_2d(&signal_2d);
    let out =
        rfa_core::signal_weights(&sig, rows, cols, threshold, gross, long_only).map_err(err)?;
    let arr = numpy::PyArray1::from_vec(py, out)
        .reshape([rows, cols])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr)
}

#[pyfunction]
fn net_returns<'py>(
    py: Python<'py>,
    gross: PyReadonlyArray1<f64>,
    turnover: PyReadonlyArray1<f64>,
    cost_bps: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    check_1d(&gross, &turnover, "gross and turnover")?;
    let g = to_vec_1d(&gross);
    let t = to_vec_1d(&turnover);
    Ok(rfa_core::net_returns(&g, &t, cost_bps)
        .map_err(err)?
        .into_pyarray(py))
}

#[pyfunction]
fn value_path<'py>(
    py: Python<'py>,
    net: PyReadonlyArray1<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n = to_vec_1d(&net);
    Ok(rfa_core::value_path(&n).into_pyarray(py))
}

#[pyfunction]
fn reallocation_log(
    value: PyReadonlyArray1<f64>,
    turnover: PyReadonlyArray1<f64>,
) -> PyResult<Vec<(usize, f64, f64)>> {
    check_1d(&value, &turnover, "value and turnover")?;
    let v = to_vec_1d(&value);
    let t = to_vec_1d(&turnover);
    rfa_core::reallocation_log(&v, &t).map_err(err)
}

#[pyfunction]
fn max_drawdown(value: PyReadonlyArray1<f64>) -> PyResult<f64> {
    let v = to_vec_1d(&value);
    Ok(rfa_core::max_drawdown(&v))
}

#[pyfunction]
fn next_status(status: &str, event: &str) -> PyResult<String> {
    let current = rfa_core::Status::parse(status).map_err(err)?;
    let next = rfa_core::next_status(current, event).map_err(err)?;
    Ok(next.as_str().to_string())
}

#[pyfunction]
fn bracket_tax(brackets: Vec<(f64, f64)>, income: f64) -> f64 {
    rfa_core::bracket_tax(&brackets, income)
}

#[pyfunction]
fn marginal_bracket_rate(brackets: Vec<(f64, f64)>, income: f64) -> PyResult<f64> {
    rfa_core::marginal_bracket_rate(&brackets, income).map_err(err)
}

#[pyfunction]
fn net_capital(
    st: f64,
    lt28: f64,
    ltg: f64,
    limit: f64,
    carry_st: f64,
    carry_lt: f64,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let r = rfa_core::net_capital(st, lt28, ltg, limit, carry_st, carry_lt);
    (
        r.ordinary_gain,
        r.gain_28,
        r.gain_pref,
        r.loss_deduction,
        r.carry_st_out,
        r.carry_lt_out,
        r.net_gain,
    )
}

#[pyfunction]
#[pyo3(signature = (prev, to))]
fn axiom_transition_allowed(prev: Option<&str>, to: &str) -> bool {
    rfa_core::axiom_transition_allowed(prev, to)
}

#[pyfunction]
#[pyo3(signature = (prev, to))]
fn axiom_is_promotion(prev: Option<&str>, to: &str) -> bool {
    rfa_core::axiom_is_promotion(prev, to)
}

/// One manifest: generated at, id, ids it supersedes, window, producer.
type PySnapshot = (i64, String, Vec<String>, Option<(i64, i64)>, Option<String>);

fn snapshot_refs(snapshots: &[PySnapshot]) -> Vec<rfa_core::SnapshotRef<'_>> {
    snapshots
        .iter()
        .map(
            |(generated_at, snapshot_id, supersedes, window, producer)| rfa_core::SnapshotRef {
                generated_at: *generated_at,
                snapshot_id,
                supersedes,
                window: *window,
                producer: producer.as_deref(),
            },
        )
        .collect()
}

#[pyfunction]
fn replaced_snapshots(snapshots: Vec<PySnapshot>, by_producer: bool) -> Vec<(String, String)> {
    rfa_core::replaced_snapshots(&snapshot_refs(&snapshots), by_producer)
        .into_iter()
        .map(|(old, new)| (old.to_string(), new.to_string()))
        .collect()
}

#[pyfunction]
#[pyo3(signature = (snapshots, cutoff, by_producer))]
fn select_snapshots_asof(
    snapshots: Vec<PySnapshot>,
    cutoff: Option<i64>,
    by_producer: bool,
) -> Vec<usize> {
    rfa_core::select_snapshots_asof(&snapshot_refs(&snapshots), cutoff, by_producer)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn simulate<'py>(
    py: Python<'py>,
    rv: PyReadonlyArray2<f64>,
    pv: PyReadonlyArray2<f64>,
    flags: PyReadonlyArray1<bool>,
    traded: PyReadonlyArray1<bool>,
    cost_bps: f64,
    borrow_bps: f64,
    risk_free: f64,
    interval_end: bool,
) -> PyResult<PySimulateOutput<'py>> {
    let (n, m) = rv.as_array().dim();
    if pv.as_array().dim() != (n, m) {
        return Err(PyValueError::new_err("rv and pv must have the same shape"));
    }
    if flags.len()? != n {
        return Err(PyValueError::new_err("flags must have n elements"));
    }
    if traded.len()? != m {
        return Err(PyValueError::new_err("traded must have m elements"));
    }

    let mut rv_vec = Vec::with_capacity(n * m);
    for row in rv.as_array().rows() {
        rv_vec.extend(row.iter().copied());
    }
    let mut pv_vec = Vec::with_capacity(n * m);
    for row in pv.as_array().rows() {
        pv_vec.extend(row.iter().copied());
    }
    let flags_vec: Vec<bool> = flags.as_array().iter().copied().collect();
    let traded_vec: Vec<bool> = traded.as_array().iter().copied().collect();

    let output = rfa_core::simulate(
        &rv_vec,
        &pv_vec,
        n,
        m,
        &flags_vec,
        &traded_vec,
        cost_bps,
        borrow_bps,
        risk_free,
        interval_end,
    )
    .map_err(err)?;

    let weights = numpy::ndarray::Array2::from_shape_vec((n, m), output.weights)
        .expect("core returns exactly n * m weights")
        .into_pyarray(py);
    Ok((
        weights,
        output.returns.into_pyarray(py),
        output.turnover.into_pyarray(py),
        output.fees.into_pyarray(py),
        output.equity.into_pyarray(py),
    ))
}

#[pyfunction]
fn block_bootstrap_means<'py>(
    py: Python<'py>,
    centred: PyReadonlyArray1<f64>,
    starts: PyReadonlyArray2<i64>,
    block: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (n_boot, nb) = starts.as_array().dim();
    let starts_vec: Vec<usize> = starts
        .as_array()
        .iter()
        .map(|&start| {
            usize::try_from(start)
                .map_err(|_| PyValueError::new_err("bootstrap starts must be non-negative"))
        })
        .collect::<PyResult<_>>()?;
    let centred_vec = to_vec_1d(&centred);
    Ok(
        rfa_core::block_bootstrap_means(&centred_vec, &starts_vec, n_boot, nb, block)
            .map_err(err)?
            .into_pyarray(py),
    )
}

/// Scale that gives `c` the volatility of `x`; NaN when there is none.
#[pyfunction]
fn vol_match(x: PyReadonlyArray1<f64>, c: PyReadonlyArray1<f64>) -> f64 {
    rfa_core::vol_match(&to_vec_1d(&x), &to_vec_1d(&c))
}

/// `c` at the volatility of `x`, or None when a path is wiped out.
#[pyfunction]
fn matched<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<f64>,
    c: PyReadonlyArray1<f64>,
) -> Option<Bound<'py, PyArray1<f64>>> {
    rfa_core::matched(&to_vec_1d(&x), &to_vec_1d(&c)).map(|kc| kc.into_pyarray(py))
}

#[pyfunction]
fn overlay_downside_gain(x: PyReadonlyArray1<f64>, c: PyReadonlyArray1<f64>) -> f64 {
    rfa_core::overlay_downside_gain(&to_vec_1d(&x), &to_vec_1d(&c))
}

#[pyfunction]
fn paired_bootstrap_exceed(
    a: PyReadonlyArray1<f64>,
    b: PyReadonlyArray1<f64>,
    starts: PyReadonlyArray2<i64>,
    block: usize,
    stat: &str,
    margin_daily: f64,
    tol: f64,
) -> PyResult<usize> {
    let stat = match stat {
        "downside_gain" => rfa_core::PairedStat::DownsideGain,
        "growth_gap" => rfa_core::PairedStat::GrowthGap(margin_daily),
        _ => {
            return Err(PyValueError::new_err(
                "stat must be 'downside_gain' or 'growth_gap'",
            ));
        }
    };
    let (n_boot, nb) = starts.as_array().dim();
    let starts_vec: Vec<usize> = starts
        .as_array()
        .iter()
        .map(|&start| {
            usize::try_from(start)
                .map_err(|_| PyValueError::new_err("bootstrap starts must be non-negative"))
        })
        .collect::<PyResult<_>>()?;
    let a_vec = to_vec_1d(&a);
    let b_vec = to_vec_1d(&b);
    rfa_core::paired_bootstrap_exceed(&a_vec, &b_vec, &starts_vec, n_boot, nb, block, stat, tol)
        .map_err(err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (hard_fail, *, dsr, net_sharpe, p_standalone, p_incremental, drawdown_worsening,
    correlation, synthetic_book, absent_book, overlay, dsr_min, alpha, max_drawdown_worsening,
    max_correlation))]
fn fate(
    hard_fail: Vec<String>,
    dsr: f64,
    net_sharpe: Option<f64>,
    p_standalone: f64,
    p_incremental: f64,
    drawdown_worsening: Option<f64>,
    correlation: Option<f64>,
    synthetic_book: bool,
    absent_book: bool,
    overlay: Option<(f64, f64, f64, Option<f64>)>,
    dsr_min: f64,
    alpha: f64,
    max_drawdown_worsening: f64,
    max_correlation: f64,
) -> (&'static str, Vec<String>) {
    let judged = rfa_core::Judged {
        dsr,
        net_sharpe,
        p_standalone,
        p_incremental,
        drawdown_worsening,
        correlation,
        synthetic_book,
        absent_book,
        overlay: overlay.map(
            |(p, p_downside, p_growth, drawdown_gain)| rfa_core::JudgedOverlay {
                p,
                p_downside,
                p_growth,
                drawdown_gain,
            },
        ),
    };
    let bars = rfa_core::FateBars {
        dsr_min,
        alpha,
        max_drawdown_worsening,
        max_correlation,
    };
    rfa_core::fate(&hard_fail, &judged, &bars)
}

#[pyfunction]
#[pyo3(signature = (reasons, *, unclean, grade, kept, some_condition_supports, some_production_gains))]
fn explore_decision(
    reasons: Vec<String>,
    unclean: Option<&str>,
    grade: &str,
    kept: bool,
    some_condition_supports: bool,
    some_production_gains: bool,
) -> (&'static str, Vec<String>) {
    rfa_core::explore_decision(
        &reasons,
        unclean,
        grade,
        kept,
        some_condition_supports,
        some_production_gains,
    )
}

/// Id rank, family, ratio, reliability, copied, [(hypothesis, supports)].
type PyObservation = (usize, usize, f64, f64, bool, Vec<(usize, bool)>);
/// Posterior; (hypothesis, observation, supports, ratio, log ratio) of each observation
/// used; (hypothesis, family, observations) of each contested family.
type PyBelief = (
    Vec<f64>,
    Vec<(usize, usize, bool, f64, f64)>,
    Vec<(usize, usize, Vec<usize>)>,
);

#[pyfunction]
fn bayes_update(priors: Vec<f64>, observations: Vec<PyObservation>) -> PyResult<PyBelief> {
    let observations: Vec<rfa_core::Observation> = observations
        .into_iter()
        .map(
            |(id_rank, family, ratio, reliability, copied, says)| rfa_core::Observation {
                id_rank,
                family,
                ratio,
                reliability,
                copied,
                says,
            },
        )
        .collect();
    let belief = rfa_core::bayes_update(&priors, &observations).map_err(err)?;
    Ok((
        belief.posterior,
        belief
            .used
            .iter()
            .map(|x| {
                (
                    x.hypothesis,
                    x.observation,
                    x.supports,
                    x.ratio,
                    x.log_ratio,
                )
            })
            .collect(),
        belief
            .contested
            .into_iter()
            .map(|x| (x.hypothesis, x.family, x.observations))
            .collect(),
    ))
}

#[pyfunction]
#[pyo3(signature = (acquired, sold))]
fn is_long_term(acquired: Option<rfa_core::Day>, sold: rfa_core::Day) -> bool {
    rfa_core::is_long_term(acquired, sold)
}

#[pyfunction]
fn is_wash_sale(loss: f64, days_apart: Vec<i64>) -> bool {
    rfa_core::is_wash_sale(loss, &days_apart)
}

/// Lots are (value, basis, acquired); the answer is (lot, amount, gain, long-term) rows and
/// what is still missing.
#[pyfunction]
#[pyo3(signature = (lots, dollars, sold_on, method, short_rate, long_rate))]
#[allow(clippy::type_complexity)]
fn plan_sale(
    lots: Vec<(f64, Option<f64>, Option<rfa_core::Day>)>,
    dollars: f64,
    sold_on: rfa_core::Day,
    method: &str,
    short_rate: f64,
    long_rate: f64,
) -> PyResult<(Vec<(usize, f64, f64, bool)>, f64)> {
    let method = match method {
        "min_tax" => rfa_core::LotMethod::MinTax {
            short: short_rate,
            long: long_rate,
        },
        "fifo" => rfa_core::LotMethod::Fifo,
        "hifo" => rfa_core::LotMethod::Hifo,
        _ => return Err(PyValueError::new_err("unknown lot method")),
    };
    let lots: Vec<rfa_core::Lot> = lots
        .into_iter()
        .map(|(value, basis, acquired)| rfa_core::Lot {
            value,
            basis,
            acquired,
        })
        .collect();
    let (sold, missing) = rfa_core::plan_sale(&lots, dollars, sold_on, method).map_err(err)?;
    Ok((
        sold.iter()
            .map(|x| (x.lot, x.amount, x.gain, x.long_term))
            .collect(),
        missing,
    ))
}

#[pyfunction]
fn holm_adjust(p: Vec<f64>) -> PyResult<Vec<f64>> {
    rfa_core::holm_adjust(&p).map_err(err)
}

#[pyfunction]
fn cost_stress(
    gross: PyReadonlyArray1<f64>,
    turnover: PyReadonlyArray1<f64>,
    cost_bps: f64,
    multipliers: Vec<f64>,
    periods: f64,
) -> PyResult<(Vec<(f64, f64)>, f64)> {
    let (gross, turnover) = (to_vec_1d(&gross), to_vec_1d(&turnover));
    rfa_core::cost_stress(&gross, &turnover, cost_bps, &multipliers, periods).map_err(err)
}

#[pyfunction]
fn least_trading<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray2<f64>,
    returns: PyReadonlyArray2<f64>,
    instrument: Vec<usize>,
    follows: Vec<bool>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (weights, returns) = (to_vec_2d(&weights), to_vec_2d(&returns));
    rfa_core::least_trading(&weights, &returns, &instrument, &follows)
        .map(|out| out.into_pyarray(py))
        .map_err(err)
}

#[pyfunction]
fn slides(
    weights: PyReadonlyArray2<f64>,
    returns: PyReadonlyArray2<f64>,
    offsets: Vec<usize>,
) -> PyResult<(f64, usize)> {
    let m = weights.as_array().ncols();
    rfa_core::slides(&to_vec_2d(&weights), &to_vec_2d(&returns), m, &offsets).map_err(err)
}

#[pyfunction]
fn overlay_growth_gap(
    x: PyReadonlyArray1<f64>,
    c: PyReadonlyArray1<f64>,
    margin_daily: f64,
) -> f64 {
    rfa_core::overlay_growth_gap(&to_vec_1d(&x), &to_vec_1d(&c), margin_daily)
}

/// Sharpe ratio per period, skew, kurtosis.
#[pyfunction]
fn sharpe_moments(returns: PyReadonlyArray1<f64>) -> (f64, f64, f64) {
    let m = rfa_core::sharpe_moments(&to_vec_1d(&returns));
    (m.sharpe, m.skew, m.kurtosis)
}

#[pyfunction]
fn probabilistic_sharpe_ratio(
    sharpe: f64,
    benchmark: f64,
    n: usize,
    skew: f64,
    kurtosis: f64,
) -> f64 {
    let moments = rfa_core::Moments {
        sharpe,
        skew,
        kurtosis,
    };
    rfa_core::probabilistic_sharpe_ratio(&moments, benchmark, n)
}

#[pyfunction]
fn expected_max_sharpe(n_trials: usize, sharpe_variance: f64) -> PyResult<f64> {
    rfa_core::expected_max_sharpe(n_trials, sharpe_variance).map_err(err)
}

#[pyfunction]
fn trial_sharpe_variance(sharpes: Vec<f64>, n_obs: usize) -> PyResult<f64> {
    rfa_core::trial_sharpe_variance(&sharpes, n_obs).map_err(err)
}

#[pyfunction]
fn correlation(a: PyReadonlyArray1<f64>, b: PyReadonlyArray1<f64>) -> PyResult<Option<f64>> {
    rfa_core::correlation(&to_vec_1d(&a), &to_vec_1d(&b)).map_err(err)
}

/// Daily gain in log growth, and the final values: main, blended, their ratio.
type PyBookGrowth<'py> = (Bound<'py, PyArray1<f64>>, f64, f64, f64);

#[pyfunction]
fn book_growth<'py>(
    py: Python<'py>,
    blended: PyReadonlyArray1<f64>,
    main: PyReadonlyArray1<f64>,
) -> PyResult<Option<PyBookGrowth<'py>>> {
    let growth = rfa_core::book_growth(&to_vec_1d(&blended), &to_vec_1d(&main)).map_err(err)?;
    Ok(growth.map(|g| (g.daily_gain.into_pyarray(py), g.main, g.blended, g.ratio)))
}

#[pyfunction]
fn annual_log_growth(returns: PyReadonlyArray1<f64>) -> Option<f64> {
    rfa_core::annual_log_growth(&to_vec_1d(&returns))
}

#[pyfunction]
fn downside_semivariance(returns: PyReadonlyArray1<f64>) -> f64 {
    rfa_core::downside_semivariance(&to_vec_1d(&returns))
}

#[pyfunction]
fn expected_shortfall(returns: PyReadonlyArray1<f64>, level: f64) -> f64 {
    rfa_core::expected_shortfall(&to_vec_1d(&returns), level)
}

#[pyfunction]
fn scenario_cvar_loss(
    scenarios: PyReadonlyArray2<f64>,
    weights: PyReadonlyArray1<f64>,
    alpha: f64,
) -> PyResult<f64> {
    rfa_core::scenario_cvar_loss(&to_vec_2d(&scenarios), &to_vec_1d(&weights), alpha).map_err(err)
}

#[pyfunction]
fn scenario_losses(weights: Vec<f64>, cash: usize, scenarios: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
    rfa_core::scenario_losses(&weights, cash, &scenarios).map_err(err)
}

#[pyfunction]
fn tail_loss(losses: Vec<f64>, confidence: f64) -> PyResult<f64> {
    rfa_core::tail_loss(&losses, confidence).map_err(err)
}

/// Gross leverage, cash, largest position, tail loss, broken limits.
type PyTargetRisk = (f64, f64, f64, Option<f64>, Vec<&'static str>);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (weights, cash, losses, reported, *, min_cash, max_single, max_gross,
                    max_tail_loss, tail_confidence, min_scenarios))]
fn target_risk(
    weights: Vec<f64>,
    cash: usize,
    losses: Vec<f64>,
    reported: Option<f64>,
    min_cash: f64,
    max_single: f64,
    max_gross: f64,
    max_tail_loss: f64,
    tail_confidence: f64,
    min_scenarios: usize,
) -> PyResult<PyTargetRisk> {
    let limits = rfa_core::RiskLimits {
        min_cash,
        max_single,
        max_gross,
        max_tail_loss,
        tail_confidence,
        min_scenarios,
    };
    let risk = rfa_core::target_risk(&weights, cash, &losses, reported, &limits).map_err(err)?;
    Ok((
        risk.gross,
        risk.cash,
        risk.largest,
        risk.tail_loss,
        risk.breaches,
    ))
}

/// Session, log return, size against the normal daily move, and whether it starts a move.
type PyBigMove = (usize, f64, f64, bool);

#[pyfunction]
#[pyo3(signature = (closes, *, size, window, min_history, gap))]
fn big_moves(
    closes: PyReadonlyArray1<f64>,
    size: f64,
    window: usize,
    min_history: usize,
    gap: usize,
) -> PyResult<Vec<PyBigMove>> {
    let rule = causes::MoveRule {
        size,
        window,
        min_history,
        gap,
    };
    let moves = causes::big_moves(&to_vec_1d(&closes), &rule).map_err(err)?;
    Ok(moves
        .iter()
        .map(|m| (m.session, m.change, m.multiple, m.starts))
        .collect())
}

/// One session's move in normal daily moves, with its sign.
#[pyfunction]
#[pyo3(signature = (closes, session, *, size, window, min_history, gap))]
fn day_multiple(
    closes: PyReadonlyArray1<f64>,
    session: usize,
    size: f64,
    window: usize,
    min_history: usize,
    gap: usize,
) -> PyResult<Option<f64>> {
    let rule = causes::MoveRule {
        size,
        window,
        min_history,
        gap,
    };
    causes::day_multiple(&to_vec_1d(&closes), session, &rule).map_err(err)
}

/// How much of a move a second price of nearly the same thing went along with.
#[pyfunction]
fn carried_share(
    closes: PyReadonlyArray1<f64>,
    second: PyReadonlyArray1<f64>,
    session: usize,
    window: usize,
    min_history: usize,
    least_match: f64,
) -> PyResult<Option<f64>> {
    causes::carried_share(
        &to_vec_1d(&closes),
        &to_vec_1d(&second),
        session,
        window,
        min_history,
        least_match,
    )
    .map_err(err)
}

/// What each market says about a reason given for a move, and where that leaves the reason.
type PyWeighed = (Vec<&'static str>, &'static str);

#[pyfunction]
#[pyo3(signature = (order, possible, markets, quiet_days, *, big, push, quiet, standing_share))]
#[allow(clippy::too_many_arguments)]
fn weigh_reason(
    order: &str,
    possible: Option<bool>,
    markets: Vec<(String, f64)>,
    quiet_days: Option<(u64, u64)>,
    big: f64,
    push: f64,
    quiet: f64,
    standing_share: f64,
) -> PyResult<PyWeighed> {
    let order = match order {
        "order_known" => causes::Order::Before,
        "order_unknown" => causes::Order::Unknown,
        "too_late" => causes::Order::After,
        _ => return Err(PyValueError::new_err("unknown order")),
    };
    let markets = markets
        .iter()
        .map(|(expected, multiple)| match expected.as_str() {
            "up" => Ok((causes::Expected::Up, *multiple)),
            "down" => Ok((causes::Expected::Down, *multiple)),
            "quiet" => Ok((causes::Expected::Quiet, *multiple)),
            _ => Err(PyValueError::new_err(
                "a market is expected up, down or quiet",
            )),
        })
        .collect::<PyResult<Vec<_>>>()?;
    let rule = causes::ReasonRule {
        big,
        push,
        quiet,
        standing_share,
    };
    let (seen, standing) =
        causes::weigh_reason(order, possible, &markets, quiet_days, &rule).map_err(err)?;
    let seen = seen
        .iter()
        .map(|s| match s {
            causes::Seen::MadeTheMove => "made_the_move",
            causes::Seen::Agrees => "agrees",
            causes::Seen::Against => "against",
            causes::Seen::Flat => "flat",
        })
        .collect();
    let standing = match standing {
        causes::Standing::RuledOut => "ruled_out",
        causes::Standing::Strained => "strained",
        causes::Standing::Open => "open",
        causes::Standing::HoldsSoFar => "holds_so_far",
    };
    Ok((seen, standing))
}

fn copied<T: numpy::Element + Copy>(a: &PyReadonlyArray1<T>) -> Vec<T> {
    a.as_array().iter().copied().collect()
}

/// Days of the cause, big moves on them, the usual number, those beyond an even spread, and
/// how often chance alone gives as many. A day in neither `cause` nor `plain` is left out.
type PyCauseTest = (u64, u64, f64, f64, f64);

#[pyfunction]
fn cause_test(
    labels: PyReadonlyArray1<i64>,
    cause: PyReadonlyArray1<bool>,
    plain: PyReadonlyArray1<bool>,
    big: PyReadonlyArray1<bool>,
) -> PyResult<PyCauseTest> {
    if cause.len()? != plain.len()? {
        return Err(PyValueError::new_err(
            "cause and plain must have equal lengths",
        ));
    }
    let roles = copied(&cause)
        .into_iter()
        .zip(copied(&plain))
        .map(|pair| match pair {
            (true, false) => Ok(causes::Role::Cause),
            (false, true) => Ok(causes::Role::Plain),
            (false, false) => Ok(causes::Role::Out),
            (true, true) => Err(PyValueError::new_err("a day of the cause can't be plain")),
        })
        .collect::<PyResult<Vec<_>>>()?;
    let cells = causes::strata(&copied(&labels), &roles, &copied(&big)).map_err(err)?;
    let seen = causes::look(&cells);
    Ok((
        seen.cause_days,
        seen.big_moves,
        seen.usual,
        seen.extra,
        causes::chance(&cells),
    ))
}

#[pyfunction]
fn slide_scores<'py>(
    py: Python<'py>,
    labels: PyReadonlyArray1<i64>,
    known: PyReadonlyArray1<bool>,
    usable: PyReadonlyArray1<bool>,
    cause: PyReadonlyArray1<bool>,
    big: PyReadonlyArray1<bool>,
    shifts: Vec<usize>,
) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
    let (observed, slid) = causes::slide_scores(
        &copied(&labels),
        &copied(&known),
        &copied(&usable),
        &copied(&cause),
        &copied(&big),
        &shifts,
    )
    .map_err(err)?;
    Ok((observed, slid.into_pyarray(py)))
}

#[pyfunction]
fn loud_days(
    counts: PyReadonlyArray1<f64>,
    weeks: usize,
    allow: usize,
) -> PyResult<Vec<Option<bool>>> {
    causes::loud_days(&to_vec_1d(&counts), weeks, allow).map_err(err)
}

#[pyfunction]
fn unusual_count(days: u32, rate: f64, alpha: f64) -> PyResult<Option<u32>> {
    causes::unusual_count(days, rate, alpha).map_err(err)
}

/// How strongly each market follows, the change on each day, then the part in step, the day
/// of fastest change, the day of the peak, the levels at the peak and the end, and the day
/// with half gone.
type PyCurve = (
    Vec<f64>,
    Vec<f64>,
    (f64, usize, usize, f64, f64, Option<usize>),
);
/// First day, last day, strength and way.
type PyStretch = (usize, usize, f64, f64);
/// Session of the event, its stretch, expected gain, cost, net gain, whether it was entered,
/// and the net gain of the fixed hold.
type PyTaken = (usize, PyStretch, f64, f64, f64, bool, f64);
/// Peak, end, stretch, in step and edge, as chances.
type PyChances = (f64, f64, f64, f64, f64);
type PyMeasured = (PyCurve, PyStretch, Vec<PyTaken>, PyChances, usize);

fn py_stretch(s: &impact::Stretch) -> PyStretch {
    (s.from, s.to, s.strength, s.way)
}

/// The first of `kinds`, separated from the others and compared with its calendar slid by
/// `shifts`. The last number is how many slides could be measured.
#[pyfunction]
#[pyo3(signature = (closes, broad, kinds, shifts, *, window, last_day, shortest, least_past,
                    shrink, cost, fixed_hold))]
#[allow(clippy::too_many_arguments)]
fn measure_impact(
    py: Python<'_>,
    closes: PyReadonlyArray2<f64>,
    broad: PyReadonlyArray1<f64>,
    kinds: Vec<Vec<usize>>,
    shifts: Vec<usize>,
    window: usize,
    last_day: usize,
    shortest: usize,
    least_past: usize,
    shrink: f64,
    cost: f64,
    fixed_hold: usize,
) -> PyResult<Option<PyMeasured>> {
    let markets = closes.as_array().dim().1;
    let (closes, broad) = (to_vec_2d(&closes), to_vec_1d(&broad));
    let rule = impact::ImpactRule {
        last_day,
        shortest,
        least_past,
        shrink,
        cost,
        fixed_hold,
    };
    let measured = py
        .detach(|| {
            let excess = impact::excess_moves(&closes, &broad, markets, window)?;
            impact::measure(&excess, &kinds, &rule, &shifts)
        })
        .map_err(err)?;
    Ok(measured.map(|m| {
        let chances = m.chances();
        let c = &m.curve;
        (
            (
                c.sizes.clone(),
                c.daily.clone(),
                (
                    c.in_step,
                    c.fastest,
                    c.peak,
                    c.peak_level,
                    c.end_level,
                    c.half_gone,
                ),
            ),
            py_stretch(&c.stretch),
            m.taken
                .iter()
                .map(|t| {
                    let s = py_stretch(&t.stretch);
                    (
                        t.event,
                        s,
                        t.expected,
                        t.cost,
                        t.net,
                        t.entered,
                        t.fixed_net,
                    )
                })
                .collect(),
            (
                chances.peak,
                chances.end,
                chances.strength,
                chances.in_step,
                chances.edge,
            ),
            m.slid.len(),
        )
    }))
}

#[pyfunction]
fn impact_course(
    peak_chance: f64,
    end_chance: f64,
    left: f64,
    alpha: f64,
) -> PyResult<&'static str> {
    Ok(
        match impact::course(peak_chance, end_chance, left, alpha).map_err(err)? {
            impact::Course::NoClearEffect => "no_clear_effect",
            impact::Course::Lasts => "lasts",
            impact::Course::Fades => "fades",
            impact::Course::Undecided => "undecided",
        },
    )
}

/// How much of a shock was still in the price later: 1 all of it, 0 none.
#[pyfunction]
fn shock_kept(before: f64, after: f64, later: f64) -> PyResult<f64> {
    impact::shock_kept(before, after, later).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (kept_5, kept_20))]
fn after_shock(kept_5: f64, kept_20: Option<f64>) -> PyResult<&'static str> {
    Ok(match impact::after_shock(kept_5, kept_20).map_err(err)? {
        impact::After::Absorbed => "absorb",
        impact::After::Persisted => "persist",
        impact::After::Amplified => "amplify",
    })
}

/// What the lots add up to, and the value and total cost of each, or None when that isn't
/// the shares held.
type PyHeldLots = (f64, Option<Vec<(f64, f64)>>);

/// `lots` are quantity, cost per unit, and whether a sale is free of tax.
#[pyfunction]
fn held_lots(market_value: f64, quantity: f64, lots: Vec<(f64, f64, bool)>) -> PyHeldLots {
    let lots: Vec<allocation::HeldLot> = lots
        .into_iter()
        .map(|(quantity, cost_per_unit, sheltered)| allocation::HeldLot {
            quantity,
            cost_per_unit,
            sheltered,
        })
        .collect();
    match allocation::held_lots(market_value, quantity, &lots) {
        Ok(valued) => (quantity, Some(valued)),
        Err(total) => (total, None),
    }
}

/// Tax, taxable gain, and the loss that isn't counted. `lots` are value, cost and date.
#[pyfunction]
fn sale_tax(
    lots: Vec<(f64, Option<f64>, Option<rfa_core::Day>)>,
    dollars: f64,
    sold_on: rfa_core::Day,
    short_rate: f64,
    long_rate: f64,
) -> PyResult<(f64, f64, f64)> {
    let lots: Vec<rfa_core::Lot> = lots
        .into_iter()
        .map(|(value, basis, acquired)| rfa_core::Lot {
            value,
            basis,
            acquired,
        })
        .collect();
    let sale = allocation::sale_tax(&lots, dollars, sold_on, short_rate, long_rate).map_err(err)?;
    Ok((sale.tax, sale.gain, sale.loss_not_counted))
}

#[pyfunction]
fn target_bounds(mix: Vec<f64>, band: f64) -> PyResult<(Vec<f64>, Vec<f64>)> {
    allocation::target_bounds(&mix, band).map_err(err)
}

#[pyfunction]
fn outside_band(weights: Vec<f64>, low: Vec<f64>, high: Vec<f64>) -> PyResult<bool> {
    allocation::outside_band(&weights, &low, &high).map_err(err)
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn narrow_bounds(
    floor: Vec<f64>,
    cap: Vec<f64>,
    low: Vec<f64>,
    high: Vec<f64>,
) -> PyResult<Option<(Vec<f64>, Vec<f64>)>> {
    allocation::narrow_bounds(&floor, &cap, &low, &high).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (now, low, high, can_sell, turnover_cap))]
fn target_obstacle(
    now: Vec<f64>,
    low: Vec<f64>,
    high: Vec<f64>,
    can_sell: Vec<bool>,
    turnover_cap: Option<f64>,
) -> PyResult<Option<&'static str>> {
    allocation::target_obstacle(&now, &low, &high, &can_sell, turnover_cap).map_err(err)
}

#[pyfunction]
fn trade_improvement(expected: Vec<f64>, now: Vec<f64>, new: Vec<f64>) -> PyResult<f64> {
    allocation::trade_improvement(&expected, &now, &new).map_err(err)
}

#[pyfunction]
fn restores_loss_budget(before: f64, after: f64, budget: f64) -> bool {
    allocation::restores_loss_budget(before, after, budget)
}

#[pyfunction]
fn exact_weights(solved: Vec<f64>, low: Vec<f64>, high: Vec<f64>) -> PyResult<Vec<f64>> {
    allocation::exact_weights(&solved, &low, &high).map_err(err)
}

/// Dollars sold in each account, the tax there, the tax with every account, whether a loss
/// lot is sold within 30 days of a purchase, and why the sale can't be placed.
type PySplitSale = (Vec<f64>, f64, f64, bool, Option<&'static str>);

/// `lots` are value, cost, date, account number and whether the account is sheltered.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn split_sale(
    lots: Vec<(f64, Option<f64>, Option<rfa_core::Day>, usize, bool)>,
    dollars: f64,
    sold_on: rfa_core::Day,
    short_rate: f64,
    long_rate: f64,
    can_sell: Vec<bool>,
    days_since_purchases: Vec<i64>,
) -> PyResult<PySplitSale> {
    let lots: Vec<accounts::AccountLot> = lots
        .into_iter()
        .map(
            |(value, basis, acquired, account, sheltered)| accounts::AccountLot {
                lot: rfa_core::Lot {
                    value,
                    basis,
                    acquired,
                },
                account,
                sheltered,
            },
        )
        .collect();
    let sale = accounts::split_sale(
        &lots,
        dollars,
        sold_on,
        short_rate,
        long_rate,
        &can_sell,
        &days_since_purchases,
    )
    .map_err(err)?;
    Ok((
        sale.by_account,
        sale.tax,
        sale.tax_without_limits,
        sale.wash_sale,
        sale.unplaced,
    ))
}

/// Purchases placed as (asset, account, dollars), and what is left unplaced per asset.
type PyPlacedBuys = (Vec<(usize, usize, f64)>, Vec<f64>);

#[pyfunction]
fn place_buys(
    wanted: Vec<f64>,
    cash: Vec<f64>,
    can_buy: Vec<Vec<bool>>,
    budget: f64,
    open_buys: f64,
    min_trade: f64,
) -> PyResult<PyPlacedBuys> {
    let (placed, unplaced) =
        accounts::place_buys(&wanted, &cash, &can_buy, budget, open_buys, min_trade)
            .map_err(err)?;
    Ok((
        placed
            .into_iter()
            .map(|item| (item.asset, item.account, item.dollars))
            .collect(),
        unplaced,
    ))
}

#[pymodule]
#[pyo3(name = "_native")]
fn rfa_core_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // rfa_core/__init__.py refuses a build of another version.
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(portfolio_series, m)?)?;
    m.add_function(wrap_pyfunction!(signal_weights, m)?)?;
    m.add_function(wrap_pyfunction!(net_returns, m)?)?;
    m.add_function(wrap_pyfunction!(value_path, m)?)?;
    m.add_function(wrap_pyfunction!(reallocation_log, m)?)?;
    m.add_function(wrap_pyfunction!(max_drawdown, m)?)?;
    m.add_function(wrap_pyfunction!(simulate, m)?)?;
    m.add_function(wrap_pyfunction!(block_bootstrap_means, m)?)?;
    m.add_function(wrap_pyfunction!(paired_bootstrap_exceed, m)?)?;
    m.add_function(wrap_pyfunction!(vol_match, m)?)?;
    m.add_function(wrap_pyfunction!(matched, m)?)?;
    m.add_function(wrap_pyfunction!(overlay_downside_gain, m)?)?;
    m.add_function(wrap_pyfunction!(overlay_growth_gap, m)?)?;
    m.add_function(wrap_pyfunction!(sharpe_moments, m)?)?;
    m.add_function(wrap_pyfunction!(probabilistic_sharpe_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(expected_max_sharpe, m)?)?;
    m.add_function(wrap_pyfunction!(trial_sharpe_variance, m)?)?;
    m.add_function(wrap_pyfunction!(correlation, m)?)?;
    m.add_function(wrap_pyfunction!(book_growth, m)?)?;
    m.add_function(wrap_pyfunction!(annual_log_growth, m)?)?;
    m.add_function(wrap_pyfunction!(downside_semivariance, m)?)?;
    m.add_function(wrap_pyfunction!(expected_shortfall, m)?)?;
    m.add_function(wrap_pyfunction!(scenario_cvar_loss, m)?)?;
    m.add_function(wrap_pyfunction!(scenario_losses, m)?)?;
    m.add_function(wrap_pyfunction!(tail_loss, m)?)?;
    m.add_function(wrap_pyfunction!(target_risk, m)?)?;
    m.add_function(wrap_pyfunction!(fate, m)?)?;
    m.add_function(wrap_pyfunction!(explore_decision, m)?)?;
    m.add_function(wrap_pyfunction!(bayes_update, m)?)?;
    m.add_function(wrap_pyfunction!(is_long_term, m)?)?;
    m.add_function(wrap_pyfunction!(is_wash_sale, m)?)?;
    m.add_function(wrap_pyfunction!(plan_sale, m)?)?;
    m.add_function(wrap_pyfunction!(holm_adjust, m)?)?;
    m.add_function(wrap_pyfunction!(cost_stress, m)?)?;
    m.add_function(wrap_pyfunction!(least_trading, m)?)?;
    m.add_function(wrap_pyfunction!(slides, m)?)?;
    m.add_function(wrap_pyfunction!(next_status, m)?)?;
    m.add_function(wrap_pyfunction!(axiom_transition_allowed, m)?)?;
    m.add_function(wrap_pyfunction!(axiom_is_promotion, m)?)?;
    m.add_function(wrap_pyfunction!(replaced_snapshots, m)?)?;
    m.add_function(wrap_pyfunction!(select_snapshots_asof, m)?)?;
    m.add_function(wrap_pyfunction!(bracket_tax, m)?)?;
    m.add_function(wrap_pyfunction!(marginal_bracket_rate, m)?)?;
    m.add_function(wrap_pyfunction!(net_capital, m)?)?;
    m.add_function(wrap_pyfunction!(held_lots, m)?)?;
    m.add_function(wrap_pyfunction!(sale_tax, m)?)?;
    m.add_function(wrap_pyfunction!(target_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(outside_band, m)?)?;
    m.add_function(wrap_pyfunction!(narrow_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(target_obstacle, m)?)?;
    m.add_function(wrap_pyfunction!(trade_improvement, m)?)?;
    m.add_function(wrap_pyfunction!(restores_loss_budget, m)?)?;
    m.add_function(wrap_pyfunction!(exact_weights, m)?)?;
    m.add_function(wrap_pyfunction!(split_sale, m)?)?;
    m.add_function(wrap_pyfunction!(place_buys, m)?)?;
    m.add_function(wrap_pyfunction!(big_moves, m)?)?;
    m.add_function(wrap_pyfunction!(day_multiple, m)?)?;
    m.add_function(wrap_pyfunction!(carried_share, m)?)?;
    m.add_function(wrap_pyfunction!(weigh_reason, m)?)?;
    m.add_function(wrap_pyfunction!(cause_test, m)?)?;
    m.add_function(wrap_pyfunction!(slide_scores, m)?)?;
    m.add_function(wrap_pyfunction!(loud_days, m)?)?;
    m.add_function(wrap_pyfunction!(unusual_count, m)?)?;
    m.add_function(wrap_pyfunction!(measure_impact, m)?)?;
    m.add_function(wrap_pyfunction!(impact_course, m)?)?;
    m.add_function(wrap_pyfunction!(shock_kept, m)?)?;
    m.add_function(wrap_pyfunction!(after_shock, m)?)?;
    Ok(())
}
