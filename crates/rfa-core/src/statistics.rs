//! Return statistics behind the pass rules, and the tail loss of the final risk check.
//!
//! `exp`, `ln`, `ln_1p` and the error function come from the `libm` crate, not from the
//! system, and powers are written as products. So every computer gives the same digits.

use std::f64::consts::{E, EULER_GAMMA, SQRT_2};

use crate::{CoreError, exact_sum, np_mean, np_sum, sample_std};

const YEAR: f64 = 252.0;

/// The Sharpe ratio per period of a return series, and the shape of its returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moments {
    pub sharpe: f64,
    pub skew: f64,
    /// 3 for normal returns.
    pub kurtosis: f64,
}

pub fn sharpe_moments(returns: &[f64]) -> Moments {
    if returns.len() < 3 {
        return Moments {
            sharpe: f64::NAN,
            skew: f64::NAN,
            kurtosis: f64::NAN,
        };
    }
    let mean = np_mean(returns);
    let sd = sample_std(returns);
    if sd == 0.0 {
        return Moments {
            sharpe: f64::NAN,
            skew: 0.0,
            kurtosis: 3.0,
        };
    }
    let squares: Vec<f64> = returns.iter().map(|r| (r - mean) * (r - mean)).collect();
    let spread = np_mean(&squares).sqrt();
    let mean_power = |power: fn(f64) -> f64| {
        let powers: Vec<f64> = returns.iter().map(|r| power((r - mean) / spread)).collect();
        np_mean(&powers)
    };
    Moments {
        sharpe: mean / sd,
        skew: mean_power(|z| z * z * z),
        kurtosis: mean_power(|z| (z * z) * (z * z)),
    }
}

/// Share of a standard normal distribution below `x`.
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + libm::erf(x / SQRT_2))
}

/// The inverse of [`normal_cdf`], by Wichura's algorithm AS 241. NaN outside 0 to 1.
pub fn normal_quantile(p: f64) -> f64 {
    if !(p > 0.0 && p < 1.0) {
        return f64::NAN;
    }
    let ratio = |r: f64, above: &[f64; 8], below: &[f64; 8]| {
        let polynomial = |c: &[f64; 8]| c.iter().fold(0.0, |sum, c| sum * r + c);
        (polynomial(above), polynomial(below))
    };
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let (above, below) = ratio(0.180625 - q * q, &CENTRE.0, &CENTRE.1);
        return above * q / below;
    }
    let r = (-libm::log(if q <= 0.0 { p } else { 1.0 - p })).sqrt();
    let (above, below) = if r <= 5.0 {
        ratio(r - 1.6, &TAIL.0, &TAIL.1)
    } else {
        ratio(r - 5.0, &FAR_TAIL.0, &FAR_TAIL.1)
    };
    let x = above / below;
    if q < 0.0 { -x } else { x }
}

type Ratio = ([f64; 8], [f64; 8]);
const CENTRE: Ratio = (
    [
        2509.0809287301227,
        33430.57558358813,
        67265.7709270087,
        45921.95393154987,
        13731.69376550946,
        1971.5909503065513,
        133.14166789178438,
        3.3871328727963665,
    ],
    [
        5226.495278852854,
        28729.085735721943,
        39307.89580009271,
        21213.794301586597,
        5394.196021424751,
        687.1870074920579,
        42.31333070160091,
        1.0,
    ],
);
const TAIL: Ratio = (
    [
        0.0007745450142783414,
        0.022723844989269184,
        0.2417807251774506,
        1.2704582524523684,
        3.6478483247632045,
        5.769497221460691,
        4.630337846156546,
        1.4234371107496835,
    ],
    [
        1.0507500716444169e-9,
        0.0005475938084995345,
        0.015198666563616457,
        0.14810397642748008,
        0.6897673349851,
        1.6763848301838038,
        2.053191626637759,
        1.0,
    ],
);
const FAR_TAIL: Ratio = (
    [
        2.0103343992922881e-7,
        2.7115555687434876e-5,
        0.0012426609473880784,
        0.026532189526576124,
        0.29656057182850487,
        1.7848265399172913,
        5.463784911164114,
        6.657904643501103,
    ],
    [
        2.0442631033899397e-15,
        1.421511758316446e-7,
        1.8463183175100548e-5,
        0.0007868691311456133,
        0.014875361290850615,
        0.1369298809227358,
        0.599832206555888,
        1.0,
    ],
);

/// Probability that the true Sharpe ratio per period exceeds `benchmark`, given the length
/// and the shape of the sample (Bailey and Lopez de Prado, 2012). 0 when it can't be told.
pub fn probabilistic_sharpe_ratio(m: &Moments, benchmark: f64, n: usize) -> f64 {
    let known = [m.sharpe, benchmark, m.skew, m.kurtosis]
        .iter()
        .all(|v| v.is_finite());
    if n < 3 || !known {
        return 0.0;
    }
    let spread = 1.0 - m.skew * m.sharpe + (m.kurtosis - 1.0) / 4.0 * (m.sharpe * m.sharpe);
    if spread <= 0.0 {
        return 0.0;
    }
    normal_cdf((m.sharpe - benchmark) * ((n - 1) as f64).sqrt() / spread.sqrt())
}

/// The Sharpe ratio per period that the best of `n_trials` useless trials shows by luck.
pub fn expected_max_sharpe(n_trials: usize, sharpe_variance: f64) -> Result<f64, CoreError> {
    if n_trials < 1 {
        return Err(CoreError("n_trials must be a positive integer"));
    }
    if !sharpe_variance.is_finite() || sharpe_variance < 0.0 {
        return Err(CoreError("sharpe_variance must be finite and non-negative"));
    }
    if n_trials == 1 {
        return Ok(0.0);
    }
    let n = n_trials as f64;
    let a = normal_quantile(1.0 - 1.0 / n);
    let b = normal_quantile(1.0 - 1.0 / (n * E));
    Ok(sharpe_variance.sqrt() * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b))
}

/// Variance of the Sharpe ratio across trials, at least that of a useless trial, 1/`n_obs`.
///
/// With few trials on record the sample variance is unreliable and can be near zero, which
/// would let luck pass. Trials without a finite Sharpe ratio don't count.
pub fn trial_sharpe_variance(sharpes: &[f64], n_obs: usize) -> Result<f64, CoreError> {
    if n_obs < 2 {
        return Err(CoreError("n_obs must be at least 2"));
    }
    let floor = 1.0 / n_obs as f64;
    let known: Vec<f64> = sharpes.iter().copied().filter(|s| s.is_finite()).collect();
    if known.len() < 2 {
        return Ok(floor);
    }
    let mean = np_mean(&known);
    let squares: Vec<f64> = known.iter().map(|s| (s - mean) * (s - mean)).collect();
    Ok((np_sum(&squares) / (known.len() - 1) as f64).max(floor))
}

/// Pearson's correlation of two aligned series, or None when one of them never moves.
pub fn correlation(a: &[f64], b: &[f64]) -> Result<Option<f64>, CoreError> {
    if a.len() != b.len() {
        return Err(CoreError("correlated series must be aligned"));
    }
    let (mean_a, mean_b) = (np_mean(a), np_mean(b));
    let product = |x: &[f64], mean_x: f64, y: &[f64], mean_y: f64| {
        let terms: Vec<f64> = x
            .iter()
            .zip(y)
            .map(|(x, y)| (x - mean_x) * (y - mean_y))
            .collect();
        np_sum(&terms)
    };
    let (aa, bb) = (
        product(a, mean_a, a, mean_a).sqrt(),
        product(b, mean_b, b, mean_b).sqrt(),
    );
    if !(aa > 0.0 && bb > 0.0) {
        return Ok(None);
    }
    Ok(Some(
        (product(a, mean_a, b, mean_b) / aa / bb).clamp(-1.0, 1.0),
    ))
}

/// What a blended book gains in daily log growth over the main book, and the final values.
#[derive(Debug, Clone, PartialEq)]
pub struct BookGrowth {
    pub daily_gain: Vec<f64>,
    pub main: f64,
    pub blended: f64,
    /// Final value of the blended book per unit of the main one.
    pub ratio: f64,
}

/// None if a day wipes out one of the two books.
pub fn book_growth(blended: &[f64], main: &[f64]) -> Result<Option<BookGrowth>, CoreError> {
    if blended.len() != main.len() {
        return Err(CoreError("the two books must be aligned"));
    }
    let (Some(b), Some(m)) = (log_growth(blended), log_growth(main)) else {
        return Ok(None);
    };
    let (sum_b, sum_m) = (np_sum(&b), np_sum(&m));
    Ok(Some(BookGrowth {
        daily_gain: b.iter().zip(&m).map(|(b, m)| b - m).collect(),
        main: libm::exp(sum_m),
        blended: libm::exp(sum_b),
        ratio: libm::exp(sum_b - sum_m),
    }))
}

fn log_growth(returns: &[f64]) -> Option<Vec<f64>> {
    returns
        .iter()
        .map(|r| (*r > -1.0).then(|| libm::log1p(*r)))
        .collect()
}

/// Mean log growth in a year, or None if a day wipes the path out.
pub fn annual_log_growth(returns: &[f64]) -> Option<f64> {
    log_growth(returns).map(|growth| np_mean(&growth) * YEAR)
}

/// Mean of the squared losses, with gains as zero.
pub fn downside_semivariance(returns: &[f64]) -> f64 {
    let squares: Vec<f64> = returns.iter().map(|r| r.min(0.0).powi(2)).collect();
    np_mean(&squares)
}

/// Mean loss of the worst days: a share of 1 - `level` of them, and at least one.
pub fn expected_shortfall(returns: &[f64], level: f64) -> f64 {
    if returns.is_empty() {
        return f64::NAN;
    }
    let days = ((1.0 - level) * returns.len() as f64).round_ties_even() as usize;
    let mut sorted = returns.to_vec();
    sorted.sort_by(f64::total_cmp);
    -np_mean(&sorted[..days.clamp(1, sorted.len())])
}

/// Tail loss of a portfolio over a row-major scenario panel: the mean loss beyond the
/// `alpha` quantile, which is interpolated between scenarios.
pub fn scenario_cvar_loss(
    scenarios: &[f64],
    weights: &[f64],
    alpha: f64,
) -> Result<f64, CoreError> {
    let m = weights.len();
    if m == 0
        || scenarios.is_empty()
        || !scenarios.len().is_multiple_of(m)
        || !scenarios.iter().chain(weights).all(|v| v.is_finite())
        || !(alpha > 0.0 && alpha < 1.0)
    {
        return Err(CoreError("invalid CVaR scenario matrix, weights, or alpha"));
    }
    let mut losses: Vec<f64> = scenarios
        .chunks_exact(m)
        .map(|row| {
            let terms: Vec<f64> = row.iter().zip(weights).map(|(r, w)| r * w).collect();
            -np_sum(&terms)
        })
        .collect();
    if !losses.iter().all(|loss| loss.is_finite()) {
        return Err(CoreError("nonfinite scenario portfolio losses"));
    }
    losses.sort_by(f64::total_cmp);
    let at = (losses.len() - 1) as f64 * alpha;
    let below = losses[at.floor() as usize];
    let above = losses[at.ceil() as usize];
    let threshold = below + (above - below) * at.fract();
    let beyond: Vec<f64> = losses.iter().map(|l| (l - threshold).max(0.0)).collect();
    let result = threshold + np_mean(&beyond) / (1.0 - alpha);
    if !result.is_finite() {
        return Err(CoreError("scenario CVaR must remain finite"));
    }
    Ok(result)
}

/// The loss of a target portfolio in each scenario, summed exactly. Cash must earn nothing.
pub fn scenario_losses(
    weights: &[f64],
    cash: usize,
    scenarios: &[Vec<f64>],
) -> Result<Vec<f64>, CoreError> {
    if !exact_sum(weights.iter().map(|w| w.abs())).is_finite() {
        return Err(CoreError("unrepresentable gross leverage"));
    }
    scenarios
        .iter()
        .map(|returns| {
            if returns.len() != weights.len() {
                return Err(CoreError("scenario row shape mismatch"));
            }
            if !returns.iter().all(|r| *r >= -1.0) || returns.get(cash) != Some(&0.0) {
                return Err(CoreError("unbounded return or fabricated cash return"));
            }
            let loss = -exact_sum(weights.iter().zip(returns).map(|(w, r)| w * r));
            if loss.is_finite() {
                Ok(loss)
            } else {
                Err(CoreError("unrepresentable scenario loss"))
            }
        })
        .collect()
}

/// Mean loss of the worst `1 - confidence` of equally likely scenarios, never below zero.
/// The scenario on the edge of that share counts with the part that is inside.
pub fn tail_loss(losses: &[f64], confidence: f64) -> Result<f64, CoreError> {
    let unusable = CoreError("unrepresentable discrete CVaR");
    let mass = losses.len() as f64 * (1.0 - confidence);
    if !(mass > 0.0 && mass <= losses.len() as f64) || losses.iter().any(|l| l.is_nan()) {
        return Err(unusable);
    }
    let mut worst = losses.to_vec();
    worst.sort_by(|a, b| b.total_cmp(a));
    let whole = mass.floor() as usize;
    let part = mass - whole as f64;
    let tail = &worst[..if part > 0.0 { whole + 1 } else { whole }];
    // Divided by the largest one first: a sum of huge losses would overflow, and a tiny
    // loss divided by the share would vanish.
    let scale = tail.iter().fold(0.0, |max: f64, loss| max.max(loss.abs()));
    if scale == 0.0 {
        return Ok(0.0);
    }
    let result = scale
        * exact_sum(tail.iter().enumerate().map(|(i, loss)| {
            if i < whole {
                (loss / scale) / mass
            } else {
                (part / mass) * (loss / scale)
            }
        }));
    if !result.is_finite() {
        return Err(unusable);
    }
    Ok(if result > 0.0 { result } else { 0.0 })
}

/// The hard limits of the final risk check.
#[derive(Debug, Clone, Copy)]
pub struct RiskLimits {
    pub min_cash: f64,
    pub max_single: f64,
    pub max_gross: f64,
    pub max_tail_loss: f64,
    pub tail_confidence: f64,
    pub min_scenarios: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TargetRisk {
    pub gross: f64,
    pub cash: f64,
    pub largest: f64,
    /// None when it can't be worked out, which is a breach too.
    pub tail_loss: Option<f64>,
    /// The limits that the target breaks. Empty when it passes.
    pub breaches: Vec<&'static str>,
}

/// The final risk check of a long-only target. `losses` come from [`scenario_losses`].
///
/// No limit has a tolerance. `reported` is the tail loss that the maker of the target
/// claims, which must be the very number found here.
pub fn target_risk(
    weights: &[f64],
    cash: usize,
    losses: &[f64],
    reported: Option<f64>,
    limits: &RiskLimits,
) -> Result<TargetRisk, CoreError> {
    let Some(&in_cash) = weights.get(cash) else {
        return Err(CoreError("no such cash position"));
    };
    let gross = exact_sum(weights.iter().map(|w| w.abs()));
    let largest = weights
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != cash)
        .fold(0.0, |max: f64, (_, w)| max.max(w.abs()));
    let tail_loss = tail_loss(losses, limits.tail_confidence).ok();
    let breaches = [
        (
            exact_sum(weights.iter().copied()) != 1.0,
            "weights_not_fully_funded",
        ),
        (
            weights.iter().any(|w| *w < 0.0),
            "short_positions_not_supported",
        ),
        (
            in_cash < limits.min_cash || in_cash < 0.0,
            "cash_floor_breached",
        ),
        (gross > limits.max_gross, "gross_leverage_limit_breached"),
        (largest > limits.max_single, "concentration_limit_breached"),
        (losses.len() < limits.min_scenarios, "too_few_scenarios"),
        (tail_loss.is_none(), "invalid_derived_cvar"),
        (
            tail_loss.is_some_and(|loss| loss > limits.max_tail_loss),
            "empirical_cvar_budget_breached",
        ),
        (
            reported.is_some_and(|claim| claim < 0.0 || tail_loss != Some(claim)),
            "reported_cvar_mismatch",
        ),
    ];
    Ok(TargetRisk {
        gross,
        cash: in_cash,
        largest,
        tail_loss,
        breaches: breaches
            .into_iter()
            .filter_map(|(broken, code)| broken.then_some(code))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }

    #[test]
    fn moments_of_a_small_sample() {
        let m = sharpe_moments(&[1.0, 1.0, 1.0, 5.0]);
        close(m.sharpe, 1.0); // mean 2, sample deviation 2
        close(m.skew, 2.0 / 3.0_f64.sqrt());
        close(m.kurtosis, 7.0 / 3.0);
        assert!(sharpe_moments(&[0.1, 0.2]).sharpe.is_nan());
        let flat = sharpe_moments(&[0.5; 5]);
        assert!(flat.sharpe.is_nan() && flat.skew == 0.0 && flat.kurtosis == 3.0);
    }

    #[test]
    fn normal_quantile_undoes_normal_cdf() {
        close(normal_cdf(0.0), 0.5);
        close(normal_quantile(0.975), 1.959963984540054);
        for p in [1e-12, 1e-5, 0.02, 0.3, 0.5, 0.8, 0.95, 0.999999] {
            assert!(
                (normal_cdf(normal_quantile(p)) / p - 1.0).abs() < 1e-4,
                "{p}"
            );
        }
        assert!(normal_quantile(0.0).is_nan() && normal_quantile(1.0).is_nan());
    }

    #[test]
    fn luck_grows_with_the_number_of_trials() {
        assert_eq!(expected_max_sharpe(1, 0.01), Ok(0.0));
        let of = |n| expected_max_sharpe(n, 0.01).unwrap();
        assert!(of(100) > of(10) && of(10) > 0.0);
        assert!(expected_max_sharpe(0, 0.01).is_err());
        assert!(expected_max_sharpe(5, f64::NAN).is_err());
        assert_eq!(trial_sharpe_variance(&[0.1, f64::NAN], 50), Ok(0.02));
        close(trial_sharpe_variance(&[1.0, 3.0], 50).unwrap(), 2.0);
    }

    #[test]
    fn correlation_and_growth() {
        let a = [0.01, -0.02, 0.03];
        let twice = a.map(|x| 2.0 * x);
        close(correlation(&a, &twice).unwrap().unwrap(), 1.0);
        assert_eq!(correlation(&a, &[0.5; 3]), Ok(None));
        let growth = book_growth(&twice, &a).unwrap().unwrap();
        close(growth.main, 1.01 * 0.98 * 1.03);
        close(growth.ratio, growth.blended / growth.main);
        assert_eq!(book_growth(&a, &[0.0, -1.0, 0.0]), Ok(None));
        assert_eq!(annual_log_growth(&[-1.0]), None);
    }

    #[test]
    fn tail_loss_counts_part_of_the_scenario_on_the_edge() {
        let mut losses = vec![0.0; 38];
        losses.extend([0.2, 0.5]);
        close(tail_loss(&losses, 0.9625).unwrap(), (0.5 + 0.5 * 0.2) / 1.5);
        assert_eq!(tail_loss(&[-0.1; 40], 0.95), Ok(0.0));
        assert!(tail_loss(&[], 0.95).is_err());
        let mut ordered = losses.clone();
        ordered.reverse();
        assert_eq!(tail_loss(&ordered, 0.9), tail_loss(&losses, 0.9));
        close(expected_shortfall(&[0.1, -0.3, 0.2], 0.975), 0.3);
        close(scenario_cvar_loss(&losses, &[-1.0], 0.975).unwrap(), 0.5);
    }

    #[test]
    fn a_target_breaks_each_limit_by_name() {
        let limits = RiskLimits {
            min_cash: 0.1,
            max_single: 0.5,
            max_gross: 1.0,
            max_tail_loss: 0.05,
            tail_confidence: 0.95,
            min_scenarios: 20,
        };
        let rows = vec![vec![0.0, -0.02]; 20];
        let check = |weights: &[f64], reported| {
            let losses = scenario_losses(weights, 0, &rows).unwrap();
            target_risk(weights, 0, &losses, reported, &limits).unwrap()
        };
        let fine = check(&[0.5, 0.5], Some(0.01));
        assert_eq!((fine.tail_loss, fine.breaches), (Some(0.01), vec![]));
        assert_eq!(
            check(&[0.05, 0.96], Some(0.01)).breaches,
            [
                "weights_not_fully_funded",
                "cash_floor_breached",
                "gross_leverage_limit_breached",
                "concentration_limit_breached",
                "reported_cvar_mismatch"
            ]
        );
        assert!(scenario_losses(&[0.5, 0.5], 1, &rows).is_err());
        assert!(scenario_losses(&[1e308, 1e308], 0, &rows).is_err());
    }
}
