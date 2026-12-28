//! The rules between your holdings and an allocation proposal: the tax on a sale, the
//! bounds around a target mix, and what a trade improves or puts right.
//!
//! Every total is an exact sum, so the order of assets or lots never changes a result.

use crate::{CoreError, Day, Lot, LotMethod, exact_sum, plan_sale};

/// How far a weight may miss a bound before it counts as outside: the solver's precision.
const SOLVER_PRECISION: f64 = 1e-6;

/// `x`, or a plain zero when it isn't above zero (never a negative zero).
fn above_zero(x: f64) -> f64 {
    if x > 0.0 { x } else { 0.0 }
}

/// One complete row of a lots file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldLot {
    pub quantity: f64,
    pub cost_per_unit: f64,
    /// In an account where a sale isn't taxed, such as an IRA.
    pub sheltered: bool,
}

/// Value and total cost of each lot of a holding, at the holding's price today.
///
/// A sheltered lot gets its value as its cost, so a sale has no gain to tax. When the lots
/// don't add up to the shares held, the error is what they do add up to.
pub fn held_lots(
    market_value: f64,
    quantity: f64,
    lots: &[HeldLot],
) -> Result<Vec<(f64, f64)>, f64> {
    let total = exact_sum(lots.iter().map(|lot| lot.quantity));
    let near = (total - quantity).abs() <= 1e-4 * quantity;
    if !near {
        return Err(total);
    }
    Ok(lots
        .iter()
        .map(|lot| {
            let value = market_value * lot.quantity / total;
            let cost = if lot.sheltered {
                value
            } else {
                lot.quantity * lot.cost_per_unit
            };
            (value, cost)
        })
        .collect())
}

/// What selling part of a holding costs in tax.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaleTax {
    pub tax: f64,
    pub gain: f64,
    /// Reported, never taken off the tax: whether a loss can be used depends on the year's
    /// other gains and on purchases within 30 days.
    pub loss_not_counted: f64,
}

/// The tax on selling `dollars` of a holding, taking the least-taxed lots first.
/// Only gains are taxed, each at the rate for how long the lot was held.
pub fn sale_tax(
    lots: &[Lot],
    dollars: f64,
    sold_on: Day,
    short: f64,
    long: f64,
) -> Result<SaleTax, CoreError> {
    let (sold, missing) = plan_sale(lots, dollars, sold_on, LotMethod::MinTax { short, long })?;
    if missing > 1e-6 * dollars.max(1.0) {
        return Err(CoreError("sale is larger than the lots held"));
    }
    Ok(SaleTax {
        tax: exact_sum(sold.iter().map(|lot| {
            let rate = if lot.long_term { long } else { short };
            above_zero(lot.gain) * rate
        })),
        gain: exact_sum(sold.iter().map(|lot| above_zero(lot.gain))),
        loss_not_counted: exact_sum(sold.iter().map(|lot| above_zero(-lot.gain))),
    })
}

/// Lowest and highest weight of each asset around a target mix that adds up to 1.
pub fn target_bounds(mix: &[f64], band: f64) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let fraction = |x: f64| (0.0..=1.0).contains(&x);
    if !fraction(band) || !mix.iter().all(|w| fraction(*w)) {
        return Err(CoreError("target weights and band must be between 0 and 1"));
    }
    if (exact_sum(mix.iter().copied()) - 1.0).abs() > 1e-6 {
        return Err(CoreError("target mix must add up to 1"));
    }
    Ok((
        mix.iter().map(|w| above_zero(w - band)).collect(),
        mix.iter().map(|w| (w + band).min(1.0)).collect(),
    ))
}

/// True when any weight is outside its bounds by more than the solver's precision.
pub fn outside_band(weights: &[f64], low: &[f64], high: &[f64]) -> Result<bool, CoreError> {
    same_length(weights, &[low, high])?;
    Ok(weights.iter().zip(low).zip(high).any(|((w, lo), hi)| {
        let inside = lo - SOLVER_PRECISION <= *w && *w <= hi + SOLVER_PRECISION;
        !inside
    }))
}

fn same_length(first: &[f64], others: &[&[f64]]) -> Result<(), CoreError> {
    if others.iter().all(|x| x.len() == first.len()) {
        Ok(())
    } else {
        Err(CoreError("one value for each asset is needed"))
    }
}

/// The bounds that keep both the hard limits and the target mix, or None when no portfolio
/// can keep both.
#[allow(clippy::type_complexity)]
pub fn narrow_bounds(
    floor: &[f64],
    cap: &[f64],
    low: &[f64],
    high: &[f64],
) -> Result<Option<(Vec<f64>, Vec<f64>)>, CoreError> {
    same_length(floor, &[cap, low, high])?;
    let lo: Vec<f64> = floor.iter().zip(low).map(|(a, b)| a.max(*b)).collect();
    let hi: Vec<f64> = cap.iter().zip(high).map(|(a, b)| a.min(*b)).collect();
    let crossed = lo.iter().zip(&hi).any(|(a, b)| *a > b + 1e-10);
    if crossed
        || exact_sum(lo.iter().copied()) > 1.0 + 1e-10
        || exact_sum(hi.iter().copied()) < 1.0 - 1e-10
    {
        return Ok(None);
    }
    let lo = lo.iter().zip(&hi).map(|(a, b)| a.min(*b)).collect();
    Ok(Some((lo, hi)))
}

/// What keeps the portfolio from reaching its bounds, if anything does: a sale that is
/// blocked, or a limit on turnover (buys plus sells).
pub fn target_obstacle(
    now: &[f64],
    low: &[f64],
    high: &[f64],
    can_sell: &[bool],
    turnover_cap: Option<f64>,
) -> Result<Option<&'static str>, CoreError> {
    same_length(now, &[low, high])?;
    if can_sell.len() != now.len() {
        return Err(CoreError("one value for each asset is needed"));
    }
    let gap = |a: &[f64], b: &[f64]| -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| above_zero(x - y)).collect()
    };
    let (sells, buys) = (gap(now, high), gap(low, now));
    if sells.iter().zip(can_sell).any(|(s, ok)| !ok && *s > 1e-9) {
        return Ok(Some("target_mix_needs_a_blocked_sale"));
    }
    let least = 2.0 * exact_sum(sells).max(exact_sum(buys));
    Ok(turnover_cap
        .is_some_and(|cap| least > cap + 1e-9)
        .then_some("target_mix_needs_more_turnover"))
}

/// Expected return that a trade adds, as a fraction of the portfolio, before its costs:
/// expected returns times the change in weights. The level of return isn't an improvement.
pub fn trade_improvement(expected: &[f64], now: &[f64], new: &[f64]) -> Result<f64, CoreError> {
    same_length(expected, &[now, new])?;
    let moved = now.iter().zip(new).map(|(a, b)| b - a);
    Ok(exact_sum(expected.iter().zip(moved).map(|(m, d)| m * d)))
}

/// True when today's tail loss is over the budget and the trade brings it back inside.
pub fn restores_loss_budget(before: f64, after: f64, budget: f64) -> bool {
    after <= budget + 1e-9 && budget + 1e-9 < before - 1e-9
}

/// The solver's weights without its rounding noise, adding up to exactly 1.
///
/// The final risk check refuses a total that is off by any amount. The crumbs go to the
/// asset furthest from its own limits, so that they push none of them over.
pub fn exact_weights(solved: &[f64], low: &[f64], high: &[f64]) -> Result<Vec<f64>, CoreError> {
    same_length(solved, &[low, high])?;
    if solved.is_empty() || !solved.iter().chain(low).chain(high).all(|x| x.is_finite()) {
        return Err(CoreError("weights must be finite"));
    }
    let mut weights: Vec<f64> = solved
        .iter()
        .zip(low)
        .zip(high)
        .map(|((w, lo), hi)| round_12(*w).max(*lo).min(*hi))
        .collect();
    let mut widest = 0;
    let mut room = f64::NEG_INFINITY;
    for (i, w) in weights.iter().enumerate() {
        let left = (w - low[i]).min(high[i] - w);
        if left > room {
            (widest, room) = (i, left);
        }
    }
    weights[widest] = 0.0;
    weights[widest] = above_zero(1.0 - exact_sum(weights.iter().copied()));
    for _ in 0..4 {
        let total = exact_sum(weights.iter().copied());
        if total == 1.0 {
            break;
        }
        let w = weights[widest];
        weights[widest] = above_zero(if total < 1.0 {
            w.next_up()
        } else {
            w.next_down()
        });
    }
    Ok(weights)
}

/// The nearest number with 12 decimals, rounded from the exact value as Python's `round` is.
fn round_12(x: f64) -> f64 {
    // Adding zero turns a negative zero into a plain one.
    format!("{x:.12}").parse().unwrap_or(x) + 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const TODAY: Day = (2026, 11, 8);

    fn lot(value: f64, basis: f64, acquired: Day) -> Lot {
        Lot {
            value,
            basis: Some(basis),
            acquired: Some(acquired),
        }
    }

    #[test]
    fn lots_take_todays_price_and_have_to_add_up() {
        let rows = [
            HeldLot {
                quantity: 4.0,
                cost_per_unit: 50.0,
                sheltered: false,
            },
            HeldLot {
                quantity: 6.0,
                cost_per_unit: 90.0,
                sheltered: true,
            },
        ];
        assert_eq!(
            held_lots(1000.0, 10.0, &rows),
            Ok(vec![(400.0, 200.0), (600.0, 600.0)])
        );
        assert_eq!(held_lots(1000.0, 12.0, &rows), Err(10.0));
        assert_eq!(held_lots(1000.0, f64::NAN, &rows), Err(10.0));
    }

    #[test]
    fn only_gains_are_taxed_and_the_least_taxed_lots_go_first() {
        let lots = [
            lot(1000.0, 600.0, (2026, 10, 1)),
            lot(1000.0, 600.0, (2020, 1, 1)),
            lot(1000.0, 1250.0, (2020, 1, 1)),
        ];
        let sell = |dollars| sale_tax(&lots, dollars, TODAY, 0.5, 0.25);
        let first = sell(1000.0).unwrap();
        assert_eq!(
            (first.tax, first.gain, first.loss_not_counted),
            (0.0, 0.0, 250.0)
        );
        assert_eq!(sell(2000.0).unwrap().tax, 100.0);
        assert_eq!(sell(3000.0).unwrap().tax, 300.0);
        assert!(sell(3001.0).is_err());
    }

    #[test]
    fn a_target_mix_gives_bounds() {
        let (low, high) = target_bounds(&[0.75, 0.25, 0.0], 0.25).unwrap();
        assert_eq!(low, vec![0.5, 0.0, 0.0]);
        assert_eq!(high, vec![1.0, 0.5, 0.25]);
        assert!(!outside_band(&[0.5, 0.5, 0.0], &low, &high).unwrap());
        assert!(outside_band(&[0.4, 0.5, 0.1], &low, &high).unwrap());
        assert!(outside_band(&[f64::NAN, 0.5, 0.1], &low, &high).unwrap());
        assert!(target_bounds(&[0.5, 0.4], 0.1).is_err());
        assert!(target_bounds(&[1.5, -0.5], 0.1).is_err());
        assert!(target_bounds(&[1.0], f64::NAN).is_err());
    }

    #[test]
    fn a_mix_out_of_reach_says_what_is_in_the_way() {
        let (low, high) = ([0.4, 0.4], [0.6, 0.6]);
        let zero = [0.0, 0.0];
        let ones = [1.0, 1.0];
        assert_eq!(
            narrow_bounds(&zero, &ones, &low, &high).unwrap(),
            Some((low.to_vec(), high.to_vec()))
        );
        assert_eq!(
            narrow_bounds(&zero, &[1.0, 0.3], &low, &high).unwrap(),
            None
        );
        let now = [0.9, 0.1];
        let why = |sell: [bool; 2], cap| target_obstacle(&now, &low, &high, &sell, cap).unwrap();
        assert_eq!(why([true, true], None), None);
        assert_eq!(why([true, true], Some(0.7)), None);
        assert_eq!(
            why([true, true], Some(0.5)),
            Some("target_mix_needs_more_turnover")
        );
        assert_eq!(
            why([false, true], None),
            Some("target_mix_needs_a_blocked_sale")
        );
    }

    #[test]
    fn a_trade_is_judged_by_what_it_changes() {
        let gained = trade_improvement(&[0.5, 0.0], &[0.75, 0.25], &[0.5, 0.5]).unwrap();
        assert_eq!(gained, -0.125);
        assert!(trade_improvement(&[0.5], &[1.0, 0.0], &[1.0, 0.0]).is_err());
        assert!(restores_loss_budget(0.16, 0.10, 0.10));
        assert!(!restores_loss_budget(0.10, 0.05, 0.10));
        assert!(!restores_loss_budget(0.16, 0.11, 0.10));
        assert!(!restores_loss_budget(f64::NAN, 0.05, 0.10));
    }

    #[test]
    fn exact_weights_add_up_to_one_inside_their_limits() {
        let solved = [0.1 - 3e-17, 0.6 + 2e-13, 0.3 - 1e-13];
        let (low, high) = ([0.1, 0.0, 0.0], [1.0, 1.0, 0.3]);
        let weights = exact_weights(&solved, &low, &high).unwrap();
        assert_eq!(exact_sum(weights.iter().copied()), 1.0);
        assert_eq!(weights[0], 0.1);
        assert!((weights[1] - 0.6).abs() < 1e-12 && weights[2] <= 0.3);
        assert!(exact_weights(&[f64::NAN], &[0.0], &[1.0]).is_err());
        assert!(exact_weights(&[], &[], &[]).is_err());
    }
}
