//! Which account makes each trade: the tax lots pick the account of a sale.
use crate::{CoreError, Day, Lot, LotMethod, exact_sum, is_wash_sale, plan_sale};

/// One tax lot and the account that holds it.
#[derive(Debug, Clone, Copy)]
pub struct AccountLot {
    pub lot: Lot,
    pub account: usize,
    pub sheltered: bool,
}

/// A sale split over accounts.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitSale {
    /// Dollars sold in each account, in the accounts' order; all zero when unplaced.
    pub by_account: Vec<f64>,
    /// Tax on the sale in the accounts allowed to sell.
    pub tax: f64,
    /// Tax on the same sale with every account, as tax.evaluate prices it.
    pub tax_without_limits: f64,
    /// A loss lot is sold while the ticker was bought within 30 days.
    pub wash_sale: bool,
    /// Why the sale can't be placed.
    pub unplaced: Option<&'static str>,
}

struct Planned {
    sold: Vec<(usize, crate::SoldLot)>,
    missing: f64,
    tax: f64,
}

fn plan_indices(
    lots: &[AccountLot],
    indices: &[usize],
    dollars: f64,
    sold_on: Day,
    method: LotMethod,
    short: f64,
    long: f64,
) -> Result<Planned, CoreError> {
    let ordered_lots: Vec<Lot> = indices.iter().map(|&i| lots[i].lot).collect();
    let (sold, missing) = plan_sale(&ordered_lots, dollars, sold_on, method)?;
    let sold: Vec<(usize, crate::SoldLot)> = sold
        .into_iter()
        .map(|item| (indices[item.lot], item))
        .collect();
    let tax = exact_sum(
        sold.iter()
            .map(|(_, item)| item.gain.max(0.0) * if item.long_term { long } else { short }),
    );
    Ok(Planned { sold, missing, tax })
}

/// Splits a sale of `dollars` over accounts by its tax lots, in the least-tax order, using
/// only lots in accounts where `can_sell` is true. Refuses a split that costs more tax than
/// the same sale with every account. `days_since_purchases` are the days since each purchase
/// of the ticker in any account.
pub fn split_sale(
    lots: &[AccountLot],
    dollars: f64,
    sold_on: Day,
    short: f64,
    long: f64,
    can_sell: &[bool],
    days_since_purchases: &[i64],
) -> Result<SplitSale, CoreError> {
    if lots.iter().any(|lot| lot.account >= can_sell.len()) {
        return Err(CoreError("lot in an unknown account"));
    }
    if !dollars.is_finite() || dollars < 0.0 {
        return Err(CoreError("sale must be finite and not negative"));
    }

    let recent = is_wash_sale(-1.0, days_since_purchases);
    let method = if recent {
        LotMethod::MinTaxLossesLast { short, long }
    } else {
        LotMethod::MinTax { short, long }
    };
    let mut indices: Vec<usize> = (0..lots.len()).collect();
    indices.sort_by_key(|&i| !lots[i].sheltered);

    let all = plan_indices(lots, &indices, dollars, sold_on, method, short, long)?;
    let tolerance = 1e-6 * dollars.max(1.0);
    if all.missing > tolerance {
        return Err(CoreError("sale is larger than the lots held"));
    }

    let allowed_indices: Vec<usize> = indices
        .iter()
        .copied()
        .filter(|&i| can_sell[lots[i].account])
        .collect();
    let allowed = plan_indices(
        lots,
        &allowed_indices,
        dollars,
        sold_on,
        method,
        short,
        long,
    )?;
    let mut by_account = vec![0.0; can_sell.len()];
    for (index, item) in &allowed.sold {
        by_account[lots[*index].account] += item.amount;
    }
    let wash_sale = recent && allowed.sold.iter().any(|(_, item)| item.gain < 0.0);
    let unplaced = if allowed.missing > tolerance {
        Some("not_enough_in_accounts_allowed_to_sell")
    } else if allowed.tax > all.tax + 1e-9 * dollars.max(1.0) {
        Some("account_limit_raises_tax")
    } else {
        None
    };
    if unplaced.is_some() {
        by_account.fill(0.0);
    }

    Ok(SplitSale {
        by_account,
        tax: allowed.tax,
        tax_without_limits: all.tax,
        wash_sale,
        unplaced,
    })
}

/// A purchase placed in one account.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed {
    pub asset: usize,
    pub account: usize,
    pub dollars: f64,
}

/// Places purchases in accounts, paid only by cash already in each account, never by sale
/// proceeds. `wanted` is dollars to buy per asset (0 for none), `cash` each account's cash,
/// `can_buy[asset][account]` whether that account may buy that asset. `budget` is the most
/// spent in all (it keeps the cash floor), and every open buy is taken off every account,
/// because an open order doesn't say which account pays. A piece under `min_trade` is not
/// placed. Returns the pieces and what is left unplaced per asset.
pub fn place_buys(
    wanted: &[f64],
    cash: &[f64],
    can_buy: &[Vec<bool>],
    budget: f64,
    open_buys: f64,
    min_trade: f64,
) -> Result<(Vec<Placed>, Vec<f64>), CoreError> {
    if can_buy.len() != wanted.len() || can_buy.iter().any(|row| row.len() != cash.len()) {
        return Err(CoreError("one row of accounts for each asset is needed"));
    }
    if wanted
        .iter()
        .chain(cash)
        .chain([&budget, &open_buys, &min_trade])
        .any(|amount| !amount.is_finite() || *amount < 0.0)
    {
        return Err(CoreError("amounts must be finite and not negative"));
    }

    let mut left: Vec<f64> = cash
        .iter()
        .map(|amount| (amount - open_buys).max(0.0))
        .collect();
    let mut budget_left = budget;
    let mut order: Vec<usize> = (0..wanted.len())
        .filter(|&asset| wanted[asset] > 0.0)
        .collect();
    order.sort_by_key(|&asset| can_buy[asset].iter().filter(|&&allowed| allowed).count());

    let mut pieces = Vec::new();
    let mut unplaced = vec![0.0; wanted.len()];
    for asset in order {
        let mut need = wanted[asset];
        for (account, &allowed) in can_buy[asset].iter().enumerate() {
            if !allowed {
                continue;
            }
            let take = need.min(left[account]).min(budget_left);
            if take < min_trade.max(1e-9) {
                continue;
            }
            pieces.push(Placed {
                asset,
                account,
                dollars: take,
            });
            need -= take;
            left[account] -= take;
            budget_left -= take;
        }
        if need > 1e-9 {
            unplaced[asset] = need;
        }
    }
    Ok((pieces, unplaced))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lot(value: f64, basis: f64, acquired: Day) -> Lot {
        Lot {
            value,
            basis: Some(basis),
            acquired: Some(acquired),
        }
    }

    #[test]
    fn places_one_asset_across_two_accounts() {
        let (pieces, unplaced) = place_buys(
            &[120.0],
            &[100.0, 50.0],
            &[vec![true, true]],
            1000.0,
            0.0,
            0.0,
        )
        .unwrap();
        assert_eq!(
            pieces,
            vec![
                Placed {
                    asset: 0,
                    account: 0,
                    dollars: 100.0
                },
                Placed {
                    asset: 0,
                    account: 1,
                    dollars: 20.0
                },
            ]
        );
        assert_eq!(unplaced, vec![0.0]);
    }

    #[test]
    fn open_buys_reduce_every_accounts_available_cash() {
        let (pieces, unplaced) = place_buys(
            &[150.0],
            &[100.0, 50.0],
            &[vec![true, true]],
            1000.0,
            30.0,
            0.0,
        )
        .unwrap();
        assert_eq!(
            pieces,
            vec![
                Placed {
                    asset: 0,
                    account: 0,
                    dollars: 70.0
                },
                Placed {
                    asset: 0,
                    account: 1,
                    dollars: 20.0
                },
            ]
        );
        assert_eq!(unplaced, vec![60.0]);
    }

    #[test]
    fn budget_limits_total_purchases() {
        let (pieces, unplaced) = place_buys(
            &[150.0],
            &[100.0, 50.0],
            &[vec![true, true]],
            60.0,
            0.0,
            0.0,
        )
        .unwrap();
        assert_eq!(
            pieces,
            vec![Placed {
                asset: 0,
                account: 0,
                dollars: 60.0
            }]
        );
        assert_eq!(unplaced, vec![90.0]);
    }

    #[test]
    fn assets_with_fewer_allowed_accounts_are_placed_first() {
        let (pieces, unplaced) = place_buys(
            &[100.0, 100.0],
            &[100.0, 0.0],
            &[vec![true, true], vec![true, false]],
            1000.0,
            0.0,
            0.0,
        )
        .unwrap();
        assert_eq!(
            pieces,
            vec![Placed {
                asset: 1,
                account: 0,
                dollars: 100.0
            }]
        );
        assert_eq!(unplaced, vec![100.0, 0.0]);
    }

    #[test]
    fn forbidden_account_never_receives_a_purchase() {
        let (pieces, unplaced) = place_buys(
            &[50.0],
            &[100.0, 0.0],
            &[vec![false, true]],
            1000.0,
            0.0,
            0.0,
        )
        .unwrap();
        assert!(pieces.is_empty());
        assert_eq!(unplaced, vec![50.0]);
    }

    #[test]
    fn pieces_below_min_trade_are_skipped() {
        let (pieces, unplaced) = place_buys(
            &[105.0],
            &[100.0, 10.0],
            &[vec![true, true]],
            1000.0,
            0.0,
            25.0,
        )
        .unwrap();
        assert_eq!(
            pieces,
            vec![Placed {
                asset: 0,
                account: 0,
                dollars: 100.0
            }]
        );
        assert_eq!(unplaced, vec![5.0]);
    }

    #[test]
    fn invalid_shape_or_non_finite_amount_is_an_error() {
        assert!(matches!(
            place_buys(&[50.0], &[100.0], &[], 1000.0, 0.0, 0.0),
            Err(CoreError("one row of accounts for each asset is needed"))
        ));
        assert!(matches!(
            place_buys(&[f64::NAN], &[100.0], &[vec![true]], 1000.0, 0.0, 0.0),
            Err(CoreError("amounts must be finite and not negative"))
        ));
    }

    #[test]
    fn unrestricted_tax_matches_allocation_sale_tax() {
        let plain = [
            lot(100.0, 70.0, (2025, 1, 1)),
            lot(80.0, 75.0, (2026, 6, 1)),
        ];
        let account_lots: Vec<AccountLot> = plain
            .iter()
            .map(|&lot| AccountLot {
                lot,
                account: 0,
                sheltered: false,
            })
            .collect();
        let expected = crate::allocation::sale_tax(&plain, 120.0, (2026, 12, 28), 0.4, 0.2)
            .unwrap()
            .tax;
        let result =
            split_sale(&account_lots, 120.0, (2026, 12, 28), 0.4, 0.2, &[true], &[]).unwrap();
        assert!((result.tax_without_limits - expected).abs() < 1e-12);
        assert!((result.tax - result.tax_without_limits).abs() < 1e-12);
    }

    #[test]
    fn sheltered_lot_wins_when_taxable_lot_is_available() {
        let account_lots = [
            AccountLot {
                lot: lot(100.0, 70.0, (2025, 1, 1)),
                account: 0,
                sheltered: false,
            },
            AccountLot {
                lot: lot(80.0, 80.0, (2026, 6, 1)),
                account: 1,
                sheltered: true,
            },
        ];
        let result = split_sale(
            &account_lots,
            80.0,
            (2026, 12, 28),
            0.4,
            0.2,
            &[true, true],
            &[],
        )
        .unwrap();
        assert_eq!(result.by_account, vec![0.0, 80.0]);
        assert_eq!(result.tax, 0.0);
        assert_eq!(result.unplaced, None);
    }

    #[test]
    fn account_limit_that_forces_taxable_lot_is_unplaced() {
        let account_lots = [
            AccountLot {
                lot: lot(100.0, 70.0, (2025, 1, 1)),
                account: 0,
                sheltered: false,
            },
            AccountLot {
                lot: lot(80.0, 80.0, (2026, 6, 1)),
                account: 1,
                sheltered: true,
            },
        ];
        let result = split_sale(
            &account_lots,
            80.0,
            (2026, 12, 28),
            0.4,
            0.2,
            &[true, false],
            &[],
        )
        .unwrap();
        assert_eq!(result.unplaced, Some("account_limit_raises_tax"));
        assert_eq!(result.by_account, vec![0.0, 0.0]);
    }

    #[test]
    fn insufficient_allowed_accounts_is_unplaced() {
        let account_lots = [AccountLot {
            lot: lot(100.0, 70.0, (2025, 1, 1)),
            account: 0,
            sheltered: false,
        }];
        let result = split_sale(
            &account_lots,
            80.0,
            (2026, 12, 28),
            0.4,
            0.2,
            &[false, true],
            &[],
        )
        .unwrap();
        assert_eq!(
            result.unplaced,
            Some("not_enough_in_accounts_allowed_to_sell")
        );
        assert_eq!(result.by_account, vec![0.0, 0.0]);
    }

    #[test]
    fn recent_purchase_defers_loss_lots_but_old_purchase_does_not() {
        let account_lots = [
            AccountLot {
                lot: lot(100.0, 120.0, (2025, 1, 1)),
                account: 0,
                sheltered: false,
            },
            AccountLot {
                lot: lot(80.0, 80.0, (2026, 6, 1)),
                account: 1,
                sheltered: true,
            },
        ];
        let sheltered = split_sale(
            &account_lots,
            80.0,
            (2026, 12, 28),
            0.4,
            0.2,
            &[true, true],
            &[10],
        )
        .unwrap();
        assert_eq!(sheltered.by_account, vec![0.0, 80.0]);
        assert!(!sheltered.wash_sale);

        let both = split_sale(
            &account_lots,
            180.0,
            (2026, 12, 28),
            0.4,
            0.2,
            &[true, true],
            &[10],
        )
        .unwrap();
        assert!(both.wash_sale);

        let old_purchase = split_sale(
            &account_lots,
            100.0,
            (2026, 12, 28),
            0.4,
            0.2,
            &[true, true],
            &[45],
        )
        .unwrap();
        assert!(old_purchase.by_account[0] > 0.0);
        assert!(!old_purchase.wash_sale);
    }

    #[test]
    fn unknown_account_is_an_error() {
        let account_lots = [AccountLot {
            lot: lot(100.0, 70.0, (2025, 1, 1)),
            account: 2,
            sheltered: false,
        }];
        assert!(matches!(
            split_sale(
                &account_lots,
                50.0,
                (2026, 12, 28),
                0.4,
                0.2,
                &[true, true],
                &[]
            ),
            Err(CoreError("lot in an unknown account"))
        ));
    }
}
