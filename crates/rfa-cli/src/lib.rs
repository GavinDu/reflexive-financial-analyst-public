use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
pub struct Run {
    pub seed: u64,
    pub n: usize,
    pub m: usize,
    pub rv: Vec<f64>,
    pub pv: Vec<f64>,
    pub flags: Vec<bool>,
    pub traded: Vec<bool>,
}

#[derive(Deserialize)]
pub struct Sweep {
    pub runs: Vec<Run>,
    pub cost_bps: Vec<f64>,
    #[serde(default)]
    pub borrow_bps: f64,
    #[serde(default)]
    pub risk_free: f64,
    #[serde(default)]
    pub interval_end: bool,
}

#[derive(Serialize, Debug, PartialEq)]
pub struct Row {
    pub seed: u64,
    pub cost_bps: f64,
    pub final_equity: f64,
    pub max_drawdown: f64,
    pub total_turnover: f64,
    pub total_fees: f64,
}

pub fn run_sweep(sweep: &Sweep) -> Result<Vec<Row>, String> {
    if sweep.cost_bps.is_empty() {
        return Err("cost_bps must not be empty".to_string());
    }

    let mut rows = Vec::with_capacity(sweep.runs.len() * sweep.cost_bps.len());
    for run in &sweep.runs {
        for &cost in &sweep.cost_bps {
            let out = rfa_core::simulate(
                &run.rv,
                &run.pv,
                run.n,
                run.m,
                &run.flags,
                &run.traded,
                cost,
                sweep.borrow_bps,
                sweep.risk_free,
                sweep.interval_end,
            )
            .map_err(|e| format!("seed {}: {:?}", run.seed, e))?;

            let final_equity = out.equity.last().copied().unwrap_or(1.0);
            let max_drawdown = rfa_core::max_drawdown(&out.equity);
            let total_turnover: f64 = out.turnover.iter().sum();
            let total_fees: f64 = out.fees.iter().sum();

            rows.push(Row {
                seed: run.seed,
                cost_bps: cost,
                final_equity,
                max_drawdown,
                total_turnover,
                total_fees,
            });
        }
    }

    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_run(seed: u64) -> Run {
        Run {
            seed,
            n: 2,
            m: 1,
            rv: vec![0.01, 0.02],
            pv: vec![1.0, 1.0],
            flags: vec![true, false],
            traded: vec![true],
        }
    }

    #[test]
    fn two_runs_two_costs_seed_major_order() {
        let sweep = Sweep {
            runs: vec![sample_run(10), sample_run(20)],
            cost_bps: vec![0.0, 10.0],
            borrow_bps: 0.0,
            risk_free: 0.0,
            interval_end: false,
        };
        let rows = run_sweep(&sweep).expect("sweep should succeed");
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].seed, 10);
        assert_eq!(rows[0].cost_bps, 0.0);
        assert_eq!(rows[1].seed, 10);
        assert_eq!(rows[1].cost_bps, 10.0);
        assert_eq!(rows[2].seed, 20);
        assert_eq!(rows[2].cost_bps, 0.0);
        assert_eq!(rows[3].seed, 20);
        assert_eq!(rows[3].cost_bps, 10.0);
    }

    #[test]
    fn higher_cost_never_increases_final_equity_with_turnover() {
        let sweep = Sweep {
            runs: vec![sample_run(7)],
            cost_bps: vec![0.0, 5.0, 25.0],
            borrow_bps: 0.0,
            risk_free: 0.0,
            interval_end: false,
        };
        let rows = run_sweep(&sweep).expect("sweep should succeed");
        assert!(rows[0].total_turnover > 0.0);
        assert!(rows[1].final_equity <= rows[0].final_equity);
        assert!(rows[2].final_equity <= rows[1].final_equity);
    }

    #[test]
    fn malformed_run_returns_err_naming_seed() {
        let mut bad = sample_run(42);
        bad.rv = vec![0.01]; // n*m is 2
        let sweep = Sweep {
            runs: vec![bad],
            cost_bps: vec![0.0],
            borrow_bps: 0.0,
            risk_free: 0.0,
            interval_end: false,
        };
        let err = run_sweep(&sweep).expect_err("expected error for malformed run");
        assert!(err.contains("42"), "error should name seed 42: {err}");
    }

    #[test]
    fn empty_cost_grid_is_err() {
        let sweep = Sweep {
            runs: vec![sample_run(1)],
            cost_bps: vec![],
            borrow_bps: 0.0,
            risk_free: 0.0,
            interval_end: false,
        };
        let err = run_sweep(&sweep).expect_err("empty cost_bps should fail");
        assert_eq!(err, "cost_bps must not be empty");
    }
}
