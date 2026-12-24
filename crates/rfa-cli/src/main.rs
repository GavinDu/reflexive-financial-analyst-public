use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::process;

const USAGE: &str = "usage: rfa-cli sweep <input.json>";

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 || args[1] != "sweep" {
        return Err(USAGE.to_string());
    }

    let input_path = &args[2];
    let raw =
        fs::read_to_string(input_path).map_err(|e| format!("failed to read {input_path}: {e}"))?;
    let sweep: rfa_cli::Sweep =
        serde_json::from_str(&raw).map_err(|e| format!("invalid sweep JSON: {e}"))?;
    let rows = rfa_cli::run_sweep(&sweep)?;

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for row in &rows {
        let line =
            serde_json::to_string(row).map_err(|e| format!("failed to serialize row: {e}"))?;
        writeln!(out, "{line}").map_err(|e| format!("failed to write stdout: {e}"))?;
    }
    out.flush()
        .map_err(|e| format!("failed to flush stdout: {e}"))?;
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        process::exit(2);
    }
}
