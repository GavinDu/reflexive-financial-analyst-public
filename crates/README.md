# Rust crates

This workspace contains three crates:

- `rfa-core` is the core library: value path, news weights, simulator, bootstrap
  loops, tax brackets and more. Numbers in, numbers out.
- `rfa-py` provides the optional PyO3 extension, `rfa_core_native`. Python code never
  imports it directly: `from rfa_core import native` is the one door, and it refuses a
  build whose version is not the one the source needs.
- `rfa-cli` provides a batch CLI for seed and parameter sweeps (`rfa-cli sweep <input.json>`).

Python remains the reference implementation and the fallback. Installing or
building the Rust extension is optional; the Python package continues to work
without it.

Both must give the same floats, not just close ones, because evidence is
fingerprinted from its floats. So each sum has a fixed order, the same in Rust and in Python (`np_sum` is NumPy's
order), and `tests/test_core_exact.py` compares every bit. Don't leave a sum behind a
fingerprint to pandas: its order depends on its version and on the memory layout.
Two pieces can't promise that and are compared within a tolerance: the CVaR linear
program (another solver than SciPy's) and the overlay growth gap (another `log1p`).

When a result or a signature changes, raise the version in the four files under
`crates/` and `CORE_VERSION` in `rfa_core/__init__.py`, then rebuild.

The Rust code reads and writes contract records only. It does not fetch data.

## Development

Run the Rust tests, lints, and formatter check from the workspace directory:

```sh
cd crates && cargo test && cargo clippy --all-targets -- -D warnings && cargo fmt --check
```

Build and install the optional extension from the repository root:

```sh
.venv/bin/maturin develop --release -m crates/rfa-py/Cargo.toml
```

Run the Python/Rust parity tests from the repository root:

```sh
.venv/bin/python -m pytest -q tests/test_core_exact.py tests/test_rust_core_parity.py
```

The link flags in `.cargo/config.toml` are needed on macOS when building the
extension.
