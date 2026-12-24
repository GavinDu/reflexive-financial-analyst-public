# Rust crates

This workspace contains three crates:

- `rfa-core` implements pure value-path math.
- `rfa-py` provides the optional PyO3 extension, exposed to Python as
  `rfa_core_native`.
- `rfa-cli` provides a batch CLI for seed and parameter sweeps (`rfa-cli sweep <input.json>`).

Python remains the reference implementation and the fallback. Installing or
building the Rust extension is optional; the Python package continues to work
without it.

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
.venv/bin/python -m pytest -q tests/test_rust_core_parity.py
```

The link flags in `.cargo/config.toml` are needed on macOS when building the
extension.
