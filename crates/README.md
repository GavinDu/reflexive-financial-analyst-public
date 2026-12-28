# Rust crates

This workspace contains three crates:

- `rfa-core` is the core library: value path, news weights, simulator, bootstrap
  loops, tax brackets, the rules between holdings and an allocation proposal
  (`src/allocation.rs`), the check for causes of big moves (`src/causes.rs`) and more.
  Numbers in, numbers out. Its one dependency is `libm`.
- `rfa-py` holds the PyO3 bindings. `pip install` compiles them into `rfa_core/_native`.
  Python code never imports that directly: `from rfa_core import native` is the one door,
  and it stops on a missing build or one whose version is not the one the source needs.
- `rfa-cli` provides a batch CLI for seed and parameter sweeps (`rfa-cli sweep <input.json>`).

Rust is required: each rule lives once, here. The Python version of a rule that has moved
is kept in `tests/python_reference.py`, and only tests use it.

Evidence is fingerprinted from its floats, so a rule that moves here must give the same
floats as before, not just close ones. Each sum therefore has a fixed order (`np_sum` is
NumPy's), and `tests/test_core_exact.py` compares every bit. The reported statistics that
need a logarithm, an exponential or the bell curve (`src/statistics.rs`) take them from the
`libm` crate, not from the system, so they have the same digits on every computer. They
aren't part of the evidence fingerprint.

When a result or a signature changes, raise the version in the three `Cargo.toml`
files and `CORE_VERSION` in `rfa_core/__init__.py`, then rebuild.

The Rust code reads and writes contract records only. It does not fetch data.

## Development

Run the Rust tests, lints, and formatter check from the workspace directory:

```sh
cd crates && cargo test && cargo clippy --all-targets -- -D warnings && cargo fmt --check
```

Rebuild the extension from the repository root after a change:

```sh
python -m pip install -e .
```

Run the Python/Rust parity tests from the repository root:

```sh
python -m pytest -q tests/test_core_exact.py tests/test_rust_core_parity.py
```

The link flags in `.cargo/config.toml` are for `cargo test` on macOS.
