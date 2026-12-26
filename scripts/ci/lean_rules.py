#!/usr/bin/env python3
"""Prove the hypothesis rules in Lean and check that the Python code still follows them.

    python scripts/ci/lean_rules.py prove   --lean PATH/TO/bin/lean
    python scripts/ci/lean_rules.py compare --lean PATH/TO/bin/lean

``prove`` compiles every file in ``lean/``: the general theorems, then each frozen
cohort, read by Lean from its own JSON file. It also breaks a made-up cohort in
four ways and expects Lean to refuse each one.

``compare`` runs the rule the theorems are about next to ``resolve()`` on 3,000
cases, mostly at the edges, and the pass rule next to ``_decide`` on every
combination of its flags. Then it plants mistakes in ``resolve()``, in memory,
and expects each to be noticed. This is strong testing, not a proof about Python.

Nothing in the repo is written; Lean's output goes to a temporary folder.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
LEAN_DIR = ROOT / "lean"
COHORTS = ROOT / "research/hypotheses"
REGISTRY = ROOT / "reflexive/research/hypothesis_registry.py"
EXAMPLE = "lean/example/frozen_cohort.json"
# In order: each file only imports files before it.
FILES = (
    "Hypothesis",
    "PassRule",
    "Scoring",
    "ReadCohort",
    "CohortChecks",
    "Cohorts",
    "Example",
    "Audit",
)
CASES = 3000
# Frozen before a rule had to name its day, so it can't pass. Nothing else belongs here.
UNDATED_COHORTS = {"pb-2027.1"}


def run_lean(lean: str, out: Path, *args: str, stdin: str | None = None):
    return subprocess.run(
        [lean, *args],
        cwd=ROOT,
        env={**os.environ, "LEAN_PATH": str(out)},
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )


def compile_file(lean: str, out: Path, name: str, source: Path | None = None):
    source = source or LEAN_DIR / f"{name}.lean"
    return run_lean(lean, out, "-o", str(out / f"{name}.olean"), str(source))


def cohort_problems(cohorts: Path = COHORTS, lean_dir: Path = LEAN_DIR) -> list[str]:
    """Cohort files that Cohorts.lean doesn't read, or reads without proving them sound."""
    lines = (lean_dir / "Cohorts.lean").read_text(encoding="utf-8").splitlines()
    named = {}  # file -> its name in Lean
    for line in lines:
        if line.startswith("cohort "):
            name, path = line.removeprefix("cohort ").split(" from ")
            named[path.strip().strip('"')] = name
    theorems = [line for line in lines if line.startswith("theorem ")]
    problems = []
    for file in sorted(cohorts.glob("*/frozen_cohort.json")):
        path = f"research/hypotheses/{file.parent.name}/{file.name}"
        if path not in named:
            problems.append(f"{path} is not read by lean/Cohorts.lean")
        elif file.parent.name not in UNDATED_COHORTS and not any(
            f": Sound {named[path]} [" in line for line in theorems
        ):
            problems.append(f"{path} is read but not proved sound")
    return problems


# -- prove ---------------------------------------------------------------------


def broken_examples() -> dict[str, dict]:
    """The made-up cohort, spoiled in ways that must not get through."""
    text = (ROOT / EXAMPLE).read_text(encoding="utf-8")

    def spoil(change):
        doc = json.loads(text)
        change(doc["cohort"]["hypotheses"])
        return doc

    def repeat_march(rows):  # also excludes the June row, and nobody explained it
        rows.append({**rows[0], "hypothesis_id": "made-up-rate-september"})

    def early_deadline(rows):
        rows[0]["resolution"]["resolve_by"] = "2027-03-01T00:00:00Z"

    return {
        "a row without its day": spoil(
            lambda rows: rows[0]["resolution"].pop("for_period")
        ),
        "a contradiction nobody explained": spoil(repeat_march),
        "a deadline before the window ends": spoil(early_deadline),
        "a field Lean doesn't know": spoil(
            lambda rows: rows[0]["resolution"].update(rounding="up")
        ),
    }


def prove(lean: str) -> int:
    problems = cohort_problems()
    if problems:
        print("\n".join(problems))
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for name in FILES:
            start = time.monotonic()
            done = compile_file(lean, out, name)
            text = (done.stdout + done.stderr).strip()
            # `sorry` is only a warning to Lean, so any message but Audit's own is a failure.
            ok = done.returncode == 0 and (name == "Audit" or not text)
            print(f"{'proved' if ok else 'FAILED'}  {name}  {time.monotonic() - start:.1f} s")
            if text:
                print(text)
            if not ok:
                return 1
        example = (LEAN_DIR / "Example.lean").read_text(encoding="utf-8")
        for label, doc in broken_examples().items():
            path = out / "broken.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            source = out / "Broken.lean"
            source.write_text(example.replace(EXAMPLE, str(path)), encoding="utf-8")
            if compile_file(lean, out, "Broken", source).returncode == 0:
                print(f"MISSED  {label}")
                return 1
            print(f"refused {label}")
    return 0


# -- compare -------------------------------------------------------------------


def registry(change: tuple[str, str] | None = None):
    """The registry module, optionally with one piece of its source replaced in memory."""
    text = REGISTRY.read_text(encoding="utf-8")
    if change:
        if text.count(change[0]) != 1:
            raise SystemExit(f"can't plant a mistake, expected once in the source: {change[0]}")
        text = text.replace(*change)
    spec = importlib.util.spec_from_loader(
        "reflexive.research.hypothesis_registry_copy", loader=None
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "reflexive.research"
    sys.modules[spec.name] = module
    exec(compile(text, str(REGISTRY), "exec"), module.__dict__)  # noqa: S102
    return module


def _seconds(text: str) -> int:
    return int(datetime.fromisoformat(text).timestamp())


def settle_cases(seed: int = 7) -> list[SimpleNamespace]:
    """Random logs on the frozen rows, at and around every edge the rule has."""
    rows = [
        h
        for path in sorted(COHORTS.glob("*/frozen_cohort.json"))
        for h in json.loads(path.read_text(encoding="utf-8"))["cohort"]["hypotheses"]
    ]
    rng, cases = random.Random(seed), []
    for _ in range(CASES):
        row = rng.choice(rows)
        rule = row["resolution"]
        yes_no = rule["kind"] == "occurs"
        opens, closes = _seconds(rule["window_end"]), _seconds(rule["resolve_by"])
        cut = 0.0 if yes_no else rule["threshold"]
        times = [
            opens - 1, opens, opens + 1, opens + 2,
            (opens + closes) // 2, closes - 1, closes, closes + 1,
        ]  # fmt: skip
        releases = [
            (
                rng.choice(times),
                rng.choice([True, False])
                if yes_no
                else round(cut + rng.choice([0, 0.1, -0.1]), 3),
                rng.random() < 0.7,  # is it for the day the rule names?
            )
            for _ in range(rng.randint(0, 4))
        ]
        cases.append(
            SimpleNamespace(
                row=row, dated=rng.random() < 0.5, opens=opens, closes=closes,
                cut=cut, releases=releases, asof=rng.choice(times),
            )
        )  # fmt: skip
    return cases


def settle_line(c: SimpleNamespace) -> str:
    words = [
        "settle", int(c.dated), c.row["resolution"]["comparator"] or ">",
        c.opens, c.closes, round(c.cut * 1000), c.asof,
    ]  # fmt: skip
    words += [f"{t},{round(float(v) * 1000)},{int(named)}" for t, v, named in c.releases]
    return " ".join(map(str, words))


def python_settles(module, cases: list[SimpleNamespace]) -> list[str]:
    out = []
    for c in cases:
        rule = {**c.row["resolution"], "for_period": "right-day" if c.dated else None}
        schema = module.SCHEMA_VERSION if c.dated else module.UNDATED_SCHEMA
        h = module.Hypothesis(**{**c.row, "schema_version": schema, "resolution": rule})
        log = [
            module.ResolutionObservation(
                source_id=rule["source_id"],
                observable=rule["observable"],
                published_at=datetime.fromtimestamp(t, UTC),
                value=v,
                for_period="right-day" if named else "other-day",
            )
            for t, v, named in c.releases
        ]
        asof = datetime.fromtimestamp(c.asof, UTC)
        out.append(module.resolve(h, log, asof=asof).status)
    return out


PLANTED = {
    "window end counted": (
        "rule.window_end < o.published_at",
        "rule.window_end <= o.published_at",
    ),
    "last release instead of first": ("first_time = min(", "first_time = max("),
    "deadline moved": ("if asof < rule.resolve_by:", "if asof <= rule.resolve_by:"),
    "tie on the wrong side": (
        '">=": value >= self.threshold',
        '">=": value > self.threshold',
    ),
    "conflict ignored": (
        "if len({(isinstance(o.value, bool), o.value) for o in first}) > 1:",
        "if False:",
    ),
    "deadline ignored": ("<= min(rule.resolve_by, asof)", "<= asof"),
    "day not asked": ("and rule.for_period in (None, o.for_period)", ""),
}

FLAG_CODES = {  # position among PassRule.Flags -> the reason code that sets it
    0: "LOOKAHEAD_DETECTED",
    2: "NEWS_SCORED_AFTER_THE_FACT",
    5: "INSUFFICIENT_HOLDOUT",
    6: "REPLICATION_FAILED",
    10: "COST_FRAGILE",
}


def flag_combinations() -> list[tuple[bool, ...]]:
    """All of them, except evidence that is made up and real at once."""
    return [f for f in itertools.product((False, True), repeat=11) if not (f[3] and f[4])]


def python_decides(flags: tuple[bool, ...]) -> str:
    from reflexive.exploration.verdict import _decide
    from reflexive.research.papers.fates import Fate

    fate = SimpleNamespace(
        reason_codes=tuple(code for i, code in FLAG_CODES.items() if flags[i]),
        fate=Fate.KEEP_INDEPENDENT if flags[7] else Fate.DISCARD,
    )
    grade = "synthetic" if flags[3] else "post_publication_oos" if flags[4] else "replication"
    decision, _ = _decide(
        fate,
        grade,
        [SimpleNamespace(status="supports")] if flags[8] else [],
        [SimpleNamespace(relation="complement")] if flags[9] else [],
        [],
        SimpleNamespace(reason_code="MODEL_CUTOFF_UNKNOWN") if flags[1] else None,
    )
    return decision


def lean_answers(lean: str, lines: list[str]) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for name in ("Hypothesis", "PassRule"):
            done = compile_file(lean, out, name)
            if done.returncode:
                raise SystemExit(done.stdout + done.stderr)
        done = run_lean(
            lean, out, "--run", "lean/Compare.lean", stdin="\n".join(lines) + "\n"
        )
    answers = done.stdout.split()
    if done.returncode or len(answers) != len(lines):
        raise SystemExit(f"Lean answered {len(answers)} of {len(lines)} cases\n{done.stderr}")
    return answers


def differences(left: list[str], right: list[str]) -> int:
    return sum(a != b for a, b in zip(left, right, strict=True))


def compare(lean: str) -> int:
    sys.path.insert(0, str(ROOT))
    cases, flags = settle_cases(), flag_combinations()
    answers = lean_answers(
        lean,
        [settle_line(c) for c in cases]
        + [" ".join(["decide", *(str(int(x)) for x in f)]) for f in flags],
    )
    settled, decided = answers[: len(cases)], answers[len(cases) :]

    off = differences(settled, python_settles(registry(), cases))
    print(f"resolve(): {off} differences in {len(cases)} cases")
    failed = off > 0
    off = differences(decided, [python_decides(f) for f in flags])
    print(f"_decide(): {off} differences in all {len(flags)} combinations")
    failed |= off > 0
    for label, change in PLANTED.items():
        seen = differences(settled, python_settles(registry(change), cases))
        failed |= seen == 0
        print(f"planted mistake, {label}: {f'noticed in {seen} cases' if seen else 'MISSED'}")
    return int(failed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("prove", "compare"))
    parser.add_argument("--lean", required=True, help="path to the lean program")
    args = parser.parse_args(argv)
    return (prove if args.step == "prove" else compare)(str(Path(args.lean).resolve()))


if __name__ == "__main__":
    sys.exit(main())
