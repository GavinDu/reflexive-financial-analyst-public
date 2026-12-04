"""Independent cold-import receipts for the Batch 15J dependency candidate.

Use the exact baseline interpreter, then a separately copied candidate.
No warning filter mutations, installs, or proxy connections are performed.
A clean result is observational evidence only, not qualification.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

MODULES = (
    "socks", "urllib3.contrib.socks", "requests", "requests.adapters",
    "numpy", "pandas", "scipy", "scipy.optimize", "scipy.linalg",
    "scipy.sparse.linalg", "scipy.stats", "scipy.cluster.hierarchy",
    "scipy.spatial.distance", "scipy.special", "pgmpy", "pgmpy.inference",
    "torch", "vectorbt", "pydantic", "openai",
)

CHILD = r"""
import hashlib
import importlib
import json
import sys
import traceback
import warnings
from pathlib import Path

name, destination = sys.argv[1:3]
strict = ("error", None, Warning, None, 0)
receipt = {"module": name, "startup_error_first": bool(warnings.filters)
           and warnings.filters[0] == strict, "startup_filters": [
               repr(rule) for rule in warnings.filters], "import_completed": False,
           "qualification_certified": False}
try:
    module = importlib.import_module(name)
    receipt["import_completed"] = True
    origin = getattr(module, "__file__", None)
    receipt["origin"] = origin
    if origin and origin.endswith(".py"):
        receipt["source_sha256"] = hashlib.sha256(Path(origin).read_bytes()).hexdigest()
    receipt["version_attribute"] = str(getattr(module, "__version__", ""))

    # Emit separate, synthetic witnesses only after successful import.
    # Never add, remove or promote a filter to manufacture a pass.
    categories = [UserWarning]
    if name in {"requests", "requests.adapters", "urllib3.contrib.socks"}:
        from urllib3.exceptions import DependencyWarning
        categories.append(DependencyWarning)
    witnesses = []
    for category in categories:
        message = "RFA cold import warning witness"
        match = None
        for i, (action, msg, cls, mod, line) in enumerate(warnings.filters):
            if ((msg is None or msg.match(message)) and issubclass(category, cls)
                    and (mod is None or mod.match("__main__")) and line in (0, 1)):
                match = {"index": i, "action": action}
                break
        raised = False
        try:
            warnings.warn_explicit(message, category, "<rfa-cold-import>",
                                   1, module="__main__", registry={})
        except category:
            raised = True
        witnesses.append({"category": category.__module__ + "." + category.__name__,
                          "raised": raised, "first_matching_filter": match})
    receipt["witnesses"] = witnesses
finally:
    exception = sys.exception()
    if exception is not None:
        receipt["exception"] = {
            "type": type(exception).__module__ + "." + type(exception).__name__,
            "message": str(exception), "traceback": "".join(
                traceback.format_exception(exception)),
            "is_warning": isinstance(exception, Warning),
        }
    receipt["final_filters"] = [repr(rule) for rule in warnings.filters]
    receipt["final_error_first"] = bool(warnings.filters) and warnings.filters[0] == strict
    receipt["observed_policy_clean"] = (
        receipt["import_completed"] and receipt["startup_error_first"]
        and receipt["final_error_first"] and exception is None
        and all(item["raised"] for item in receipt.get("witnesses", [])))
    Path(destination).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
raise SystemExit(0 if receipt["observed_policy_clean"] else 1)
"""


def probe_module(name: str, directory: Path, *, timeout: int = 120,
                 isolated_startup: bool = False) -> dict:
    destination = directory / (name + ".json")
    if destination.exists():
        raise FileExistsError("cold import receipt already exists")
    flags = ["-I", "-S"] if isolated_startup else ["-I"]
    command = [sys.executable, *flags, "-W", "error", "-c", CHILD,
               name, str(destination)]
    try:
        process = subprocess.run(command, check=False, capture_output=True,
                                 text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return {"module": name, "status": "timeout", "exit_code": None,
                "stdout": (exc.stdout or b"").decode("utf-8", errors="replace"),
                "stderr": (exc.stderr or b"").decode("utf-8", errors="replace"),
                "observed_policy_clean": False, "qualification_certified": False}
    receipt = json.loads(destination.read_text(encoding="utf-8")) if destination.is_file() else {}
    return {**receipt, "module": name, "exit_code": process.returncode,
            "stdout": process.stdout, "stderr": process.stderr,
            "observed_policy_clean": process.returncode == 0
            and receipt.get("observed_policy_clean") is True,
            "qualification_certified": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--module", choices=MODULES, action="append")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if sys.version_info[:3] != (3, 13, 5) or not 1 <= args.timeout <= 300:
        parser.error("requires CPython 3.13.5 and timeout between 1 and 300 seconds")
    selected = args.module or MODULES
    if len(set(selected)) != len(selected):
        parser.error("duplicate module selection")
    # Exclusive creation protects prior evidence. Write each completed phase
    # immediately so an execution cap does not erase earlier receipts.
    clean = True
    with args.report.open("x", encoding="utf-8") as handle, tempfile.TemporaryDirectory() as tmp:
        for name in selected:
            result = probe_module(name, Path(tmp), timeout=args.timeout)
            clean = clean and result["observed_policy_clean"]
            handle.write(json.dumps(result) + "\n")
            handle.flush()
    return 0 if clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
