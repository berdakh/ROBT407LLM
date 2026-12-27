#!/usr/bin/env python3
"""Create an isolated CPU student install and retain logs, timings and versions.

Run from a checkout: python3 scripts/test_student_cpu_install.py --output /tmp/robt407-cpu
The output directory must not already exist. No activation or global install.
Use Python 3.12. Downloads packages; optional --models also downloads real weights.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", action="store_true", help="also run real Qwen generation/embedding smoke")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("the pinned CPU baseline uses Python 3.12; invoke with python3.12")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HOME=str(out / "hf-cache"),
               HF_HUB_DISABLE_TELEMETRY="1", MPLBACKEND="Agg",
               MPLCONFIGDIR=str(out / "matplotlib"), JUPYTER_CONFIG_DIR=str(out / "jupyter"),
               PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2",
               TOKENIZERS_PARALLELISM="false")
    python = str(out / "venv/bin/python")
    env["PATH"] = str(out / "venv/bin") + os.pathsep + env.get("PATH", "")
    result = {"platform": platform.platform(), "python": sys.version, "steps": [],
              "scope": "CPU API checks; scripted notebooks; real weights only with --models"}

    def run(name, command, timeout=1800):
        start = time.monotonic()
        code, error = None, None
        with (out / f"{name}.log").open("w") as log:
            try:
                code = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=timeout).returncode
            except (OSError, subprocess.TimeoutExpired) as exc:
                error = str(exc)
                log.write(error + "\n")
        result["steps"].append({"name": name, "command": command, "returncode": code,
                                "error": error, "seconds": round(time.monotonic() - start, 2)})
        (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{'PASS' if code == 0 else 'FAIL'} {name} ({time.monotonic() - start:.1f}s)", flush=True)
        return code == 0

    steps = [
        ("venv", [sys.executable, "-m", "venv", str(out / "venv")]),
        ("torch-cpu", [python, "-m", "pip", "install", "torch==2.14.1+cpu",
                       "--index-url", "https://download.pytorch.org/whl/cpu"]),
        ("dependencies", [python, "-m", "pip", "install", "--report", str(out / "install.json"),
                          "-r", str(ROOT / "requirements-lock.txt")]),
        ("pip-check", [python, "-m", "pip", "check"]),
        ("freeze", [python, "-m", "pip", "freeze", "--exclude-editable"]),
        ("offline-api", [python, str(ROOT / "scripts/student_cpu_smoke.py")]),
        # Test-only packages are installed AFTER recording the student environment.
        ("test-tools", [python, "-m", "pip", "install", "pytest==9.2.0", "ruff==0.17.8"]),
        ("unit-tests", [python, "-m", "pytest"]),
    ]
    for name, command in steps:
        if not run(name, command):
            return 1
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    for number in (17, 18, 19, 20, 21):
        source = next((ROOT / "notebook_src").glob(f"{number}_*.py"))
        if not run(f"notebook-{number}", [python, str(source)]):
            return 1
    if args.models:
        env.pop("HF_HUB_OFFLINE")
        env.pop("TRANSFORMERS_OFFLINE")
        if not run("real-model-smoke", [python, str(ROOT / "scripts/smoke_test.py")]):
            return 1
    print(f"Evidence: {out / 'results.json'}")
    print("Model quality, live servers, full notebooks 03/07/09 and GPU training need separate checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
