#!/usr/bin/env python3
"""Compare baseline vs resume (DCP at save step) metrics per training step."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List


def _exact(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=0.0) and a == b


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _step_metrics(doc: dict) -> Dict[str, Dict[str, float]]:
    steps = doc.get("steps")
    if isinstance(steps, dict) and steps:
        return {str(k): v for k, v in steps.items()}
    final = {}
    if doc.get("global_step") is not None and doc.get("final_loss") is not None:
        gs = str(doc["global_step"])
        final[gs] = {"loss": doc["final_loss"], "grad_norm": doc.get("final_grad_norm")}
    return final


def _merge_resume_path(save: dict, resume: dict) -> Dict[str, Dict[str, float]]:
    """Checkpoint-boundary step from the run that wrote DCP; continuation from resume."""
    merged = dict(_step_metrics(resume))
    save_steps = _step_metrics(save)
    boundary = str(save.get("save_max_steps", "3"))
    if boundary in save_steps:
        merged[boundary] = save_steps[boundary]
    return merged


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--save", type=Path, required=True, help="metrics_save.json at checkpoint step")
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument(
        "--steps",
        type=str,
        default="3,4,5,6",
        help="Comma-separated global steps to compare strictly",
    )
    args = parser.parse_args()

    baseline_steps = _step_metrics(_load(args.baseline))
    resume_steps = _merge_resume_path(_load(args.save), _load(args.resume))
    compare_steps: List[str] = [s.strip() for s in args.steps.split(",") if s.strip()]

    ok = True
    for step in compare_steps:
        if step not in baseline_steps:
            print(f"FAIL: baseline missing step {step}", file=sys.stderr)
            return 1
        if step not in resume_steps:
            print(f"FAIL: resume path missing step {step}", file=sys.stderr)
            return 1
        for key in ("loss", "grad_norm"):
            b = float(baseline_steps[step][key])
            r = float(resume_steps[step][key])
            step_ok = _exact(b, r)
            print(f"step {step} {key}: baseline={b:.17E} resume={r:.17E} match={step_ok}")
            ok = ok and step_ok

    print(f"overall match={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
