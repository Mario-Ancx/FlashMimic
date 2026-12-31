#!/usr/bin/env python3
"""Compare FlashMimic evaluation runs with full-corpus survival AND paired common-completed metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import numpy as np


def load_per_clip(eval_dir: Path) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    with (eval_dir / "per_clip.csv").open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            cid = r.get("clip_name") or r.get("clip_id") or r.get("clip") or r.get("clip_idx") or str(len(rows))
            parsed = {}
            for k, v in r.items():
                if v in ("", None):
                    continue
                if v in ("True", "true"):
                    parsed[k] = 1.0
                elif v in ("False", "false"):
                    parsed[k] = 0.0
                else:
                    try:
                        parsed[k] = float(v)
                    except ValueError:
                        pass
            rows[cid] = parsed
    return rows


def summarize_pair(base_dir: Path, opt_dir: Path, label: str) -> dict:
    sb = json.loads((base_dir / "summary.json").read_text())
    so = json.loads((opt_dir / "summary.json").read_text())
    eb = json.loads((base_dir / "eval_summary.json").read_text())["rows"][0]
    eo = json.loads((opt_dir / "eval_summary.json").read_text())["rows"][0]

    pb = load_per_clip(base_dir)
    po = load_per_clip(opt_dir)
    keys = sorted(set(pb.keys()) & set(po.keys()))

    # Detect success column
    succ_key = "success" if (keys and "success" in pb[keys[0]]) else "native_success"
    if keys and succ_key not in pb[keys[0]]:
        succ_key = next((k for k in pb[keys[0]] if "pass" in k or "succ" in k), "")

    base_pass = {k for k in keys if pb[k].get(succ_key, 0.0) > 0.5}
    opt_pass = {k for k in keys if po[k].get(succ_key, 0.0) > 0.5}
    common_pass = sorted(base_pass & opt_pass)

    def _mean(d, subset, col):
        vals = [d[k][col] for k in subset if col in d[k] and np.isfinite(d[k][col])]
        return float(np.mean(vals)) if vals else float("nan")

    # Find local/drift columns in per_clip.csv
    sample_cols = list(pb[keys[0]].keys()) if keys else []
    l_col = next((c for c in ("mpjpe_l_mm", "body_local_m") if c in sample_cols), "")
    d_col = next((c for c in ("root_drift_mean_mm", "root_pos_m") if c in sample_cols), "")
    scale_l = 1000.0 if l_col.endswith("_m") else 1.0
    scale_d = 1000.0 if d_col.endswith("_m") else 1.0

    out = {
        "label": label,
        "total_clips": eb["total_clips"],
        "base_passed": eb["passed"],
        "base_failed": eb["failed"],
        "base_pass_pct": eb["pass_rate"],
        "opt_passed": eo["passed"],
        "opt_failed": eo["failed"],
        "opt_pass_pct": eo["pass_rate"],
        "delta_passed": eo["passed"] - eb["passed"],
        "delta_pass_pp": round(eo["pass_rate"] - eb["pass_rate"], 4),
        "failure_reduction_pct": round(
            100.0 * (eb["failed"] - eo["failed"]) / max(eb["failed"], 1), 2
        ),
        "base_L_mm_all": eb["mpjpe_l_mm"],
        "opt_L_mm_all": eo["mpjpe_l_mm"],
        "base_drift_mm_all": eb["drift_mm"],
        "opt_drift_mm_all": eo["drift_mm"],
        "common_passed_count": len(common_pass),
        "fixed_by_opt": len(opt_pass - base_pass),
        "regressed_by_opt": len(base_pass - opt_pass),
        "both_failed": len(set(keys) - base_pass - opt_pass),
        "common_base_L_mm": round(_mean(pb, common_pass, l_col) * scale_l, 3) if l_col else None,
        "common_opt_L_mm": round(_mean(po, common_pass, l_col) * scale_l, 3) if l_col else None,
        "common_base_drift_mm": round(_mean(pb, common_pass, d_col) * scale_d, 3) if d_col else None,
        "common_opt_drift_mm": round(_mean(po, common_pass, d_col) * scale_d, 3) if d_col else None,
        "base_bodyori_deg": sb.get("gmt_metrics", {}).get("bodyori_deg"),
        "opt_bodyori_deg": so.get("gmt_metrics", {}).get("bodyori_deg"),
        "base_pck50_pct": sb.get("gmt_metrics", {}).get("pck50_pct"),
        "opt_pck50_pct": so.get("gmt_metrics", {}).get("pck50_pct"),
    }
    return out


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: compare_evals.py <base_eval_dir> <opt_eval_dir> <label>")
        sys.exit(2)
    res = summarize_pair(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
    print(json.dumps(res, indent=2))
