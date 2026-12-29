"""Smoke tests for the bundled .agents/skills/flashmimic preflight scripts."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECK_CONTRACT = ROOT / ".agents/skills/flashmimic/scripts/check_contract.py"
CHECK_EVAL = ROOT / ".agents/skills/flashmimic/scripts/check_eval.py"


def _run_script(script: Path, *args: str) -> tuple[int, dict]:
    proc = subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, check=False)
    assert proc.stdout.strip(), f"Empty stdout (rc={proc.returncode}, stderr={proc.stderr!r})"
    return proc.returncode, json.loads(proc.stdout)


@pytest.mark.parametrize(
    ("preset", "expected_robot", "expected_utd", "expected_storage"),
    [
        ("configs/g1_default.yaml", "g1_29dof", 2, "cuda"),
        ("configs/g1_robust.yaml", "g1_29dof", 2, "cuda"),
        ("configs/g1_real.yaml", "g1_29dof", 2, "cuda"),
        ("configs/g1_terrain.yaml", "g1_29dof", 2, "cuda"),
        ("configs/g1_rtx5090_32gb.yaml", "g1_29dof", 1, "cpu_pinned"),
        ("configs/g1_rtx4090_24gb.yaml", "g1_29dof", 1, "cpu_pinned"),
        ("configs/g1_rtx4090_48gb.yaml", "g1_29dof", 2, "cpu_pinned"),
        ("configs/g1_l40s_45gb.yaml", "g1_29dof", 2, "cpu_pinned"),
        ("configs/t800_default.yaml", "engineai_t800_25dof", 2, "cuda"),
    ],
)
def test_check_contract_validates_all_nine_presets_runnable(
    preset: str, expected_robot: str, expected_utd: int, expected_storage: str
) -> None:
    rc, out = _run_script(
        CHECK_CONTRACT,
        "config",
        str(ROOT / preset),
        "--base-config",
        str(ROOT / "configs/base.yaml"),
        "--require-runnable",
    )
    assert rc == 0 and out["ok"] is True and out["check_level"] == "runnable_verified", out
    assert out["details"]["robot"] == expected_robot
    assert out["details"]["updates_per_env_step"] == expected_utd
    assert out["details"]["motion_table_storage"] == expected_storage


def test_check_contract_mjcf_motion_and_mirror_smoke(tmp_path: Path) -> None:
    # Real bundled G1 MJCF passes floor/sole collision bitmask verification.
    g1_xml = ROOT / "src/flashmimic/assets/g1/scene_flashmimic.xml"
    rc_xml, out_xml = _run_script(
        CHECK_CONTRACT, "mjcf", str(g1_xml), "--foot-bodies", "left_ankle_roll_link,right_ankle_roll_link"
    )
    assert rc_xml == 0 and out_xml["ok"] is True, out_xml

    # Clean motion passes; spike motion fails.
    clean_npz = tmp_path / "clean.npz"
    np.savez(clean_npz, joint_pos=np.zeros((20, 29), dtype=np.float32), joint_vel=np.zeros((20, 29), dtype=np.float32))
    rc_m, out_m = _run_script(CHECK_CONTRACT, "motion", str(clean_npz))
    assert rc_m == 0 and out_m["ok"] is True

    bad_npz = tmp_path / "bad.npz"
    q = np.zeros((20, 29), dtype=np.float32)
    q[5, 0] = np.nan
    np.savez(bad_npz, joint_pos=q, joint_vel=np.zeros((20, 29), dtype=np.float32))
    rc_b, out_b = _run_script(CHECK_CONTRACT, "motion", str(bad_npz))
    assert rc_b == 1 and out_b["ok"] is False

    # Mirror involution passes cleanly on a valid mirror spec JSON.
    mirror_p = tmp_path / "mirror.json"
    mirror_p.write_text(json.dumps({"mirror_joint_perm": [1, 0, 2], "mirror_joint_sign": [1, 1, -1]}), encoding="utf-8")
    rc_mir, out_mir = _run_script(CHECK_CONTRACT, "mirror", str(mirror_p))
    assert rc_mir == 0 and out_mir["ok"] is True


def test_check_eval_accepts_valid_and_rejects_contradictory_scope(tmp_path: Path) -> None:
    valid = {
        "schema": "flashmimic.eval-summary.v1",
        "same_frame_aligned": True,
        "rate_unit": "percent",
        "comparison_mode": "single_policy",
        "pd_aligned": True,
        "actuator_alignment": {"profile": "g1_29dof_native_pd", "pd_aligned": True},
        "cohort_scope": {
            "full_corpus_survival": False,
            "common_paired_error": False,
            "evaluated_clips": 1,
            "manifest_total_clips": 2,
            "completed_clips": 1,
        },
        "rows": [
            {
                "variant": "g1_default",
                "protocol": "strict",
                "seed": 42,
                "weight_type": "ema",
                "same_frame_aligned": True,
                "total_clips": 1,
                "passed": 1,
                "failed": 0,
                "unresolved": 0,
                "pass_rate": 100.0,
                "mpjpe_l_mm": 150.0,
                "drift_mm": 90.0,
                "pd_aligned": True,
                "actuator_alignment": {"profile": "g1_29dof_native_pd", "pd_aligned": True},
                "cohort_scope": {
                    "full_corpus_survival": False,
                    "common_paired_error": False,
                    "evaluated_clips": 1,
                    "manifest_total_clips": 2,
                    "completed_clips": 1,
                },
            }
        ],
    }
    ok_p = tmp_path / "valid.json"
    ok_p.write_text(json.dumps(valid), encoding="utf-8")
    rc_ok, out_ok = _run_script(CHECK_EVAL, str(ok_p), "--require-pd-aligned")
    assert rc_ok == 0 and out_ok["ok"] is True

    # Forged full_corpus_survival=True on a 1/2 subset must fail.
    valid["cohort_scope"]["full_corpus_survival"] = True
    valid["rows"][0]["cohort_scope"]["full_corpus_survival"] = True
    bad_p = tmp_path / "forged.json"
    bad_p.write_text(json.dumps(valid), encoding="utf-8")
    rc_bad, out_bad = _run_script(CHECK_EVAL, str(bad_p), "--require-pd-aligned")
    assert rc_bad == 1 and out_bad["ok"] is False
    assert any("subset coverage" in e for e in out_bad["errors"])
