"""0-GPU unit tests for FlashMimic open-source skill scripts, zero-leakage & de-codenaming gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = ROOT / ".agents/skills/flashmimic"
CHECK_CONTRACT = SKILL_DIR / "scripts/check_contract.py"
CHECK_EVAL = SKILL_DIR / "scripts/check_eval.py"


def _run_script(script: Path, *args: str) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads(proc.stdout)
    return proc.returncode, payload


def test_skill_layout_zero_leakage_and_de_codename_gate() -> None:
    """Verify complete layout, 0 internal leaks across all 9 files, and 0 internal codenames in all skill Markdown."""
    expected_files = [
        "SKILL.md",
        "references/preflight.md",
        "references/new-robot.md",
        "references/new-task.md",
        "references/tuning.md",
        "references/evaluation.md",
        "references/negative-results.md",
        "scripts/check_contract.py",
        "scripts/check_eval.py",
    ]
    for rel in expected_files:
        p = SKILL_DIR / rel
        assert p.is_file(), f"Missing required skill file: {rel}"

    # 1. Generic public sanitization checks across ALL 9 skill files (no private identifiers embedded)
    forbidden_leaks = [
        r"/(?:Users|home)/[A-Za-z0-9._-]+/",
        r"/(?:data/hdd|inspire)/",
        r"#[0-9]{3,}\b",
        r"tools/issue[0-9]+",
        r"docs/issues/",
        r"gh[pousr]_[A-Za-z0-9]{20,}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    ]
    leaks: list[tuple[str, str, str]] = []
    for path in sorted(SKILL_DIR.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        text = path.read_text(encoding="utf-8")
        for pat in forbidden_leaks:
            for match in re.finditer(pat, text, flags=re.IGNORECASE):
                leaks.append((str(path.relative_to(SKILL_DIR)), pat, match.group(0)))
    assert leaks == [], f"Sanitization leak(s) detected in .agents/skills/flashmimic/: {leaks}"

    # 2. Generic public doc hygiene patterns (no internal experiment tags or legacy version shims)
    base_forbidden_codenames = [
        r"\bv[0-9]+\b",
        r"\bStage\s*[0-9][A-Z]?\b",
        r"\bPhase\s*[0-9][a-z]?\b",
        r"\bWave-?[0-9]+\b",
        r"\bBatch\s*[0-9]+\b",
        r"#[0-9]{3,}\b",
    ]
    skill_only_forbidden = [
        r"\b[a-z0-9]+_v[0-9]+\b",
    ]
    codename_hits: list[tuple[str, str, str]] = []
    for path in sorted(SKILL_DIR.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        for pat in base_forbidden_codenames + skill_only_forbidden:
            for match in re.finditer(pat, text, flags=re.IGNORECASE):
                codename_hits.append((str(path.relative_to(SKILL_DIR)), pat, match.group(0)))
    assert codename_hits == [], f"Internal codename(s) detected in skill Markdown: {codename_hits}"

    # 3. External de-codename gate across README.md, docs/*.md, configs/*.yaml, and flashmimic-train --help
    public_docs = [
        ROOT / "README.md",
        ROOT / "docs/TRAINING_AND_EVAL.md",
        ROOT / "docs/INSTALLATION.md",
        ROOT / "docs/DEPLOYMENT_G1.md",
    ]
    doc_hits: list[tuple[str, str, str]] = []
    for path in public_docs:
        text = path.read_text(encoding="utf-8")
        for pat in base_forbidden_codenames + skill_only_forbidden:
            for match in re.finditer(pat, text, flags=re.IGNORECASE):
                doc_hits.append((str(path.relative_to(ROOT)), pat, match.group(0)))
    assert doc_hits == [], f"Internal codename(s) detected in public docs: {doc_hits}"

    # Scan configs/*.yaml: zero internal codenames or legacy version tags anywhere in configs.
    cfg_hits: list[tuple[str, str, str]] = []
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for pat in base_forbidden_codenames + skill_only_forbidden:
                for match in re.finditer(pat, line, flags=re.IGNORECASE):
                    cfg_hits.append((f"{path.relative_to(ROOT)}:{lineno}", pat, match.group(0)))
    assert cfg_hits == [], f"Internal codename(s) detected in configs/*.yaml: {cfg_hits}"

    # Scan flashmimic-train --help output
    sys.path.insert(0, str(ROOT / "src"))
    from flashmimic.cli.train import build_parser

    help_text = build_parser().format_help()
    help_hits = [
        (pat, m.group(0))
        for pat in base_forbidden_codenames + skill_only_forbidden
        for m in re.finditer(pat, help_text, flags=re.IGNORECASE)
    ]
    assert help_hits == [], f"Internal codename(s) detected in flashmimic-train --help: {help_hits}"


def test_check_contract_config_aligned_with_runner_and_counterexamples(tmp_path: Path) -> None:
    """Verify check_contract config parity with runner.py and every counterexample."""
    # All 7 semantic repository configs fail closed without fallback/core-index, and pass with --allow-uniform-fallback
    # both standalone (schema) and merged onto configs/base.yaml (--require-runnable)!
    base_yaml = str(ROOT / "configs/base.yaml")
    for rel, expected_robot, expected_utd, expected_storage in (
        ("configs/g1_default.yaml", "g1_29dof", 2, "cuda"),
        ("configs/g1_robust.yaml", "g1_29dof", 2, "cuda"),
        ("configs/g1_terrain.yaml", "g1_29dof", 2, "cuda"),
        ("configs/g1_rtx5090_32gb.yaml", "g1_29dof", 1, "cpu_pinned"),
        ("configs/g1_rtx4090_24gb.yaml", "g1_29dof", 1, "cpu_pinned"),
        ("configs/g1_rtx4090_48gb.yaml", "g1_29dof", 2, "cpu_pinned"),
        ("configs/g1_l40s_45gb.yaml", "g1_29dof", 2, "cpu_pinned"),
        ("configs/t800_default.yaml", "engineai_t800_25dof", 2, "cuda"),
    ):
        rc_fail, out_fail = _run_script(CHECK_CONTRACT, "config", str(ROOT / rel))
        assert rc_fail == 1 and out_fail["ok"] is False
        assert any("source_core_index" in e for e in out_fail["errors"])

        rc_schema, out_schema = _run_script(
            CHECK_CONTRACT, "config", str(ROOT / rel), "--allow-uniform-fallback"
        )
        assert rc_schema == 0 and out_schema["ok"] is True
        assert out_schema["details"]["updates_per_env_step"] == expected_utd
        assert out_schema["details"]["robot"] == expected_robot
        assert out_schema["details"]["motion_table_storage"] == expected_storage

        rc_run, out_run = _run_script(
            CHECK_CONTRACT,
            "config",
            str(ROOT / rel),
            "--base-config",
            base_yaml,
            "--allow-uniform-fallback",
            "--require-runnable",
        )
        assert rc_run == 0 and out_run["ok"] is True and out_run["check_level"] == "runnable_verified"
        assert out_run["details"]["robot"] == expected_robot
        assert out_run["details"]["motion_table_storage"] == expected_storage

    # Valid core index + standalone config
    core_bytes = json.dumps({"eligible": [0, 1, 2], "core": [0, 2]}).encode("utf-8")
    core_file = tmp_path / "core.json"
    core_file.write_bytes(core_bytes)
    core_sha = hashlib.sha256(core_bytes).hexdigest()

    base_cfg = {
        "flashmimic": {
            "robot": "g1_29dof",
            "progress_clock": "updates",
            "total_updates": 1000,
            "updates_per_env_step": 2,
            "future_frame_offsets": [1, 2, 3, 5, 8, 12, 18, 26, 37, 50],
            "fine_local_reward": "dual_ee",
            "sampler": "PrototypeCriticalSampling",
            "source_core_index": str(core_file),
            "source_core_sha256": core_sha,
            "source_schedule_mode": "hard_tail",
        },
        "algo": {
            "num_envs": 1024,
            "batch_size": 2048,
            "replay_buffer_n": 64,
            "learning_starts": 4,
            "updates_per_env_step": 2,
            "updates_per_step": 1,
            "max_iterations": 1000,
            "algo_params": {
                "temp_target_entropy_anneal": {"start": 300, "end": 900, "final_sigma": 0.12}
            },
        },
    }
    good_yaml = tmp_path / "good.yaml"
    good_yaml.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(good_yaml), "--verify-paths")
    assert rc == 0 and out["ok"] is True and out["details"]["core_index_verified"] is True

    # Counterexample 1: missing num_envs or batch_size fails closed.
    null_nb = tmp_path / "null_nb.json"
    null_nb.write_text(json.dumps({"algo": {"max_iterations": 5, "updates_per_step": 1}}), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(null_nb))
    assert rc == 1 and out["ok"] is False and any("num_envs" in e for e in out["errors"])

    null_bs = tmp_path / "null_bs.json"
    null_bs.write_text(json.dumps({"algo": {"num_envs": 64, "max_iterations": 5, "updates_per_step": 1}}), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(null_bs))
    assert rc == 1 and out["ok"] is False and any("batch_size" in e for e in out["errors"])

    # Counterexample 2: env.commands.motion.params.source_schedule_mode without core MUST fail!
    env_mode = yaml.safe_load(yaml.safe_dump(base_cfg))
    env_mode["flashmimic"].pop("sampler")
    env_mode["flashmimic"].pop("source_core_index")
    env_mode["flashmimic"].pop("source_core_sha256")
    env_mode["flashmimic"].pop("source_schedule_mode")
    env_mode["env"] = {"commands": {"motion": {"params": {"source_schedule_mode": "hard_tail"}}}}
    env_mode_p = tmp_path / "env_mode.yaml"
    env_mode_p.write_text(yaml.safe_dump(env_mode), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(env_mode_p), "--verify-paths")
    assert rc == 1 and any("source_core_index" in e for e in out["errors"])

    # Counterexample 3: allow_uniform_fallback: "false" rejected!
    str_fb = yaml.safe_load(yaml.safe_dump(base_cfg))
    str_fb["flashmimic"]["source_core_index"] = None
    str_fb["flashmimic"]["allow_uniform_fallback"] = "false"
    str_fb_p = tmp_path / "str_fb.yaml"
    str_fb_p.write_text(yaml.safe_dump(str_fb), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(str_fb_p))
    assert rc == 1 and any("strict bool" in e for e in out["errors"])

    # Explicit --allow-uniform-fallback passes with warning
    null_core = yaml.safe_load(yaml.safe_dump(base_cfg))
    null_core["flashmimic"]["source_core_index"] = None
    null_yaml = tmp_path / "null_core.yaml"
    null_yaml.write_text(yaml.safe_dump(null_core), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(null_yaml), "--allow-uniform-fallback")
    assert rc == 0 and out["details"]["sampler_fallback"] is True and out["details"]["effective_sampler"] == "Sampling"

    # Counterexample 4: learning_starts=513 > replay_buffer_n=512 rejected!
    bad_ls = yaml.safe_load(yaml.safe_dump(base_cfg))
    bad_ls["algo"]["replay_buffer_n"] = 512
    bad_ls["algo"]["learning_starts"] = 513
    bad_ls_p = tmp_path / "bad_ls.yaml"
    bad_ls_p.write_text(yaml.safe_dump(bad_ls), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(bad_ls_p))
    assert rc == 1 and any("replay_buffer_n" in e for e in out["errors"])

    # Counterexample 5: algo.updates_per_step=3 with outer updates_per_env_step=2 rejected!
    bad_utd = yaml.safe_load(yaml.safe_dump(base_cfg))
    bad_utd["algo"]["updates_per_step"] = 3
    bad_utd_p = tmp_path / "bad_utd.yaml"
    bad_utd_p.write_text(yaml.safe_dump(bad_utd), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(bad_utd_p))
    assert rc == 1 and any("updates_per_step" in e for e in out["errors"])

    # Core index semantic check: duplicate IDs with valid SHA256 rejected on --verify-paths!
    dup_bytes = json.dumps({"eligible": [0, 0, 1], "core": [0]}).encode("utf-8")
    dup_file = tmp_path / "dup_core.json"
    dup_file.write_bytes(dup_bytes)
    dup_cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    dup_cfg["flashmimic"]["source_core_index"] = str(dup_file)
    dup_cfg["flashmimic"]["source_core_sha256"] = hashlib.sha256(dup_bytes).hexdigest()
    dup_p = tmp_path / "dup_cfg.yaml"
    dup_p.write_text(yaml.safe_dump(dup_cfg), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(dup_p), "--verify-paths")
    assert rc == 1 and any("duplicate" in e for e in out["errors"])

    # Unknown robot / unknown sampler / missing entropy final / schedule-level early anneal
    for label, mutate, needle in (
        ("robot", lambda d: d["flashmimic"].__setitem__("robot", "mystery_bot_99dof"), "robot"),
        ("sampler", lambda d: d["flashmimic"].__setitem__("sampler", "MysterySampler"), "sampler"),
        (
            "entropy_final",
            lambda d: d["algo"]["algo_params"].__setitem__(
                "temp_target_entropy_anneal", {"start": 300, "end": 900}
            ),
            "final",
        ),
        (
            "early_entropy",
            lambda d: d["algo"]["algo_params"].__setitem__(
                "temp_target_entropy_anneal", {"start": 50, "end": 450, "final_sigma": 0.12}
            ),
            "Early target entropy",
        ),
    ):
        cand = yaml.safe_load(yaml.safe_dump(base_cfg))
        mutate(cand)
        p_m = tmp_path / f"bad_{label}.yaml"
        p_m.write_text(yaml.safe_dump(cand), encoding="utf-8")
        rc, out = _run_script(CHECK_CONTRACT, "config", str(p_m))
        assert rc == 1 and any(needle.lower() in e.lower() for e in out["errors"]), (label, out)

    # Bad YAML syntax returns structured JSON error (exit 2, no uncaught traceback!)
    broken_yaml = tmp_path / "broken.yaml"
    broken_yaml.write_text("algo: [unterminated\n", encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(broken_yaml))
    assert rc == 2 and out["ok"] is False and len(out["errors"]) >= 1

    # --require-runnable rejects unmerged overlay; YAML date scalar fails cleanly without TypeError.
    rc, out = _run_script(CHECK_CONTRACT, "config", str(good_yaml), "--require-runnable")
    assert rc == 1 and any("training.use_amp" in e for e in out["errors"])

    date_yaml = tmp_path / "date_bad.yaml"
    date_yaml.write_text("algo:\n  num_envs: 2000-10-10\n", encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "config", str(date_yaml))
    assert rc in (1, 2) and out["ok"] is False


def test_check_contract_mjcf_bitmasks_includes_and_real_assets(tmp_path: Path) -> None:
    """Verify MJCF contype/conaffinity bitmask check, nested/cyclic includes, exclude, missing floor & real G1/T800."""
    # Incompatible bitmask: floor 1/1 vs foot 2/2 (ncon=0) must fail.
    bad_mask = tmp_path / "mask_ncon0.xml"
    bad_mask.write_text(
        "<mujoco><worldbody>"
        "<geom name='floor' type='plane' size='0 0 0.05' contype='1' conaffinity='1'/>"
        "<body name='foot'><freejoint/>"
        "<geom name='f0' type='sphere' size='0.05' contype='2' conaffinity='2' priority='1'/>"
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    rc, out = _run_script(CHECK_CONTRACT, "mjcf", str(bad_mask), "--foot-bodies", "foot", "--support-bodies", "foot")
    assert rc == 1 and out["ok"] is False
    assert any("cannot collide" in e.lower() for e in out["errors"])

    # Fixed bitmask (contype=2, conaffinity=1 -> 2&1=0, 1&1=1 -> ncon=1) passes!
    good_mask = tmp_path / "mask_ncon1.xml"
    good_mask.write_text(
        "<mujoco><worldbody>"
        "<geom name='floor' type='plane' size='0 0 0.05' contype='1' conaffinity='1'/>"
        "<body name='foot'><freejoint/>"
        "<geom name='f0' type='sphere' size='0.05' contype='2' conaffinity='1' priority='1'/>"
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    rc, out = _run_script(CHECK_CONTRACT, "mjcf", str(good_mask), "--foot-bodies", "foot", "--support-bodies", "foot")
    assert rc == 0 and out["ok"] is True

    # Explicit <contact><exclude> blocks foot-floor collision -> caught!
    excl_xml = tmp_path / "excluded.xml"
    excl_xml.write_text(
        "<mujoco><worldbody>"
        "<geom name='floor' type='plane' size='0 0 0.05'/>"
        "<body name='foot'><geom name='f0' type='sphere' size='0.05' priority='1'/></body>"
        "</worldbody><contact><exclude body1='world' body2='foot'/></contact></mujoco>",
        encoding="utf-8",
    )
    rc, out = _run_script(CHECK_CONTRACT, "mjcf", str(excl_xml), "--foot-bodies", "foot")
    assert rc == 1 and any("cannot collide" in e.lower() for e in out["errors"])

    # contype=0 conaffinity=0 geom paired explicitly via <contact><pair> collides in MuJoCo.
    zero_pair = tmp_path / "zero_pair.xml"
    zero_pair.write_text(
        "<mujoco><worldbody>"
        "<geom name='floor' type='plane' size='0 0 0.05' contype='1' conaffinity='1'/>"
        "<body name='foot'><freejoint/>"
        "<geom name='f0' type='sphere' size='0.1' contype='0' conaffinity='0' priority='1'/>"
        "</body></worldbody>"
        "<contact><pair geom1='f0' geom2='floor'/></contact></mujoco>",
        encoding="utf-8",
    )
    rc, out = _run_script(CHECK_CONTRACT, "mjcf", str(zero_pair), "--foot-bodies", "foot", "--support-bodies", "foot")
    assert rc == 0 and out["ok"] is True
    assert out["details"]["sole_summary"]["foot"]["floor_colliding_count"] == 1

    # Nested <body><include> works cleanly
    sub_inc = tmp_path / "foot_geoms.xml"
    sub_inc.write_text("<mujoco><geom name='f0' type='sphere' size='0.05' priority='1'/></mujoco>", encoding="utf-8")
    parent_xml = tmp_path / "parent.xml"
    parent_xml.write_text(
        "<mujoco><worldbody>"
        "<geom name='floor' type='plane' size='0 0 0.05'/>"
        "<body name='foot'><include file='foot_geoms.xml'/></body>"
        "</worldbody></mujoco>",
        encoding="utf-8",
    )
    rc, out = _run_script(CHECK_CONTRACT, "mjcf", str(parent_xml), "--foot-bodies", "foot")
    assert rc == 0 and out["details"]["sole_summary"]["foot"]["collision_geom_count"] == 1

    # Cyclic <include> returns structured JSON error (exit 2, no RecursionError!)
    cyc_a = tmp_path / "cyc_a.xml"
    cyc_b = tmp_path / "cyc_b.xml"
    cyc_a.write_text("<mujoco><include file='cyc_b.xml'/></mujoco>", encoding="utf-8")
    cyc_b.write_text("<mujoco><include file='cyc_a.xml'/></mujoco>", encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "mjcf", str(cyc_a), "--foot-bodies", "foot")
    assert rc == 2 and out["ok"] is False and any("Cyclic" in e for e in out["errors"])

    # Missing floor fails closed unless --allow-missing-floor
    no_floor = tmp_path / "no_floor.xml"
    no_floor.write_text(
        "<mujoco><worldbody><body name='foot'><geom name='f0' type='sphere' size='0.05' priority='1'/></body></worldbody></mujoco>",
        encoding="utf-8",
    )
    rc, out = _run_script(CHECK_CONTRACT, "mjcf", str(no_floor), "--foot-bodies", "foot")
    assert rc == 1 and any("not found" in e for e in out["errors"])
    rc, out = _run_script(CHECK_CONTRACT, "mjcf", str(no_floor), "--foot-bodies", "foot", "--allow-missing-floor")
    assert rc == 0 and out["details"]["floor_verified"] is False

    # Real G1 scene & visual-only shoulder counterexample + real T800
    g1_scene = ROOT / "src/flashmimic/assets/g1/scene_flashmimic.xml"
    t800_xml = ROOT / "src/flashmimic/assets/t800/t800_sonic.xml"
    rc, out = _run_script(
        CHECK_CONTRACT,
        "mjcf",
        str(g1_scene),
        "--foot-bodies",
        "left_ankle_roll_link,right_ankle_roll_link",
        "--support-bodies",
        "pelvis,left_ankle_roll_link,torso_link",
    )
    assert rc == 0 and out["details"]["sole_summary"]["left_ankle_roll_link"]["collision_geom_count"] == 11
    assert out["details"]["sole_summary"]["left_ankle_roll_link"]["geom_types"] == {"sphere": 4, "capsule": 7}

    rc, out = _run_script(
        CHECK_CONTRACT, "mjcf", str(g1_scene), "--foot-bodies", "left_ankle_roll_link", "--support-bodies", "left_shoulder_roll_link"
    )
    assert rc == 1 and any("visual-only" in e for e in out["errors"])

    rc, out = _run_script(
        CHECK_CONTRACT, "mjcf", str(t800_xml), "--foot-bodies", "LINK_FOOT_L,LINK_FOOT_R", "--support-bodies", "LINK_BASE,LINK_FOOT_L"
    )
    assert rc == 0 and out["details"]["sole_summary"]["LINK_FOOT_L"]["collision_geom_count"] == 3


def test_check_contract_motion_and_mirror_counterexamples(tmp_path: Path) -> None:
    """Verify motion missing-vel/qvel checks and mirror duplicate-index/NaN/unbounded checks."""
    # Motion: missing velocity key fails closed unless --allow-missing-vel
    no_vel = tmp_path / "no_vel.npz"
    np.savez(no_vel, dof_pos=np.zeros((10, 6), np.float32))
    rc, out = _run_script(CHECK_CONTRACT, "motion", str(no_vel))
    assert rc == 1 and any("velocity" in e for e in out["errors"])
    rc, out = _run_script(CHECK_CONTRACT, "motion", str(no_vel), "--allow-missing-vel")
    assert rc == 0 and len(out["warnings"]) >= 1

    # Motion: qvel splits 6-DoF floating base from joint rad/s (base linear 150 m/s does NOT trigger joint rad/s fail!)
    qvel_npz = tmp_path / "qvel.npz"
    qvel_arr = np.zeros((10, 12), np.float32)
    qvel_arr[2, 0] = 150.0  # floating-base linear velocity (m/s), NOT a joint rad/s spike
    qvel_arr[:, 6:] = 5.0
    np.savez(qvel_npz, qvel=qvel_arr)
    rc, out = _run_script(CHECK_CONTRACT, "motion", str(qvel_npz))
    assert rc == 0 and any("floating-base" in w for w in out["warnings"])
    assert out["details"]["velocity_stats"]["floating_base_stats"]["base_lin_vel_max_abs_mps"] == 150.0
    assert out["details"]["velocity_stats"]["max_abs"] == 5.0

    # All velocity keys are checked (clean dof_vels + spiked joint_vel -> caught).
    multi_vel = tmp_path / "multi_vel.npz"
    np.savez(multi_vel, dof_vels=np.ones((4, 4), np.float32), joint_vel=np.full((4, 4), 250.0, np.float32))
    rc, out = _run_script(CHECK_CONTRACT, "motion", str(multi_vel))
    assert rc == 1 and "joint_vel" in out["details"]["all_velocity_stats"]

    # Symmetric joint limits (empty expected asym set) must still reject invalid/duplicate/NaN bounds.
    sym_dup = tmp_path / "sym_dup.json"
    sym_dup.write_text(
        json.dumps(
            {
                "mirror_joint_perm": [0, 1],
                "mirror_joint_sign": [-1, -1],
                "joint_limits": [[-1, 1], [-1, 1]],
                "symmetric_joint_bounds": [[0, 1, 0], [0, 1, 0]],
            }
        ),
        encoding="utf-8",
    )
    rc, out = _run_script(CHECK_CONTRACT, "mirror", str(sym_dup))
    assert rc == 1 and out["details"]["asymmetric_bounds_verified"] is False

    sym_nan = tmp_path / "sym_nan.yaml"
    sym_nan.write_text(
        "mirror_joint_perm: [0, 1]\nmirror_joint_sign: [-1, -1]\n"
        "joint_limits: [[-1, 1], [-1, 1]]\nsymmetric_joint_bounds: [[0, .nan, 1]]\n",
        encoding="utf-8",
    )
    rc, out = _run_script(CHECK_CONTRACT, "mirror", str(sym_nan))
    assert rc == 1 and out["details"]["asymmetric_bounds_verified"] is False

    # Duplicate index 0 / missing joint 1 must fail.
    dup_mirror = {
        "mirror_joint_perm": [0, 1],
        "mirror_joint_sign": [-1, -1],
        "joint_limits": [[-3, 1], [-2, 1]],
        "symmetric_joint_bounds": [[0, -1, 1], [0, -1, 1]],
    }
    dup_m_p = tmp_path / "dup_mirror.json"
    dup_m_p.write_text(json.dumps(dup_mirror), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "mirror", str(dup_m_p))
    assert rc == 1 and any("duplicate" in e.lower() or "missing" in e.lower() for e in out["errors"])

    # NaN joint limit must fail.
    nan_m_p = tmp_path / "nan_mirror.json"
    nan_m_p.write_text(
        '{"mirror_joint_perm":[0,1],"mirror_joint_sign":[-1,-1],"joint_limits":[[-3,1],[NaN,1]]}',
        encoding="utf-8",
    )
    rc, out = _run_script(CHECK_CONTRACT, "mirror", str(nan_m_p))
    assert rc == 1 and any("finite" in e.lower() for e in out["errors"])

    # Mirror omitted joint_limits: marks asymmetric_bounds_verified=False!
    no_lim_p = tmp_path / "no_lim.json"
    no_lim_p.write_text(json.dumps({"mirror_joint_perm": [1, 0], "mirror_joint_sign": [1, 1]}), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "mirror", str(no_lim_p))
    assert rc == 0 and out["details"]["asymmetric_bounds_verified"] is False and len(out["warnings"]) >= 1

    # Valid asymmetric midline joint passes with asymmetric_bounds_verified=True
    ok_asym = {
        "mirror_joint_perm": [1, 0, 2],
        "mirror_joint_sign": [1, 1, -1],
        "joint_limits": [[-2.0, 2.0], [-2.0, 2.0], [-4.381, 1.2392]],
        "symmetric_joint_bounds": [[2, -1.2392, 1.2392]],
    }
    ok_p = tmp_path / "ok_asym.json"
    ok_p.write_text(json.dumps(ok_asym), encoding="utf-8")
    rc, out = _run_script(CHECK_CONTRACT, "mirror", str(ok_p))
    assert rc == 0 and out["details"]["asymmetric_bounds_verified"] is True


def test_check_eval_anti_splicing_and_integrity_counterexamples(tmp_path: Path) -> None:
    """Verify check_eval blocks mixed-unit/EMA-as-SWA JSON, missing counts, empty alignment, and splicing."""
    # Mixed 0.9/90 units and EMA-only rows claiming SWA headline 100% must fail.
    mixed_bad = {
        "same_frame_aligned": True,
        "pd_aligned": True,
        "rows": [
            {"seed": 1, "weight_type": "ema", "unresolved": 0, "passed": 9, "failed": 1, "total_clips": 10, "pass_rate": 0.9},
            {"seed": 2, "weight_type": "ema", "unresolved": 0, "passed": 9, "failed": 1, "total_clips": 10, "pass_rate": 90},
        ],
        "headline": {"weight_type": "swa", "pass_rate": 100},
    }
    mixed_p = tmp_path / "mixed_bad.json"
    mixed_p.write_text(json.dumps(mixed_bad), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(mixed_p), "--require-pd-aligned")
    assert rc == 1 and out["ok"] is False
    assert any("unit" in e.lower() or "inconsistent" in e.lower() for e in out["errors"])
    assert any("no matching source rows" in e.lower() or "swa" in e.lower() for e in out["errors"])

    # --allow-unresolved with missing total_clips/passed/failed must fail.
    missing_cnt = {
        "same_frame_aligned": True,
        "pd_aligned": True,
        "rows": [{"seed": 1, "weight_type": "ema", "unresolved": 1, "pass_rate": 1}],
    }
    mc_p = tmp_path / "missing_cnt.json"
    mc_p.write_text(json.dumps(missing_cnt), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(mc_p), "--allow-unresolved")
    assert rc == 1 and any("total_clips" in e for e in out["errors"])

    # Empty actuator_alignment={} and nested false under top-level true must fail.
    empty_align = {
        "same_frame_aligned": True,
        "actuator_alignment": {},
        "rows": [{"seed": 1, "weight_type": "ema", "total_clips": 10, "passed": 9, "failed": 1, "unresolved": 0, "pass_rate": 90.0}],
    }
    ea_p = tmp_path / "empty_align.json"
    ea_p.write_text(json.dumps(empty_align), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(ea_p))
    assert rc == 1 and any("empty object" in e for e in out["errors"])

    masked_false = {
        "same_frame_aligned": True,
        "pd_aligned": True,
        "actuator_alignment": {"pd_aligned": False},
        "rows": [{"seed": 1, "weight_type": "ema", "total_clips": 10, "passed": 9, "failed": 1, "unresolved": 0, "pass_rate": 90.0}],
    }
    mf_p = tmp_path / "masked_false.json"
    mf_p.write_text(json.dumps(masked_false), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(mf_p), "--require-pd-aligned")
    assert rc == 1 and any("conflicting pd_aligned" in e for e in out["errors"])

    # Valid coherent multi-variant ranking report passes with exact recomputed means
    good = {
        "same_frame_aligned": True,
        "pd_aligned": True,
        "comparison_mode": "ranking",
        "actuator_alignment": {"profile": "g1_pd_aligned", "pd_aligned": True},
        "cohort_scope": {
            "full_corpus_survival": True,
            "common_paired_error": True,
            "evaluated_clips": 1000,
            "manifest_total_clips": 1000,
        },
        "rows": [
            {
                "variant": "FlashMimic", "protocol": "strict", "seed": 42, "weight_type": "ema",
                "total_clips": 1000, "passed": 965, "failed": 35, "unresolved": 0,
                "pass_rate": 96.5, "mpjpe_l_mm": 9.60, "drift_mm": 60.1,
            },
            {
                "variant": "FlashMimic", "protocol": "strict", "seed": 43, "weight_type": "ema",
                "total_clips": 1000, "passed": 966, "failed": 34, "unresolved": 0,
                "pass_rate": 96.6, "mpjpe_l_mm": 9.62, "drift_mm": 60.3,
            },
            {
                "variant": "FlashMimic", "protocol": "strict", "seed": 42, "weight_type": "swa",
                "total_clips": 1000, "passed": 964, "failed": 36, "unresolved": 0,
                "pass_rate": 96.4, "mpjpe_l_mm": 9.67, "drift_mm": 61.1,
            },
            {
                "variant": "PartyMimic", "protocol": "strict", "seed": 42, "weight_type": "ema",
                "total_clips": 1000, "passed": 963, "failed": 37, "unresolved": 0,
                "pass_rate": 96.3, "mpjpe_l_mm": 10.38, "drift_mm": 116.9,
            },
        ],
        "summary": [
            {
                "variant": "FlashMimic",
                "protocol": "strict",
                "weight_type": "ema",
                "pass_rate": 96.55,
                "mpjpe_l_mm": 9.61,
                "metric_sources": {"pass_rate": "ema", "mpjpe_l_mm": "ema"},
            }
        ],
    }
    good_p = tmp_path / "good.json"
    good_p.write_text(json.dumps(good), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(good_p), "--require-pd-aligned")
    assert rc == 0 and out["ok"] is True
    assert out["groups"][0]["metrics"]["pass_rate"]["mean"] == 96.55

    # Headline with wrong numeric value (e.g. forged 99.0 instead of 96.55) MUST fail!
    forged = json.loads(json.dumps(good))
    forged["summary"][0]["pass_rate"] = 99.0
    forged_p = tmp_path / "forged.json"
    forged_p.write_text(json.dumps(forged), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(forged_p))
    assert rc == 1 and any("disagrees with recomputed" in e for e in out["errors"])

    # Cross-weight EMA/SWA splicing in metric_sources MUST fail!
    spliced = json.loads(json.dumps(good))
    spliced["summary"][0]["metric_sources"]["mpjpe_l_mm"] = "swa"
    spliced_p = tmp_path / "spliced.json"
    spliced_p.write_text(json.dumps(spliced), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(spliced_p))
    assert rc == 1 and any("cherry-picking" in e for e in out["errors"])

    # Omitted pass_rate on 0/10 seed must recompute mean=45 and reject headline=90.
    omit_low = {
        "same_frame_aligned": True,
        "pd_aligned": True,
        "rows": [
            {"seed": 1, "weight_type": "ema", "passed": 9, "failed": 1, "unresolved": 0, "total_clips": 10, "pass_rate": 90},
            {"seed": 2, "weight_type": "ema", "passed": 0, "failed": 10, "unresolved": 0, "total_clips": 10},
        ],
        "headline": {"weight_type": "ema", "pass_rate": 90},
    }
    ol_p = tmp_path / "omit_low.json"
    ol_p.write_text(json.dumps(omit_low), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(ol_p), "--require-pd-aligned")
    assert rc == 1 and out["groups"][0]["metrics"]["pass_rate"]["mean"] == 45.0
    assert any("disagrees with recomputed" in e for e in out["errors"])

    # Top actuator_alignment.pd_aligned=false masked by row string + top pd_aligned=true must fail.
    top_masked = {
        "same_frame_aligned": True,
        "pd_aligned": True,
        "actuator_alignment": {"profile": "x", "pd_aligned": False},
        "rows": [
            {"seed": 1, "weight_type": "ema", "actuator_alignment": "x", "passed": 9, "failed": 1, "unresolved": 0, "total_clips": 10, "pass_rate": 90}
        ],
    }
    tm_p = tmp_path / "top_masked.json"
    tm_p.write_text(json.dumps(top_masked), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(tm_p), "--require-pd-aligned")
    assert rc == 1 and any("conflicting pd_aligned" in e for e in out["errors"])

    # Nested headline.metrics.pass_rate=100 forgery must fail.
    nested_forge = {
        "same_frame_aligned": True,
        "pd_aligned": True,
        "rows": [
            {"seed": 1, "weight_type": "ema", "passed": 9, "failed": 1, "unresolved": 0, "total_clips": 10, "pass_rate": 90}
        ],
        "headline": {"weight_type": "ema", "metrics": {"pass_rate": 100}},
    }
    nf_p = tmp_path / "nested_forge.json"
    nf_p.write_text(json.dumps(nested_forge), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(nf_p), "--require-pd-aligned")
    assert rc == 1 and any("disagrees with recomputed" in e for e in out["errors"])

    # Nested summary stat checks on [9/10, 0/10] rows (min=0, max=90, std=63.63961, n_seeds=2, seeds=[1,2]):
    r3_rows = [
        {"seed": 1, "weight_type": "ema", "passed": 9, "failed": 1, "unresolved": 0, "total_clips": 10, "pass_rate": 90},
        {"seed": 2, "weight_type": "ema", "passed": 0, "failed": 10, "unresolved": 0, "total_clips": 10},
    ]
    # 1. Forged nested min/max/std with true mean=45 MUST fail!
    forged_stats = {
        "same_frame_aligned": True,
        "pd_aligned": True,
        "rows": r3_rows,
        "headline": {"weight_type": "ema", "metrics": {"pass_rate": {"mean": 45, "min": 45, "max": 45, "std": 0}}},
    }
    fs_p = tmp_path / "forged_stats.json"
    fs_p.write_text(json.dumps(forged_stats), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(fs_p), "--require-pd-aligned")
    assert rc == 1
    assert any(".min=" in e for e in out["errors"])
    assert any(".max=" in e for e in out["errors"])
    assert any(".std=" in e for e in out["errors"])

    # 2. Forged n_seeds=50 and seeds=[999] MUST fail!
    forged_seeds = {
        "same_frame_aligned": True,
        "pd_aligned": True,
        "rows": r3_rows,
        "headline": {"weight_type": "ema", "n_seeds": 50, "seeds": [999], "pass_rate": 45},
    }
    fseed_p = tmp_path / "forged_seeds.json"
    fseed_p.write_text(json.dumps(forged_seeds), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(fseed_p), "--require-pd-aligned")
    assert rc == 1
    assert any("n_seeds" in e for e in out["errors"])
    assert any("seeds" in e for e in out["errors"])

    # 3. Conflicting metric_sources={'pass_rate': 'ema'} AND weight_types_used=['swa'] (no 'or' short-circuit!) MUST fail!
    forged_src = {
        "same_frame_aligned": True,
        "pd_aligned": True,
        "rows": r3_rows,
        "headline": {
            "weight_type": "ema",
            "metric_sources": {"pass_rate": "ema"},
            "weight_types_used": ["swa"],
            "pass_rate": 45,
        },
    }
    fsrc_p = tmp_path / "forged_src.json"
    fsrc_p.write_text(json.dumps(forged_src), encoding="utf-8")
    rc, out = _run_script(CHECK_EVAL, str(fsrc_p), "--require-pd-aligned")
    assert rc == 1 and any("weight_types_used" in e for e in out["errors"])
