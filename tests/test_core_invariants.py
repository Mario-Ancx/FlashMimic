"""Core evaluator, SIR-PER, friction priority, deployment safety, and SWA invariant tests."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from export_onnx import (  # noqa: E402
    _build_deploy_yaml,
    _export_onnx_static,
    _verify_onnx_parity,
)
from flashmimic_contract import (  # noqa: E402
    ACTOR_OBS_DIM,
    ActionDecoderConfig,
    FBM1_HEADER_STRUCT,
    FBM1_MAGIC,
    FBM1_RECORD_FLOATS,
    FBM1_VERSION,
    FlashMimicActionDecoder,
    G1_HW_TORQUE_LIMIT_SDK,
    SONIC_ACTION_DIM,
    SONIC_DEFAULT_JOINT_POS_SDK,
    SONIC_JOINT_LIMIT_HIGH_SDK,
    SONIC_JOINT_LIMIT_LOW_SDK,
    SUPERMIMIC_GOAL_DIM,
    read_motion_pack_bin,
    write_motion_pack_bin,
)
from flashmimic.algorithms.actors import build_resrms_actor  # noqa: E402
from flashmimic.algorithms.c51_per import gumbel_topk_resample  # noqa: E402
from flashmimic.algorithms.checkpoint import load_actor_checkpoint  # noqa: E402
from flashmimic.config import load_config  # noqa: E402
from flashmimic.engine.runner import build_swa_actor_state  # noqa: E402
from flashmimic.evaluation.evaluator import evaluate_policy, run_evaluation_rollout  # noqa: E402
from flashmimic.evaluation.gmt_metrics import ANKLES, BODY_NAMES, PELVIS  # noqa: E402
from flashmimic.evaluation.protocols import (  # noqa: E402
    STRICT_TERMINATION_NAMES,
    configure_strict,
    materialize_friction_scene,
    strict_failure_terms,
)



# ---------------------------------------------------------------------------
# Fix 1: Public Evaluator (post-step alignment, unresolved clips, strict, macro/micro)
# ---------------------------------------------------------------------------

def _yaw_quat(angle_rad: float) -> torch.Tensor:
    return torch.tensor(
        [math.cos(0.5 * angle_rad), 0.0, 0.0, math.sin(0.5 * angle_rad)],
        dtype=torch.float32,
    )


class _SyntheticEvalEnv:
    """Deterministic post-step aligned synthetic env matching UniLab step ordering."""

    def __init__(
        self,
        ref_pos_seq: list[torch.Tensor],
        ref_quat_seq: list[torch.Tensor],
        sim_pos_seq: list[torch.Tensor],
        sim_quat_seq: list[torch.Tensor],
    ) -> None:
        self.device = torch.device("cpu")
        self.num_envs = len(ref_pos_seq)
        self._clip_lengths = np.asarray([p.shape[0] for p in ref_pos_seq], dtype=np.int64)
        self._clip_offsets = np.zeros(self.num_envs, dtype=np.int64)
        for i in range(1, self.num_envs):
            self._clip_offsets[i] = self._clip_offsets[i - 1] + self._clip_lengths[i - 1]

        self._ref_pos_table = torch.cat(ref_pos_seq, dim=0)
        self._ref_quat_table = torch.cat(ref_quat_seq, dim=0)
        self._sim_pos_table = torch.cat(sim_pos_seq, dim=0)
        self._sim_quat_table = torch.cat(sim_quat_seq, dim=0)
        self._autoreset = True
        self._step_idx = torch.zeros(self.num_envs, dtype=torch.int64)

        self.command = SimpleNamespace(
            cfg=SimpleNamespace(body_names=BODY_NAMES),
            anchor_body_idx=PELVIS,
            motion=SimpleNamespace(clip_lengths=self._clip_lengths),
            time_steps=torch.as_tensor(self._clip_offsets, dtype=torch.int64).clone(),
            body_pos_w=torch.zeros((self.num_envs, len(BODY_NAMES), 3), dtype=torch.float32),
            body_quat_w=torch.zeros((self.num_envs, len(BODY_NAMES), 4), dtype=torch.float32),
            robot_body_pos_w=torch.zeros((self.num_envs, len(BODY_NAMES), 3), dtype=torch.float32),
            robot_body_quat_w=torch.zeros((self.num_envs, len(BODY_NAMES), 4), dtype=torch.float32),
            joint_pos=torch.zeros((self.num_envs, 29), dtype=torch.float32),
            robot_joint_pos=torch.zeros((self.num_envs, 29), dtype=torch.float32),
        )
        self.state = None

    def set_autoreset(self, enabled: bool) -> None:
        self._autoreset = bool(enabled)

    def init_state(self) -> None:
        self._sync_command()
        self.state = SimpleNamespace(
            obs={"obs": torch.zeros((self.num_envs, 16), dtype=torch.float32)},
            reward=torch.ones(self.num_envs, dtype=torch.float32),
            terminated=torch.zeros(self.num_envs, dtype=torch.bool),
            truncated=torch.zeros(self.num_envs, dtype=torch.bool),
        )

    def seed(self, seed: int) -> None:
        del seed

    def _sync_command(self) -> None:
        offsets = torch.as_tensor(self._clip_offsets, dtype=torch.int64)
        ends = offsets + torch.as_tensor(self._clip_lengths, dtype=torch.int64) - 1
        idx = torch.minimum(offsets + self._step_idx, ends)
        self.command.time_steps = idx.clone()
        self.command.body_pos_w = self._ref_pos_table[idx].clone()
        self.command.body_quat_w = self._ref_quat_table[idx].clone()
        self.command.robot_body_pos_w = self._sim_pos_table[idx].clone()
        self.command.robot_body_quat_w = self._sim_quat_table[idx].clone()

    def reset(self, *, seed: int | None = None, env_ids: torch.Tensor | None = None) -> None:
        del seed
        if env_ids is None:
            self._step_idx.zero_()
        else:
            self._step_idx[env_ids] = 0
        self._sync_command()
        if self.state is None:
            self.init_state()

    def step(self, action: torch.Tensor):
        del action
        lengths = torch.as_tensor(self._clip_lengths, dtype=torch.int64)
        # Match UniLab order: motion_clip_end checks pre-advance time_steps >= clip_end,
        # then command advances active lanes to start + k.
        at_end_pre = self._step_idx >= (lengths - 1)
        self._step_idx = torch.where(at_end_pre, self._step_idx, self._step_idx + 1)
        self._sync_command()
        self.state = SimpleNamespace(
            obs={"obs": torch.zeros((self.num_envs, 16), dtype=torch.float32)},
            reward=torch.ones(self.num_envs, dtype=torch.float32),
            terminated=torch.zeros(self.num_envs, dtype=torch.bool),
            truncated=at_end_pre,
        )
        return self.state


def _make_base_clip(length: int, *, root_z: float = 0.80, vx: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.zeros((length, len(BODY_NAMES), 3), dtype=torch.float32)
    quat = torch.zeros((length, len(BODY_NAMES), 4), dtype=torch.float32)
    quat[..., 0] = 1.0
    # Spread bodies cleanly around pelvis height.
    for b in range(len(BODY_NAMES)):
        pos[:, b, 2] = root_z
    pos[:, ANKLES[0], 1] = 0.10
    pos[:, ANKLES[1], 1] = -0.10
    pos[:, ANKLES[0], 2] = 0.05
    pos[:, ANKLES[1], 2] = 0.05
    if vx != 0.0:
        t = torch.arange(length, dtype=torch.float32) * 0.02
        pos[:, :, 0] += (vx * t)[:, None]
    return pos, quat


def test_evaluator_four_synthetic_clips_alignment_strict_macro_micro_and_unresolved(tmp_path: Path) -> None:
    # Clip 0 (L=10): pure yaw 0.5 rad on pelvis at frame 3 -> fails strict anchor_ori (0.5^2=0.25>0.2), passes unified.
    r0_p, r0_q = _make_base_clip(10)
    s0_p, s0_q = r0_p.clone(), r0_q.clone()
    q_yaw = _yaw_quat(0.5)
    s0_q[3:, PELVIS] = q_yaw
    # Rotate non-pelvis body offsets by the same yaw so only pure yaw error exists.
    c, si = math.cos(0.5), math.sin(0.5)
    local0 = r0_p[3:] - r0_p[3:, PELVIS : PELVIS + 1]
    s0_p[3:, :, 0] = r0_p[3:, PELVIS : PELVIS + 1, 0] + c * local0[..., 0] - si * local0[..., 1]
    s0_p[3:, :, 1] = r0_p[3:, PELVIS : PELVIS + 1, 1] + si * local0[..., 0] + c * local0[..., 1]

    # Clip 1 (L=10): single foot shifted +0.21 m in X at frame 4 -> fails strict foot_pos_xyz (>0.20 m), passes unified.
    r1_p, r1_q = _make_base_clip(10)
    s1_p, s1_q = r1_p.clone(), r1_q.clone()
    s1_p[4, ANKLES[0], 0] += 0.21

    # Clip 2 (L=20): constant velocity 1.0 m/s with exact zero error (sim(k) == ref(k)) -> must give 0.0 mm error!
    r2_p, r2_q = _make_base_clip(20, vx=1.0)
    s2_p, s2_q = r2_p.clone(), r2_q.clone()

    # Clip 3 (L=8): perfect tracking through k=6, then pelvis drops 0.30 m on the LAST frame k=7 -> fails both!
    r3_p, r3_q = _make_base_clip(8)
    s3_p, s3_q = r3_p.clone(), r3_q.clone()
    s3_p[7, PELVIS, 2] -= 0.30

    env = _SyntheticEvalEnv([r0_p, r1_p, r2_p, r3_p], [r0_q, r1_q, r2_q, r3_q], [s0_p, s1_p, s2_p, s3_p], [s0_q, s1_q, s2_q, s3_q])

    def policy_fn(obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros((obs.shape[0], 29), dtype=torch.float32)

    out_full = tmp_path / "strict_full"
    summary = run_evaluation_rollout(
        env=env,
        command=env.command,
        policy_fn=policy_fn,
        protocol="strict",
        selected_indices=[0, 1, 2, 3],
        motion_clip_indices=[0, 1, 2, 3],
        clip_names=["pure_yaw_0p5", "foot_0p21", "const_vel_1ms", "last_frame_fail"],
        output_dir=out_full,
        seed=7,
        max_steps=None,
    )

    assert summary["formal_complete"] is True
    disk_summary = json.loads((out_full / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary == summary
    assert summary["unresolved_count"] == 0
    assert summary["resolved_count"] == 4
    # Unified passes Clips 0, 1, 2 (3/4 = 75%); Strict Native passes only Clip 2 (1/4 = 25%).
    assert summary["unified_success_count"] == 3
    assert summary["unified_success_pct"] == 75.0
    assert summary["native_success_count"] == 1
    assert summary["native_success_pct"] == 25.0
    assert summary["protocol_metadata"]["protocol"] == "strict"
    assert summary["protocol_metadata"]["obs_noise_enabled"] is False
    assert summary["protocol_metadata"]["sliding_friction"] == 1.0
    assert summary["protocol_metadata"]["active_terminations"] == list(STRICT_TERMINATION_NAMES)
    assert "gmt_metrics_macro" in summary and "gmt_metrics_micro" in summary
    # Clip 2 has 19 zero-error frames while Clip 3 has 7 frames -> frame-weighted micro < unweighted macro!
    assert summary["gmt_metrics_micro"]["mpjpe_g_mm"] < summary["gmt_metrics_macro"]["mpjpe_g_mm"]

    with (out_full / "per_clip.csv").open("r", encoding="utf-8") as stream:
        rows = {row["name"]: row for row in csv.DictReader(stream)}

    # Clip 0: pure yaw 0.5 rad
    assert int(rows["pure_yaw_0p5"]["unified_success"]) == 1
    assert int(rows["pure_yaw_0p5"]["native_success"]) == 0
    assert int(rows["pure_yaw_0p5"]["failed_strict"]) == 1
    assert int(rows["pure_yaw_0p5"]["native_fail_frame"]) == 3
    # Clip 1: single foot 0.21 m
    assert int(rows["foot_0p21"]["unified_success"]) == 1
    assert int(rows["foot_0p21"]["native_success"]) == 0
    assert int(rows["foot_0p21"]["failed_strict"]) == 1
    assert int(rows["foot_0p21"]["native_fail_frame"]) == 4
    # Clip 2: constant velocity 1 m/s zero-error -> exact 0.0 mm same-frame alignment (old 20ms lag gave 20 mm!)
    assert int(rows["const_vel_1ms"]["unified_success"]) == 1
    assert int(rows["const_vel_1ms"]["native_success"]) == 1
    assert float(rows["const_vel_1ms"]["mpjpe_g_mm"]) < 1e-6
    assert float(rows["const_vel_1ms"]["mpjpe_l_mm"]) < 1e-6
    assert float(rows["const_vel_1ms"]["evel_mm_per_frame"]) < 1e-6
    # Clip 3: last-frame fail at k=7
    assert int(rows["last_frame_fail"]["unified_success"]) == 0
    assert int(rows["last_frame_fail"]["native_success"]) == 0
    assert int(rows["last_frame_fail"]["failed_unified"]) == 1
    assert int(rows["last_frame_fail"]["fail_frame"]) == 7

    # Nat ⊆ Uni invariant on every clip
    for row in rows.values():
        assert int(row["native_success"]) <= int(row["unified_success"])

    # Truncated prefix run (max_steps=4): none of the 4 clips reach clip end or fail unified -> all unresolved!
    out_prefix = tmp_path / "strict_prefix"
    prefix_summary = run_evaluation_rollout(
        env=env,
        command=env.command,
        policy_fn=policy_fn,
        protocol="strict",
        selected_indices=[0, 1, 2, 3],
        motion_clip_indices=[0, 1, 2, 3],
        clip_names=["pure_yaw_0p5", "foot_0p21", "const_vel_1ms", "last_frame_fail"],
        output_dir=out_prefix,
        seed=7,
        max_steps=4,
    )
    assert prefix_summary["formal_complete"] is False
    assert prefix_summary["unresolved_count"] == 4
    assert "unified_success_pct" not in prefix_summary
    assert "native_success_pct" not in prefix_summary
    assert prefix_summary["prefix_debug_stats"]["unresolved_count"] == 4
    assert prefix_summary["prefix_debug_stats"]["completed_unified_count"] == 0
    with (out_prefix / "per_clip.csv").open("r", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            assert int(row["unresolved"]) == 1
            assert int(row["unified_success"]) == 0
            assert int(row["native_success"]) == 0

    # Refusal of max_steps <= 0
    for bad_steps in (0, -1, False):
        with pytest.raises(ValueError, match="max_steps"):
            run_evaluation_rollout(
                env=env,
                command=env.command,
                policy_fn=policy_fn,
                protocol="strict",
                selected_indices=[0],
                motion_clip_indices=[0],
                clip_names=["c0"],
                output_dir=tmp_path / "bad_steps",
                max_steps=bad_steps,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_steps"):
            evaluate_policy(
                checkpoint_path=tmp_path / "missing.pt",
                manifest_path=tmp_path / "missing.json",
                output_dir=tmp_path / "bad_eval",
                max_steps=bad_steps,  # type: ignore[arg-type]
            )


def test_evaluator_low_root_nat_subset_uni_and_configure_strict(tmp_path: Path) -> None:
    # Low-pelvis adaptive regime: ref_root_z = 0.40 < 0.50 -> strict adaptive height limit is 0.75 m
    # while unified limit is 0.25 m. At |Δz| = 0.30 m, strict alone passes (0.30 <= 0.75) but
    # unified fails (0.30 > 0.25); failed_native = failed_strict | failed_unified enforces Nat ⊆ Uni!
    ref_p, ref_q = _make_base_clip(6, root_z=0.40)
    sim_p, sim_q = ref_p.clone(), ref_q.clone()
    sim_p[3, PELVIS, 2] -= 0.30  # 0.25 < 0.30 <= 0.75

    terms = strict_failure_terms(
        sim_p[3:4],
        torch.eye(3).expand(1, len(BODY_NAMES), 3, 3),
        ref_p[3:4],
        torch.eye(3).expand(1, len(BODY_NAMES), 3, 3),
    )
    assert bool(terms["anchor_pos"].item()) is False  # 0.30 <= 0.75 adaptive low-root limit

    env = _SyntheticEvalEnv([ref_p], [ref_q], [sim_p], [sim_q])
    summary = run_evaluation_rollout(
        env=env,
        command=env.command,
        policy_fn=lambda obs: torch.zeros((obs.shape[0], 29), dtype=torch.float32),
        protocol="strict",
        selected_indices=[0],
        motion_clip_indices=[0],
        clip_names=["low_root_fall"],
        output_dir=tmp_path / "low_root",
    )
    assert summary["formal_complete"] is True
    disk_summary = json.loads((tmp_path / "low_root" / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary == summary
    assert summary["unified_success_count"] == 0
    assert summary["native_success_count"] == 0  # Nat ⊆ Uni preserved even in adaptive 0.75m regime!

    # Verify configure_strict strips all noise, DR, reset perturbations, and action latency.
    cfg = OmegaConf.create(load_config("configs/g1_default.yaml"))
    record = configure_strict(cfg)
    assert record["obs_noise_enabled"] is False
    assert record["sliding_friction"] == 1.0
    assert cfg.env.observations.actor.enable_corruption is False
    for term in cfg.env.observations.actor.terms.values():
        assert term.noise is None
        assert term.delay_max_lag == 0
    assert cfg.env.actions.joint_pos.simulate_action_latency is False
    for rng_pair in cfg.env.commands.motion.params.pose_range.values():
        assert list(rng_pair) == [0.0, 0.0]
    for rng_pair in cfg.env.commands.motion.params.velocity_range.values():
        assert list(rng_pair) == [0.0, 0.0]
    assert list(cfg.env.commands.motion.params.joint_position_range) == [0.0, 0.0]
    assert all(v is None for v in cfg.env.events.values())
    assert set(cfg.env.terminations.keys()) == set(STRICT_TERMINATION_NAMES)


# ---------------------------------------------------------------------------
# Fix 2: SIR-PER alpha exponent continuity & monotonicity (no priority inversion)
# ---------------------------------------------------------------------------

def test_sir_per_alpha_exponent_continuity_and_no_priority_inversion() -> None:
    priorities = torch.logspace(-1.0, 2.5, steps=128, dtype=torch.float32)
    cand = torch.arange(128, dtype=torch.int64)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    u_pre = torch.empty((1, 128), dtype=torch.float32).uniform_(1e-5, 1.0 - 1e-5, generator=gen)

    alpha = 0.6
    beta_t = torch.tensor(1.0, dtype=torch.float32)

    chosen_0, w_0, p_0 = gumbel_topk_resample(
        cand,
        priorities,
        sample_size=32,
        alpha=alpha,
        beta_tensor=beta_t,
        uniform_mix=0.0,
        u_precomputed=u_pre,
    )
    chosen_eps, w_eps, _ = gumbel_topk_resample(
        cand,
        priorities,
        sample_size=32,
        alpha=alpha,
        beta_tensor=beta_t,
        uniform_mix=1e-9,
        u_precomputed=u_pre,
    )
    assert torch.equal(chosen_0, chosen_eps)
    max_diff = float((w_eps - w_0).abs().max().item())
    assert max_diff < 1e-5, f"Discontinuity at u_mix->0+: max_abs={max_diff}"

    # At beta=1.0, w_i must scale as p_i^{-alpha} so q_i * w_i ~ p_i^alpha * p_i^{-alpha} == const
    # (no priority inversion where higher-priority samples get lower effective weight).
    eff = (p_0.double() ** alpha) * w_0.double()
    eff_rel_spread = float(((eff.max() - eff.min()) / eff.mean()).item())
    assert eff_rel_spread < 1e-5, f"Priority inversion / alpha mismatch at beta=1.0: spread={eff_rel_spread}"

    # At alpha=0.0 (uniform sampling), IS weights must be identically 1.0.
    _, w_alpha0, _ = gumbel_topk_resample(
        cand,
        priorities,
        sample_size=32,
        alpha=0.0,
        beta_tensor=beta_t,
        uniform_mix=0.0,
        u_precomputed=u_pre,
    )
    torch.testing.assert_close(w_alpha0, torch.ones_like(w_alpha0), atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# Fix 3: MuJoCo Friction DR (all 11 sole geoms priority="1" & coherent env bucket)
# ---------------------------------------------------------------------------

def test_g1_xml_all_sole_geoms_have_priority_1_and_coherent_friction_dr() -> None:
    xml_path = REPO_ROOT / "src/flashmimic/assets/g1/g1_flashmimic.xml"
    root = ET.parse(xml_path).getroot()

    class_priority: dict[str, int] = {}
    for default_elem in root.iter("default"):
        cls = default_elem.get("class")
        if cls in ("foot", "foot_capsule"):
            geom_def = default_elem.find("geom")
            assert geom_def is not None, f"Missing <geom> inside <default class={cls!r}>"
            assert geom_def.get("priority") == "1", (
                f"<default class={cls!r}> must declare priority='1' to override priority=0 floor"
            )
            class_priority[cls] = int(geom_def.get("priority", "0"))
    assert class_priority == {"foot": 1, "foot_capsule": 1}

    sole_geoms = [
        g
        for g in root.iter("geom")
        if g.get("name") and g.get("class") in ("foot", "foot_capsule")
    ]
    left_sole = [g for g in sole_geoms if g.get("name", "").startswith("left_foot")]
    right_sole = [g for g in sole_geoms if g.get("name", "").startswith("right_foot")]
    assert len(left_sole) == 11, f"Expected 11 left sole geoms, found {len(left_sole)}"
    assert len(right_sole) == 11, f"Expected 11 right sole geoms, found {len(right_sole)}"
    for g in sole_geoms:
        eff_priority = int(g.get("priority", str(class_priority[g.attrib["class"]])))
        assert eff_priority == 1, f"Sole geom {g.get('name')} has effective priority {eff_priority} != 1"

    # Real MuJoCo contact-priority physics check: strip visual meshes (preserving all collision geoms
    # & defaults verbatim), add the default priority=0 friction=1.0 floor, lower sole friction to 0.35,
    # and verify every active sole-floor contact (including foot_capsule geoms) obeys mu == 0.35!
    tree_copy = ET.parse(xml_path).getroot()
    for asset in list(tree_copy.findall("asset")):
        for mesh in list(asset.findall("mesh")):
            asset.remove(mesh)
    for parent in tree_copy.iter():
        for child in list(parent):
            if child.tag == "geom" and child.get("class") == "visual":
                parent.remove(child)
    wb = tree_copy.find("worldbody")
    assert wb is not None
    ET.SubElement(wb, "geom", {"name": "floor", "type": "plane", "size": "0 0 0.05"})
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree_copy, encoding="unicode"))
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert int(model.geom_priority[floor_id]) == 0
    assert float(model.geom_friction[floor_id, 0]) == pytest.approx(1.0)
    sole_ids: set[int] = set()
    for g in sole_geoms:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g.attrib["name"])
        assert gid >= 0
        assert int(model.geom_priority[gid]) == 1
        model.geom_friction[gid, 0] = 0.35
        sole_ids.add(gid)
    data = mujoco.MjData(model)
    # Place pelvis slightly low so all coplanar sole spheres + capsules contact the floor cleanly.
    data.qpos[2] = 0.74
    data.qpos[3] = 1.0
    mujoco.mj_forward(model, data)
    capsule_contacts = 0
    for c_idx in range(data.ncon):
        con = data.contact[c_idx]
        g1, g2 = int(con.geom1), int(con.geom2)
        if floor_id in (g1, g2):
            other = g2 if g1 == floor_id else g1
            if other in sole_ids:
                assert float(con.friction[0]) == pytest.approx(0.35, abs=1e-6)
                other_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                if "_collision" in other_name:
                    capsule_contacts += 1
    assert capsule_contacts > 0, "Expected active foot_capsule contacts with floor at mu=0.35"


def test_materialize_friction_scene_accepts_explicit_friction(tmp_path: Path) -> None:
    mini_xml = tmp_path / "mini.xml"
    mini_xml.write_text(
        """<mujoco model="mini">
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="box" pos="0 0 0.5">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="box_col" type="sphere" size="0.1" priority="1" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    out_xml = tmp_path / "mini_f1.xml"
    info = materialize_friction_scene(mini_xml, out_xml, friction=1.0)
    assert info["sliding_coefficient"] == 1.0
    assert out_xml.is_file()


# ---------------------------------------------------------------------------
# Fix 4: G1 Deploy Safety Chain (C++17 + Python contract + ONNX parity + Sim2Sim guard)
# ---------------------------------------------------------------------------

def test_cpp17_controller_core_and_motion_pack_audit_invariants(tmp_path: Path) -> None:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ not available on PATH")
    binary = tmp_path / "flashmimic_cpp_audit_test"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT / 'deploy/unitree_rl_lab/include'}",
        str(REPO_ROOT / "deploy/unitree_rl_lab/tests/test_controller_core.cpp"),
        "-o",
        str(binary),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"C++17 compile failed:\n{res.stderr}"
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"C++17 test failed:\n{run.stdout}\n{run.stderr}"
    assert "[PASS]" in run.stdout


def test_python_deploy_safety_defaults_disjoint_fault_and_onnx_all_outputs(tmp_path: Path) -> None:
    # 1. deploy.yaml default emits use_hw_88nm_hip_pitch_limit: True; opt-in flag flips it to False.
    run_doc = load_config("configs/g1_default.yaml")
    dec_cfg = ActionDecoderConfig.from_run_config(run_doc)
    yaml_default = _build_deploy_yaml(dec_cfg, run_doc)
    assert yaml_default["flashmimic_decoder"]["safety"]["use_hw_88nm_hip_pitch_limit"] is True
    yaml_139 = _build_deploy_yaml(dec_cfg, run_doc, hip_pitch_139nm=True)
    assert yaml_139["flashmimic_decoder"]["safety"]["use_hw_88nm_hip_pitch_limit"] is False
    assert yaml_139["flashmimic_decoder"]["safety"]["hardware_torque_revision"] == "simulation_mode12"
    assert yaml_139["flashmimic_decoder"]["safety"]["use_sim_mode12_torque_profile"] is True

    # 2. ActionDecoderConfig defaults to 88 Nm hip-pitch limit; transient empty [pos] ∩ [tau] clamps
    #    to the safe position boundary with telemetry, while sustained empty intersections fault.
    assert ActionDecoderConfig().use_hw_88nm_hip_pitch_limit is True
    safe_dec = FlashMimicActionDecoder(
        ActionDecoderConfig(
            enable_joint_limit_clamp=True,
            joint_limit_margin_rad=0.02,
            enable_torque_guard=True,
            torque_guard_ratio=0.90,
        )
    )
    q_extreme = SONIC_DEFAULT_JOINT_POS_SDK.copy()
    q_extreme[5] = 0.24
    dq_extreme = np.zeros(29, dtype=np.float32)
    dq_extreme[5] = 50.0  # pushes q_tau_lo > joint_limit_high_sdk[5] - margin
    for step in range(1, safe_dec.cfg.max_consecutive_empty_intersection_steps + 1):
        res_empty = safe_dec.clamp_and_verify_target_sdk(
            q_extreme, current_joint_pos_sdk=q_extreme, current_joint_vel_sdk=dq_extreme
        )
        assert res_empty.ok is True
        assert res_empty.empty_intersection_clamped is True
        assert res_empty.empty_intersection_joints == (5,)
        assert res_empty.consecutive_empty_intersection_steps == step
    res_disjoint = safe_dec.clamp_and_verify_target_sdk(
        q_extreme, current_joint_pos_sdk=q_extreme, current_joint_vel_sdk=dq_extreme
    )
    assert res_disjoint.ok is False and res_disjoint.finite_ok is True and res_disjoint.fault_joint == 5
    with pytest.raises(ValueError, match="safety fault on joint 5"):
        safe_dec.decode(
            np.ones(29, dtype=np.float32),
            ref_joint_pos_policy=np.zeros(29, dtype=np.float32),
            current_joint_pos_sdk=q_extreme,
            current_joint_vel_sdk=dq_extreme,
        )

    # 3. Motion pack codec rejects 0-frame and NaN packs.
    zero_bin = tmp_path / "zero.bin"
    zero_bin.write_bytes(
        FBM1_HEADER_STRUCT.pack(
            FBM1_MAGIC, FBM1_VERSION, 0, SONIC_ACTION_DIM, SUPERMIMIC_GOAL_DIM,
            FBM1_RECORD_FLOATS, 50.0, 50, 0b11, 0, 0, 0, 0, 0, 0, 0
        )
    )
    with pytest.raises(ValueError, match="zero frames"):
        read_motion_pack_bin(zero_bin)
    with pytest.raises(ValueError, match="num_frames > 0"):
        write_motion_pack_bin(
            tmp_path / "empty.bin",
            q_ref_policy=np.zeros((0, 29), dtype=np.float32),
            dq_ref_policy=np.zeros((0, 29), dtype=np.float32),
            root_quat_ref_wxyz=np.zeros((0, 4), dtype=np.float32),
            goal_vec=np.zeros((0, 730), dtype=np.float32),
        )

    # 4. _verify_onnx_parity inspects ALL ONNX outputs (not only 'actions').
    class _DualOut(nn.Module):
        def __init__(self, secondary_bias: float) -> None:
            super().__init__()
            self.register_buffer("bias", torch.tensor(secondary_bias, dtype=torch.float32))

        def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            actions = torch.tanh(obs[:, :29])
            secondary = obs[:, :29] + self.bias
            return actions, secondary

    good_mod = _DualOut(0.0).eval()
    bad_mod = _DualOut(0.1).eval()  # matches 'actions' bit-for-bit, differs by 0.1 on 'secondary'!
    onnx_path = tmp_path / "dual.onnx"
    _export_onnx_static(
        good_mod,
        torch.zeros((1, ACTOR_OBS_DIM), dtype=torch.float32),
        onnx_path,
        input_names=["obs"],
        output_names=["actions", "secondary"],
        opset=17,
    )
    parity_fail = _verify_onnx_parity(bad_mod, onnx_path, num_samples=4, multi_output=True)
    assert parity_fail["max_abs_err"]["actions"] < 1e-6
    assert parity_fail["max_abs_err"]["secondary"] > 0.05
    assert parity_fail["gate1_random_pass"] is False

    # Non-finite secondary output must raise RuntimeError immediately.
    nan_mod = _DualOut(float("nan")).eval()
    with pytest.raises(RuntimeError, match="non-finite"):
        _verify_onnx_parity(nan_mod, onnx_path, num_samples=2, multi_output=True)

    # 5. sim2sim_mujoco safety-guard loader honors YAML flags faithfully in an isolated zero-trust subprocess.
    dep_yaml = tmp_path / "deploy.yaml"
    dep_yaml.write_text(yaml.safe_dump(yaml_default, sort_keys=False), encoding="utf-8")
    all_false = yaml.safe_load(dep_yaml.read_text(encoding="utf-8"))
    all_false["flashmimic_decoder"]["safety"]["enable_joint_limit_clamp"] = False
    all_false["flashmimic_decoder"]["safety"]["enable_torque_guard"] = False
    all_false["flashmimic_decoder"]["safety"]["hardware_torque_revision"] = "simulation_mode12"
    all_false["flashmimic_decoder"]["safety"]["use_sim_mode12_torque_profile"] = True
    all_false["flashmimic_decoder"]["safety"]["use_hw_88nm_hip_pitch_limit"] = False
    dep_false = tmp_path / "deploy_all_false.yaml"
    dep_false.write_text(yaml.safe_dump(all_false, sort_keys=False), encoding="utf-8")
    omitted_doc = yaml.safe_load(dep_yaml.read_text(encoding="utf-8"))
    omitted_doc["flashmimic_decoder"]["safety"].pop("enable_joint_limit_clamp", None)
    omitted_doc["flashmimic_decoder"]["safety"].pop("enable_torque_guard", None)
    omitted_doc["flashmimic_decoder"]["safety"].pop("use_hw_88nm_hip_pitch_limit", None)
    dep_omitted = tmp_path / "deploy_omitted.yaml"
    dep_omitted.write_text(yaml.safe_dump(omitted_doc, sort_keys=False), encoding="utf-8")
    probe = (
        f"import sys; from pathlib import Path; sys.path.insert(0, {str(DEPLOY_DIR)!r}); "
        "import sim2sim_mujoco as s; "
        f"p = Path({str(dep_yaml)!r}); "
        f"pf = Path({str(dep_false)!r}); "
        f"po = Path({str(dep_omitted)!r}); "
        "raw_cfg, _, _, _ = s._load_decoder_from_deploy_yaml(p, enable_safety_guards=False); "
        "guard_cfg, _, _, _ = s._load_decoder_from_deploy_yaml(p, enable_safety_guards=True); "
        "false_cfg, _, _, _ = s._load_decoder_from_deploy_yaml(pf, enable_safety_guards=True); "
        "omit_cfg, _, _, _ = s._load_decoder_from_deploy_yaml(po, enable_safety_guards=True); "
        "mk_cfg = s.make_guarded_decoder_config(raw_cfg, deploy_yaml=p); "
        "mk_false = s.make_guarded_decoder_config(raw_cfg, deploy_yaml=pf); "
        "mk_forced = s.make_guarded_decoder_config(raw_cfg, deploy_yaml=pf, force_regression_guards=True); "
        "assert raw_cfg.enable_joint_limit_clamp is False and raw_cfg.enable_torque_guard is False; "
        "assert guard_cfg.enable_joint_limit_clamp is True and guard_cfg.enable_torque_guard is True; "
        "assert guard_cfg.use_hw_88nm_hip_pitch_limit is True; "
        "assert false_cfg.enable_joint_limit_clamp is False and false_cfg.enable_torque_guard is False and false_cfg.use_hw_88nm_hip_pitch_limit is False; "
        "assert omit_cfg.enable_joint_limit_clamp is False and omit_cfg.enable_torque_guard is False and omit_cfg.use_hw_88nm_hip_pitch_limit is True; "
        "assert mk_cfg.enable_joint_limit_clamp is True and mk_cfg.enable_torque_guard is True and mk_cfg.use_hw_88nm_hip_pitch_limit is True; "
        "assert mk_false.enable_joint_limit_clamp is False and mk_false.enable_torque_guard is False and mk_false.use_hw_88nm_hip_pitch_limit is False; "
        "assert mk_forced.enable_joint_limit_clamp is True and mk_forced.enable_torque_guard is True and mk_forced.use_hw_88nm_hip_pitch_limit is True; "
        "print('SIM2SIM_GUARD_OK')"
    )
    sub = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert sub.returncode == 0, f"Zero-trust sim2sim_mujoco guard probe failed:\n{sub.stderr}"
    assert "SIM2SIM_GUARD_OK" in sub.stdout

    # 6. export_motion_pack cosine lead-in helper guarantees peak velocity <= 0.8 rad/s.
    import export_motion_pack as emp

    q0 = np.zeros(29, dtype=np.float32)
    q1 = np.zeros(29, dtype=np.float32)
    q1[0] = 2.2
    fps = 50.0
    lead_in_frames = emp.compute_cosine_lead_in_frames(q0, q1, fps)
    peak_vel = (math.pi * 2.2) / (2.0 * (lead_in_frames / fps))
    assert lead_in_frames == 216
    assert peak_vel <= emp.LEAD_IN_MAX_VEL_RAD_S + 1e-9
    assert emp.compute_cosine_lead_in_frames(q0, q0, fps) == emp.LEAD_IN_MIN_FRAMES
    q_nan = q0.copy()
    q_nan[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        emp.compute_cosine_lead_in_frames(q_nan, q1, fps)
    with pytest.raises(ValueError, match="fps"):
        emp.compute_cosine_lead_in_frames(q0, q1, 0.0)

    assert SONIC_JOINT_LIMIT_LOW_SDK.shape == (29,) and SONIC_JOINT_LIMIT_HIGH_SDK.shape == (29,)
    assert G1_HW_TORQUE_LIMIT_SDK[0] == 88.0 and G1_HW_TORQUE_LIMIT_SDK[6] == 88.0


# ---------------------------------------------------------------------------
# Fix 5: SWA Hyperspherical Re-Projection, Checkpoint Labeling, StepGraph NaN
# ---------------------------------------------------------------------------

def test_swa_hyperspherical_reprojection_and_checkpoint_labels_and_obs_norm(tmp_path: Path) -> None:
    from flashmimic.robots import G1

    torch.manual_seed(11)
    a1 = build_resrms_actor(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        device="cpu",
        goal_dim=G1.goal_dim,
        hidden_dim=64,
        num_blocks=2,
        hyperspherical_norm=True,
        exact_reflection_equivariance=True,
    )
    torch.manual_seed(29)
    a2 = build_resrms_actor(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        device="cpu",
        goal_dim=G1.goal_dim,
        hidden_dim=64,
        num_blocks=2,
        hyperspherical_norm=True,
        exact_reflection_equivariance=True,
    )

    # Raw arithmetic average without re-projection shrinks UnitLinear row norms strictly < 1.0.
    unproj, _ = build_swa_actor_state([a1.state_dict(), a2.state_dict()], reproject_unit_linear=False)
    unproj_norms = torch.linalg.vector_norm(unproj["in_proj.w.weight"], ord=2, dim=-1)
    assert float(unproj_norms.mean()) < 0.85

    # Default SWA re-projects all UnitLinear rows back onto unit sphere using the actor template.
    swa_sd, proj_delta = build_swa_actor_state(
        [a1.state_dict(), a2.state_dict()], actor_template=a1, reproject_unit_linear=True
    )
    assert proj_delta > 0.0
    unit_keys = [k for k in swa_sd if k.endswith(".w.weight")]
    assert len(unit_keys) > 0
    for key in unit_keys:
        norms = torch.linalg.vector_norm(swa_sd[key], ord=2, dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0.0)

    # Checkpoint loading must fail loudly when obs_normalizer is missing under obs_normalization=True,
    # and when embedded config is missing.
    base_cfg = load_config("configs/g1_default.yaml")
    base_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=2, hyperspherical_norm=True
    )
    obs_norm_sd = {
        "_mean": torch.zeros(1, G1.actor_dim, dtype=torch.float32),
        "_std": torch.ones(1, G1.actor_dim, dtype=torch.float32),
        "count": torch.tensor(100, dtype=torch.int64),
    }
    semantics = {
        "builder": "flashmimic.algorithms.actors:build_resrms_actor",
        "kwargs": {
            "goal_dim": G1.goal_dim,
            "hidden_dim": 64,
            "num_blocks": 2,
            "hyperspherical_norm": True,
            "exact_reflection_equivariance": True,
        },
        "obs_dim": G1.actor_dim,
        "action_dim": G1.dof,
    }
    raw_ckpt = tmp_path / "raw_learner.pt"
    torch.save(
        {
            "actor": a1.state_dict(),
            "critic": {},
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": semantics,
            "portable_run_config": {"config": base_cfg},
            "update_count": 500,
        },
        raw_ckpt,
    )
    loaded_raw = load_actor_checkpoint(raw_ckpt, device="cpu")
    assert loaded_raw.deterministic_action(torch.zeros(2, G1.actor_dim)).shape == (2, G1.dof)

    missing_norm_ckpt = tmp_path / "missing_norm.pt"
    torch.save(
        {
            "actor": a1.state_dict(),
            "critic": {},
            "actor_semantics": semantics,
            "portable_run_config": {"config": base_cfg},
            "update_count": 500,
        },
        missing_norm_ckpt,
    )
    with pytest.raises(ValueError, match="obs_normalizer"):
        load_actor_checkpoint(missing_norm_ckpt, device="cpu")


def test_sampling_strict_int_validation_and_trailing_cdf_clamp() -> None:
    import numpy as np
    import torch
    from flashmimic.engine.motion import Sampling

    ends = np.array([50, 100, 150, 200], dtype=np.int64)
    ref = torch.zeros((200, 10), dtype=torch.float32)
    ref[:, 2] = 0.8

    for bad in ([-0.5], [True], [2.9]):
        with pytest.raises(TypeError, match="strict int"):
            Sampling(ref, ends, excluded_clips=bad)
    for oob in ([-1], [4]):
        with pytest.raises(ValueError, match="out of range"):
            Sampling(ref, ends, excluded_clips=oob)

    sampler = Sampling(ref, ends, excluded_clips=[2, 3])
    assert sampler.num_total_clips == 4
    assert sampler.num_excluded_clips == 2
    assert sampler.num_active_clips == 2
    assert sampler.excluded_clip_set == frozenset({2, 3})
    assert float(sampler.cdf[sampler._last_valid_bin].item()) == 1.0
    assert float(sampler.cdf[-1].item()) == 1.0
    clips, _ = sampler.sample(2048)
    assert not ((clips == 2) | (clips == 3)).any()


def test_rtx5090_clean_packed_precleaned_and_custom_100clip_sampler_binding(tmp_path: Path) -> None:
    import hashlib
    import json
    import numpy as np
    import torch
    from flashmimic.config import load_config
    from flashmimic.engine.runner import AssetSpec, _build_verified_sampler, validate_training_config

    # 1. 100-clip custom dataset works cleanly out of the box with g1_rtx5090_32gb.yaml (exclude_clip_ids: [])
    cfg_100 = load_config("configs/g1_rtx5090_32gb.yaml")
    res_100 = validate_training_config(cfg_100, allow_uniform_fallback=True, require_runnable=True)
    ends_100 = np.cumsum(np.full(100, 60, dtype=np.int64))
    ref_100 = torch.zeros((int(ends_100[-1]), 10), dtype=torch.float32)
    ref_100[:, 2] = 0.8
    s_100, _ = _build_verified_sampler(res_100, ref_100, ends_100, AssetSpec(motion_ref=ref_100, motion_ends=ends_100))
    assert s_100.num_total_clips == 100 and s_100.num_active_clips == 100

    # 2. Pre-cleaned corpus preserves all clips (never silently subtracts 5)
    ends_clean = np.cumsum(np.full(20, 60, dtype=np.int64))
    ref_clean = torch.zeros((int(ends_clean[-1]), 10), dtype=torch.float32)
    ref_clean[:, 2] = 0.8
    s_clean, _ = _build_verified_sampler(res_100, ref_clean, ends_clean, AssetSpec(motion_ref=ref_clean, motion_ends=ends_clean))
    assert s_clean.num_active_clips == 20

    # 3. Packed corpus + SHA-bound blacklist + expected_active_clips binds cleanly and fails closed on mismatch
    bl_file = tmp_path / "clean_excl.json"
    bl_bytes = json.dumps({"excluded_clips": [3, 7, 11]}).encode("utf-8")
    bl_file.write_bytes(bl_bytes)
    bl_sha = hashlib.sha256(bl_bytes).hexdigest()
    cfg_pack = load_config("configs/g1_rtx5090_32gb.yaml")
    cfg_pack["flashmimic"]["clip_blacklist_path"] = str(bl_file)
    cfg_pack["flashmimic"]["clip_blacklist_sha256"] = bl_sha
    cfg_pack["flashmimic"]["expected_active_clips"] = 17
    res_pack = validate_training_config(cfg_pack, allow_uniform_fallback=True, require_runnable=True)
    s_pack, _ = _build_verified_sampler(res_pack, ref_clean, ends_clean, AssetSpec(motion_ref=ref_clean, motion_ends=ends_clean))
    assert s_pack.num_active_clips == 17 and s_pack.excluded_clip_set == frozenset({3, 7, 11})

    # 4. exclude_source_clip_ids maps via corpus_clip_ids and fails closed without source ID binding
    cfg_src = load_config("configs/g1_rtx5090_32gb.yaml")
    cfg_src["flashmimic"]["exclude_source_clip_ids"] = [1005, 1009]
    cfg_src["flashmimic"]["expected_active_clips"] = 18
    res_src = validate_training_config(cfg_src, allow_uniform_fallback=True, require_runnable=True)
    with pytest.raises(ValueError, match="corpus_clip_ids"):
        _build_verified_sampler(res_src, ref_clean, ends_clean, AssetSpec(motion_ref=ref_clean, motion_ends=ends_clean))
    src_ids = [1000 + i for i in range(20)]
    s_src, _ = _build_verified_sampler(
        res_src, ref_clean, ends_clean, AssetSpec(motion_ref=ref_clean, motion_ends=ends_clean), corpus_clip_ids=src_ids
    )
    assert s_src.num_active_clips == 18 and s_src.excluded_clip_set == frozenset({5, 9})

    # 5. Real PrototypeCriticalSampling with exclude_source_clip_ids across BOTH 100-clip custom AND 129,780 -> 129,430 scale!
    for total_n, excl_n in ((100, 5), (129780, 350)):
        non_contig_ids = [10_000 + i * 2 for i in range(total_n)]
        core_subset = non_contig_ids[: min(32, total_n)]
        core_payload = json.dumps({"eligible": non_contig_ids, "core": core_subset}).encode("utf-8")
        core_path = tmp_path / f"core_{total_n}.json"
        core_path.write_bytes(core_payload)
        core_sha = hashlib.sha256(core_payload).hexdigest()
        excl_source_ids = non_contig_ids[10 : 10 + excl_n]
        cfg_proto = load_config("configs/g1_rtx5090_32gb.yaml")
        cfg_proto["flashmimic"]["source_core_index"] = str(core_path)
        cfg_proto["flashmimic"]["source_core_sha256"] = core_sha
        cfg_proto["flashmimic"]["exclude_source_clip_ids"] = excl_source_ids
        cfg_proto["flashmimic"]["expected_active_clips"] = total_n - excl_n
        res_proto = validate_training_config(cfg_proto, require_runnable=True)
        assert res_proto.effective_sampler == "PrototypeCriticalSampling"
        ends_p = np.cumsum(np.full(total_n, 3, dtype=np.int64))
        ref_p = torch.zeros((int(ends_p[-1]), 10), dtype=torch.float32)
        ref_p[:, 2] = 0.8
        s_proto, meta_proto = _build_verified_sampler(
            res_proto,
            ref_p,
            ends_p,
            AssetSpec(motion_ref=ref_p, motion_ends=ends_p),
            corpus_clip_ids=non_contig_ids,
        )
        assert type(s_proto).__name__ == "PrototypeCriticalSampling"
        assert s_proto.num_total_clips == total_n
        assert s_proto.num_excluded_clips == excl_n
        assert s_proto.num_active_clips == total_n - excl_n
        assert meta_proto is not None and len(meta_proto["verified_exclusions"]) == excl_n
        # Re-calling _verify_sampler_instance directly (as TrainingRunner does) must also succeed without losing bindings!
        from flashmimic.engine.runner import _verify_sampler_instance
        _verify_sampler_instance(res_proto, s_proto, core_meta=meta_proto)
        _verify_sampler_instance(res_proto, s_proto)


def test_actor_skip_watchdog_real_cpu_update_actor_and_runner_stop(tmp_path: Path) -> None:
    import torch
    from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
    from flashmimic.config import load_config
    from flashmimic.engine.runner import TrainingRunner, validate_training_config

    torch.manual_seed(7)
    learner = SonicFlashSACLearner(
        obs_dim=16,
        action_dim=4,
        critic_obs_dim=16,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_hidden_dim=32,
        critic_hidden_dim=32,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=11,
        critic_min_v=-2.0,
        critic_max_v=2.0,
    )
    batch = {
        "obs": torch.randn(8, 16),
        "next_obs": torch.randn(8, 16),
        "actions": torch.randn(8, 4).clamp(-0.9, 0.9),
        "critic": torch.randn(8, 16),
    }
    p0 = next(learner.actor.parameters())

    # Step 1: clean finite update advances Adam step -> 1
    learner.update_actor(batch, read_metrics=True)
    assert learner.actor_skip_stats() == (0, 0)
    assert int(learner.actor_optimizer.state[p0]["step"].item()) == 1

    # Step 2: finite loss + injected non-finite gradient must SKIP optimizer step (step stays 1, delta == 0.0)
    snap_before = [p.detach().clone() for p in learner.actor.parameters()]
    hook = p0.register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        learner.update_actor(batch, read_metrics=True)
    finally:
        hook.remove()
    assert learner.actor_skip_stats() == (1, 1)
    assert int(learner.actor_optimizer.state[p0]["step"].item()) == 1
    max_delta = max(float((p.detach() - b).abs().max().item()) for p, b in zip(learner.actor.parameters(), snap_before))
    assert max_delta == 0.0

    # Step 3: NaN loss also skips optimizer step and increments streak -> (2, 2)
    nan_batch = {**batch, "obs": torch.full_like(batch["obs"], float("nan"))}
    learner.update_actor(nan_batch, read_metrics=True)
    assert learner.actor_skip_stats() == (2, 2)
    assert int(learner.actor_optimizer.state[p0]["step"].item()) == 1

    # Step 4: finite update resets streak -> (0, 2) and advances Adam step -> 2
    learner.update_actor(batch, read_metrics=True)
    assert learner.actor_skip_stats() == (0, 2)
    assert int(learner.actor_optimizer.state[p0]["step"].item()) == 2

    # Step 4b: Verify CUDA non-scaler normalization helper:
    # - Non-capture skip skips normalize_parameters() completely (0 calls, 0.0 weight delta).
    # - Capture-mode skip runs unconditional op + torch.where restore (1 call, bit-exact 0.0 weight delta).
    with torch.no_grad():
        p0.mul_(2.5)
    before_skip_norm = [p.detach().clone() for p in learner.actor.parameters()]
    orig_norm = learner.actor.normalize_parameters
    norm_calls = 0

    def _counted_norm() -> None:
        nonlocal norm_calls
        norm_calls += 1
        orig_norm()

    learner.actor.normalize_parameters = _counted_norm  # type: ignore[method-assign]
    try:
        for capture_mode, expected_calls in ((False, 0), (True, 1)):
            norm_calls = 0
            learner._capture_update_cycle = capture_mode
            learner._normalize_actor_parameters_if_not_skipped(torch.tensor(True))
            assert norm_calls == expected_calls, f"capture={capture_mode}: expected {expected_calls} calls, got {norm_calls}"
            delta_skip = max(
                float((p.detach() - b).abs().max().item()) for p, b in zip(learner.actor.parameters(), before_skip_norm)
            )
            assert delta_skip == 0.0, f"skipped normalization mutated actor weights (capture={capture_mode}): {delta_skip}"
        learner._capture_update_cycle = False
        norm_calls = 0
        learner._normalize_actor_parameters_if_not_skipped(torch.tensor(False))
        assert norm_calls == 1
    finally:
        learner.actor.normalize_parameters = orig_norm  # type: ignore[method-assign]

    # Step 5: TrainingRunner watchdog stops cleanly when streak >= max_actor_skip_streak
    cfg = load_config("configs/g1_rtx5090_32gb.yaml", max_iterations=10)
    res = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)

    class _FrozenLearner:
        def actor_skip_stats(self) -> tuple[int, int]:
            return (5, 5)

    class _DummyWorld:
        def __init__(self) -> None:
            import numpy as np
            from flashmimic.engine.motion import Sampling

            self.acc_weight = torch.zeros(1)
            ref_d = torch.zeros((100, 10), dtype=torch.float32)
            ref_d[:, 2] = 0.8
            self.sampler = Sampling(ref_d, np.array([50, 100], dtype=np.int64))
        def check(self) -> None:
            return None

    class _DummyGraph:
        def replay(self) -> None:
            return None

    class _DummyAgent:
        def __init__(self) -> None:
            self.env_steps = 0
            self.updates = 0
            self.learning_starts = 0
            self.learner = _FrozenLearner()
        def advance(self, world, graph, overlap) -> None:
            graph.replay()
            self.env_steps += 1
            self.updates += 1

    runner = TrainingRunner(
        res,
        world=_DummyWorld(),
        graph=_DummyGraph(),
        agent=_DummyAgent(),
        prefill_to_learning_starts=False,
        log_interval_env_steps=1,
        max_actor_skip_streak=3,
    )
    with pytest.raises(RuntimeError, match="Silent actor-freeze watchdog"):
        runner.run(max_updates=5, output_dir=tmp_path / "wd_out")


def test_safe_checkpoint_loading_and_download_weights_hardening(tmp_path: Path) -> None:
    from flashmimic.algorithms.checkpoint import load_actor_checkpoint
    from flashmimic.cli import download_weights

    # 1. Safe weights_only=True rejects arbitrary pickled non-tensor objects by default
    bad_ckpt = tmp_path / "untrusted.pt"
    torch.save({"actor": {}, "non_tensor_obj": Path("example")}, bad_ckpt)
    with pytest.raises(ValueError, match="Safe weights_only=True load failed"):
        load_actor_checkpoint(bad_ckpt, device="cpu")

    # 2. download_weights rejects path traversal and returns non-zero (3) for staged_pre_release manifests
    with pytest.raises(ValueError, match="path traversal"):
        download_weights._safe_artifact_dest(tmp_path, "../escape.pt")
    rc = download_weights.main(["--output-dir", str(tmp_path / "dl")])
    assert rc == 3
    # Bundled manifest takes priority ahead of parents[3]/weights/manifest.json when installed as a wheel
    assert download_weights._default_manifest().resolve() == (REPO_ROOT / "weights/manifest.json").resolve()
    fake_pkg = tmp_path / "site-packages/flashmimic/cli"
    fake_pkg.mkdir(parents=True)
    bundled_m = tmp_path / "site-packages/flashmimic/_bundled_weights/manifest.json"
    bundled_m.parent.mkdir(parents=True)
    bundled_m.write_text('{"models": []}\n', encoding="utf-8")
    ambient_m = tmp_path / "weights/manifest.json"
    ambient_m.parent.mkdir(parents=True)
    ambient_m.write_text('{"models": [{"id": "hijack"}]}\n', encoding="utf-8")
    orig_file = download_weights.__file__
    try:
        download_weights.__file__ = str(fake_pkg / "download_weights.py")
        assert download_weights._default_manifest().resolve() == bundled_m.resolve()
    finally:
        download_weights.__file__ = orig_file
