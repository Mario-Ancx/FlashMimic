"""Real CPU tests for UniLab 1.7.0 Manager-Based Architecture (MBA) in FlashMimic.

Exercises real ``unilab.envs.ManagerBasedRLEnv`` + ``ManagerBasedRLEnvCfg`` +
``MuJoCoBackend`` physics (zero mocks, zero test doubles), verifies:
  1. Replay bootstrap failure precedence (`end only`, `failure only`, `end + failure`) on G1 & T800;
  2. Training episode horizon alignment past step 499 on 620-frame clips for G1 & T800;
  3. Solve-time contact peak parity on a 15 mm lowered standing first-substep impulse (G1 & T800);
  4. Full 4-channel reward & Actor/Critic observation parity using real production ``Sampling``;
  5. Strict post-default/post-merge config validation across CLI, runner, and ``check_contract.py``;
  6. Compiled actuator transmission, required contact sensor, and DR friction geom guards;
  7. Strict ``registry.make`` config validation and verified ``PrototypeCriticalSampling`` binding;
  8. Real learner ``save_run_artifacts`` round-trip, G1 ONNX export, ``flashmimic-eval``, and
     G1-only deployment guard on T800;
  9. Fail-fast CUDA guard on ``TrainingRunner.run()`` before world construction when CUDA is absent.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK_CONTRACT = REPO_ROOT / ".agents/skills/flashmimic/scripts/check_contract.py"
CHECK_EVAL = REPO_ROOT / ".agents/skills/flashmimic/scripts/check_eval.py"

from flashmimic.algorithms.checkpoint import load_actor_checkpoint  # noqa: E402
from flashmimic.algorithms.replay import build_replay_batch_transform  # noqa: E402
from flashmimic.cli import evaluate as cli_evaluate  # noqa: E402
from flashmimic.cli import export as cli_export  # noqa: E402
from flashmimic.cli import train as cli_train  # noqa: E402
from flashmimic.config import load_config  # noqa: E402
from flashmimic.assets.mjcf import extract_drive, prepare_mjcf_xml  # noqa: E402
from flashmimic.engine.algo import make_learner  # noqa: E402
from flashmimic.engine.motion import PrototypeCriticalSampling, Sampling  # noqa: E402
from flashmimic.engine.runner import (  # noqa: E402
    AssetSpec,
    TrainingRunner,
    build_mba_world_factory,
    check_runnable_completeness,
    save_run_artifacts,
    validate_training_config,
)
from flashmimic.engine.schedule import ClockSnapshot, CurriculumScheduler  # noqa: E402
from flashmimic.robots import G1, T800  # noqa: E402


def _has_mjbatch() -> bool:
    try:
        import mjbatch  # noqa: F401

        return True
    except ImportError:
        return False


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_headless_g1_xml(out_xml: Path) -> Path:
    src_xml = REPO_ROOT / "src/flashmimic/assets/g1/g1_flashmimic.xml"
    loco_xml = REPO_ROOT / "src/flashmimic/assets/g1/locomotion_task.xml"
    root = ET.parse(src_xml).getroot()
    opt = root.find("option")
    assert opt is not None
    opt.set("timestep", "0.005")
    opt.set("integrator", "implicitfast")
    for asset in list(root.findall("asset")):
        for mesh in list(asset.findall("mesh")):
            asset.remove(mesh)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom" and child.get("class") == "visual":
                parent.remove(child)
    wb = root.find("worldbody")
    assert wb is not None
    ET.SubElement(wb, "geom", {"name": "floor", "type": "plane", "size": "0 0 0.05"})
    kf = ET.parse(loco_xml).getroot().find("keyframe")
    if kf is not None:
        root.append(deepcopy(kf))
    out_xml.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return out_xml


def _make_headless_t800_xml(out_xml: Path) -> Path:
    src_xml = REPO_ROOT / "src/flashmimic/assets/t800/t800_sonic.xml"
    root = ET.parse(src_xml).getroot()
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.005")
    opt.set("integrator", "implicitfast")
    asset = root.find("asset")
    if asset is not None:
        for child in list(asset):
            if child.tag in ("include", "mesh"):
                asset.remove(child)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom" and child.get("class") == "visual":
                parent.remove(child)
    wb = root.find("worldbody")
    assert wb is not None
    if wb.find("geom[@name='floor']") is None:
        ET.SubElement(wb, "geom", {"name": "floor", "type": "plane", "size": "0 0 0.05"})
    if root.find("actuator") is None:
        actuators = ET.SubElement(root, "actuator")
        for name, kp, kd, limit in zip(T800.joints, T800.kp, T800.kd, T800.efforts, strict=True):
            ET.SubElement(
                actuators,
                "position",
                name=name,
                joint=name,
                kp=str(kp),
                kv=str(kd),
                forcerange=f"{-limit} {limit}",
            )
    if root.find("keyframe") is None:
        kf = ET.SubElement(root, "keyframe")
        qpos = ["0", "0", str(T800.nominal_height_m), "1", "0", "0", "0"] + ["0"] * T800.dof
        ET.SubElement(kf, "key", name="stand", qpos=" ".join(qpos))
    out_xml.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return out_xml


def _make_standing_motion(
    xml_path: Path,
    spec,
    clip_lengths: tuple[int, ...] = (40, 40),
    z_offset: float = 0.0,
) -> tuple[torch.Tensor, np.ndarray]:
    m = mj.MjModel.from_xml_path(str(xml_path))
    d = mj.MjData(m)
    d.qpos[:] = m.key("stand").qpos
    d.qpos[2] += float(z_offset)
    mj.mj_forward(m, d)
    row = np.zeros((spec.ref_width,), dtype=np.float32)
    for bi, bname in enumerate(spec.bodies):
        bid = m.body(bname).id
        row[13 * bi : 13 * bi + 3] = d.xpos[bid]
        row[13 * bi + 3 : 13 * bi + 7] = d.xquat[bid]
    row[182 : 182 + spec.dof] = d.qpos[7:]
    total = sum(clip_lengths)
    ref = torch.from_numpy(np.tile(row, (total, 1))).contiguous()
    ends = np.cumsum(clip_lengths, dtype=np.int64)
    return ref, ends


def _solve_time_world_contact_forces(
    m: mj.MjModel,
    d: mj.MjData,
    support_bodies: tuple[str, ...],
    foot_bodies: tuple[str, ...],
) -> np.ndarray:
    """Compute world-frame net contact force magnitudes matching Direct ContactHistory from d.contact."""
    floor_id = m.geom("floor").id
    sup_bids = {m.body(b).id: idx for idx, b in enumerate(support_bodies)}
    foot_bids = {m.body(b).id: len(support_bodies) + idx for idx, b in enumerate(foot_bodies)}
    n_out = len(support_bodies) + len(foot_bodies)
    net = np.zeros((n_out, 3), dtype=np.float64)
    cf = np.zeros(6, dtype=np.float64)
    for ci in range(int(d.ncon)):
        con = d.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        mj.mj_contactForce(m, d, ci, cf)
        # cf[:3] is force exerted by geom1 on geom2 in contact frame; frame rows are axes -> frame.T @ f.
        frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
        f_world_on_2 = frame.T @ cf[:3]
        # Ground-only support contacts (matching <contact geom1="floor" body2="b" reduce="netforce">)
        if g1 == floor_id and b2 in sup_bids:
            net[sup_bids[b2]] += f_world_on_2
        elif g2 == floor_id and b1 in sup_bids:
            net[sup_bids[b1]] -= f_world_on_2
        # All-contact foot forces (matching <contact body1="foot" reduce="netforce">)
        if b1 in foot_bids and b2 != b1:
            net[foot_bids[b1]] -= f_world_on_2
        if b2 in foot_bids and b1 != b2:
            net[foot_bids[b2]] += f_world_on_2
    return np.linalg.norm(net, axis=-1).astype(np.float32)


def test_unilab_mba_registration_and_class_contract() -> None:
    pytest.importorskip("unilab")
    from unilab.base import registry
    from unilab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg

    from flashmimic import registration
    from flashmimic.engine import unilab_mba

    assert issubclass(unilab_mba.FlashMimicMBAEnv, ManagerBasedRLEnv)
    assert issubclass(unilab_mba.FlashMimicMBAEnvCfg, ManagerBasedRLEnvCfg)
    assert unilab_mba.__unilab_registry_modules__ == ("flashmimic.engine.unilab_mba",)

    registration.ensure_registered()
    unilab_mba.register_mba_tasks()

    for task_name, expected_robot in (
        (unilab_mba.MBA_G1_TASK_NAME, G1.name),
        (unilab_mba.MBA_T800_TASK_NAME, T800.name),
    ):
        assert registry.contains(task_name)
        listed = registry.list_registered_envs()
        backends = set(listed[task_name]["available_backends"])
        assert {"mjwarp", "mujoco"}.issubset(backends)
        cfg = registry.materialize_env_config(task_name)
        assert isinstance(cfg, unilab_mba.FlashMimicMBAEnvCfg)
        assert cfg.robot == expected_robot


@pytest.mark.parametrize("preset_name,robot_spec,task_name,expected_log_dir", [
    ("g1_unilab_mba.yaml", G1, "FlashMimicMBAG1Tracking", "runs/g1_unilab_mba"),
    ("t800_unilab_mba.yaml", T800, "FlashMimicMBAT800Tracking", "runs/t800_unilab_mba"),
])
def test_mba_presets_positive_and_negative_preflight_across_all_validators(
    tmp_path: Path,
    preset_name: str,
    robot_spec,
    task_name: str,
    expected_log_dir: str,
) -> None:
    base_yaml = REPO_ROOT / "configs/base.yaml"
    preset_path = REPO_ROOT / "configs" / preset_name

    cfg = load_config(preset_path)
    assert cfg["flashmimic"]["engine"] == "flashmimic.engine.unilab_mba"
    assert cfg["training"]["task_name"] == task_name
    assert cfg["training"]["log_dir"] == expected_log_dir
    assert cfg["flashmimic"]["fast_env"] is False
    assert cfg["flashmimic"]["fused_add_step"] is False
    assert cfg["flashmimic"]["fast_pipeline"] is False
    assert cfg["flashmimic"]["overlap_streams"] is False
    assert cfg["env"]["actions"]["joint_pos"]["_target_"] == (
        "flashmimic.engine.unilab_mba.actions.ReferenceResidualJointPositionActionCfg"
    )
    assert cfg["env"]["commands"]["motion"]["_target_"] == (
        "flashmimic.engine.unilab_mba.command.FlashMimicMotionCommandCfg"
    )

    resolved = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)
    assert resolved.is_runnable is True
    assert resolved.robot_spec is robot_spec
    assert resolved.schedule_config.progress_clock == "updates"
    assert resolved.schedule_config.total_updates == 267840
    assert resolved.output_dir == expected_log_dir

    out_dir = tmp_path / f"val_{robot_spec.name}"
    assert (
        cli_train.main(
            [
                "--config",
                str(preset_path),
                "--allow-uniform-fallback",
                "--output-dir",
                str(out_dir),
                "--validate-only",
            ]
        )
        == 0
    )
    assert (out_dir / "resolved_manifest.json").is_file()

    cc = subprocess.run(
        [
            sys.executable,
            str(CHECK_CONTRACT),
            "config",
            str(preset_path),
            "--base-config",
            str(base_yaml),
            "--allow-uniform-fallback",
            "--require-runnable",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cc.returncode == 0, cc.stdout + cc.stderr
    assert json.loads(cc.stdout)["ok"] is True

    # CLI must fail closed when --backend contradicts flashmimic.engine.
    assert (
        cli_train.main(
            ["--config", str(preset_path), "--backend", "direct", "--allow-uniform-fallback", "--validate-only"]
        )
        == 2
    )
    assert (
        cli_train.main(
            ["--config", "configs/g1_default.yaml", "--backend", "mba", "--allow-uniform-fallback", "--validate-only"]
        )
        == 2
    )
    assert (
        cli_train.main(
            [
                "--config",
                "configs/g1_default.yaml",
                "--backend",
                "direct",
                "--sim-backend",
                "mujoco",
                "--allow-uniform-fallback",
                "--validate-only",
            ]
        )
        == 2
    )


@pytest.mark.parametrize("preset_name,robot_spec", [
    ("g1_unilab_mba.yaml", G1),
    ("t800_unilab_mba.yaml", T800),
])
def test_mba_post_default_and_negative_preflight_mutations_across_all_validators(
    tmp_path: Path,
    preset_name: str,
    robot_spec,
) -> None:
    """Verify strict MBA preflight rejections across CLI, validate_training_config, and check_contract.py."""
    import yaml

    resolved_base = load_config(REPO_ROOT / "configs" / preset_name)
    raw_overlay = yaml.safe_load((REPO_ROOT / "configs" / preset_name).read_text(encoding="utf-8"))
    base_yaml = REPO_ROOT / "configs/base.yaml"

    # Omitting any Direct-only optimization flag from an MBA overlay MUST fail closed across all three validators.
    for opt_key in ("fast_env", "fused_add_step", "fast_pipeline"):
        ov_mut = deepcopy(raw_overlay)
        ov_mut["flashmimic"].pop(opt_key, None)
        p_ov = tmp_path / f"ov_omit_{robot_spec.name}_{opt_key}.yaml"
        p_ov.write_text(yaml.safe_dump(ov_mut), encoding="utf-8")
        assert (
            cli_train.main(
                ["--config", str(p_ov), "--base-config", str(base_yaml), "--allow-uniform-fallback", "--validate-only"]
            )
            == 2
        ), f"CLI accepted overlay missing {opt_key}"
        with pytest.raises(ValueError):
            validate_training_config(
                ov_mut, base_config=base_yaml, allow_uniform_fallback=True, require_runnable=True
            )
        proc_ov = subprocess.run(
            [
                sys.executable,
                str(CHECK_CONTRACT),
                "config",
                str(p_ov),
                "--base-config",
                str(base_yaml),
                "--allow-uniform-fallback",
                "--require-runnable",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_ov.returncode == 1, f"check_contract.py accepted overlay missing {opt_key}"

    other_task = (
        "FlashMimicMBAT800Tracking" if robot_spec is G1 else "FlashMimicMBAG1Tracking"
    )
    direct_task = (
        "FlashMimicDirectG1Tracking" if robot_spec is G1 else "FlashMimicDirectT800Tracking"
    )
    mutations = [
        ("deleted_fast_env", lambda d: d["flashmimic"].pop("fast_env", None)),
        ("deleted_fused_add_step", lambda d: d["flashmimic"].pop("fused_add_step", None)),
        ("deleted_fast_pipeline", lambda d: d["flashmimic"].pop("fast_pipeline", None)),
        (
            "deleted_both_overlap_streams",
            lambda d: (
                d["flashmimic"].pop("overlap_streams", None),
                d["training"].get("single_process_1g", {}).pop("overlap_streams", None),
            ),
        ),
        (
            "deleted_all_four_opt_flags",
            lambda d: (
                d["flashmimic"].pop("fast_env", None),
                d["flashmimic"].pop("fused_add_step", None),
                d["flashmimic"].pop("fast_pipeline", None),
                d["flashmimic"].pop("overlap_streams", None),
                d["training"].get("single_process_1g", {}).pop("overlap_streams", None),
            ),
        ),
        ("deleted_engine_with_mba_task", lambda d: d["flashmimic"].pop("engine", None)),
        ("null_engine_with_mba_task", lambda d: d["flashmimic"].__setitem__("engine", None)),
        ("mba_engine_with_direct_task", lambda d: d["training"].__setitem__("task_name", direct_task)),
        ("direct_engine_with_mba_task", lambda d: d["flashmimic"].__setitem__("engine", "flashmimic.engine")),
        ("mba_mismatched_robot_task", lambda d: d["training"].__setitem__("task_name", other_task)),
        ("mba_fast_env_true", lambda d: d["flashmimic"].__setitem__("fast_env", True)),
        ("mba_fused_add_step_true", lambda d: d["flashmimic"].__setitem__("fused_add_step", True)),
        ("mba_fast_pipeline_true", lambda d: d["flashmimic"].__setitem__("fast_pipeline", True)),
        ("mba_overlap_streams_true", lambda d: d["training"]["single_process_1g"].__setitem__("overlap_streams", True)),
        (
            "mba_terrain_enabled_true",
            lambda d: d["flashmimic"].update(
                {"terrain_enabled": True, "terrain_box_slots": 12, "sampler": "FlatTerrainMixedSampling"}
            ),
        ),
        ("mba_cpu_pinned_top_level", lambda d: d["flashmimic"].__setitem__("motion_table_storage", "cpu_pinned")),
        (
            "mba_cpu_pinned_nested_only",
            lambda d: (
                d["flashmimic"].pop("motion_table_storage", None),
                d["env"]["commands"]["motion"]["params"].__setitem__("motion_table_storage", "cpu_pinned"),
            ),
        ),
        ("invalid_sim_backend", lambda d: d["training"].__setitem__("sim_backend", "does_not_exist")),
        (
            "mba_nonexistent_dotted_target",
            lambda d: d["env"]["actions"]["joint_pos"].__setitem__(
                "_target_", "flashmimic.engine.unilab_mba.actions.NonexistentCfg"
            ),
        ),
        (
            "scale_bad_mapping_keys",
            lambda d: d["env"]["actions"]["joint_pos"].__setitem__("scale", {"oops": 1.0}),
        ),
        (
            "scale_short_list",
            lambda d: d["env"]["actions"]["joint_pos"].__setitem__("scale", [0.25, 0.25]),
        ),
    ]

    for label, mutate in mutations:
        doc = deepcopy(resolved_base)
        mutate(doc)
        p = tmp_path / f"bad_{robot_spec.name}_{label}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")

        assert (
            cli_train.main(["--config", str(p), "--allow-uniform-fallback", "--validate-only"]) == 2
        ), f"CLI failed to reject {label}"
        if label in ("deleted_engine_with_mba_task", "null_engine_with_mba_task"):
            assert (
                cli_train.main(
                    ["--config", str(p), "--backend", "direct", "--allow-uniform-fallback", "--validate-only"]
                )
                == 2
            ), f"CLI --backend direct failed to reject {label}"
        with pytest.raises(ValueError):
            validate_training_config(doc, allow_uniform_fallback=True, require_runnable=True)
        proc = subprocess.run(
            [
                sys.executable,
                str(CHECK_CONTRACT),
                "config",
                str(p),
                "--allow-uniform-fallback",
                "--require-runnable",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1, f"check_contract.py failed to reject {label}: {proc.stdout}"
        if label in ("scale_bad_mapping_keys", "scale_short_list"):
            assert check_runnable_completeness(doc, robot_spec), f"check_runnable_completeness missed {label}"

    # Direct preset with training.sim_backend=mujoco or invalid sim_backend must also fail.
    direct_doc = load_config(REPO_ROOT / "configs/g1_default.yaml")
    for bad_sb in ("mujoco", "does_not_exist"):
        d_mut = deepcopy(direct_doc)
        d_mut["training"]["sim_backend"] = bad_sb
        p_dir = tmp_path / f"direct_bad_sb_{bad_sb}.json"
        p_dir.write_text(json.dumps(d_mut), encoding="utf-8")
        assert cli_train.main(["--config", str(p_dir), "--allow-uniform-fallback", "--validate-only"]) == 2
        with pytest.raises(ValueError):
            validate_training_config(d_mut, allow_uniform_fallback=True, require_runnable=True)
        proc = subprocess.run(
            [sys.executable, str(CHECK_CONTRACT), "config", str(p_dir), "--allow-uniform-fallback", "--require-runnable"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1


@pytest.mark.skipif(not _has_mjbatch(), reason="requires unilab[mujoco] (mjbatch-uni) for real CPU MBA physics")
def test_mba_real_cpu_g1_and_t800_six_managers_mirror_and_curriculum(tmp_path: Path) -> None:
    """Verify real UniLab 1.7.0 ManagerBasedRLEnv on CPU MuJoCo for G1 (29-DoF) and T800 (25-DoF)."""
    from unilab.base import registry
    from unilab.envs import ManagerBasedRLEnv

    from flashmimic.engine.unilab_mba import MBA_G1_TASK_NAME, MBA_T800_TASK_NAME, MBAWorldAdapter

    cases = [
        (G1, "configs/g1_unilab_mba.yaml", MBA_G1_TASK_NAME, _make_headless_g1_xml(tmp_path / "g1.xml"), 18),
        (T800, "configs/t800_unilab_mba.yaml", MBA_T800_TASK_NAME, _make_headless_t800_xml(tmp_path / "t800.xml"), 21),
    ]

    for spec, cfg_name, task_name, xml_path, num_support in cases:
        ref, ends = _make_standing_motion(xml_path, spec, clip_lengths=(12, 12))
        rc = load_config(cfg_name)
        rc["env"]["control_delay_prob"] = 0.25
        rc["env"]["control_delay_prob_start"] = 0.0
        rc["flashmimic"]["control_delay_prob"] = 0.25
        rc["flashmimic"]["control_delay_prob_start"] = 0.0
        rc["flashmimic"]["control_delay_ramp"] = [0.2, 0.8]

        env = registry.make(
            task_name,
            sim_backend="mujoco",
            num_envs=2,
            env_cfg_override={
                "run_config": rc,
                "motion_ref": ref,
                "motion_ends": ends,
                "xml_path": str(xml_path),
                "allow_uniform_fallback": True,
                "seed": 42,
            },
        )
        try:
            assert isinstance(env, ManagerBasedRLEnv)
            assert list(env.command_manager.active_terms) == ["motion"]
            assert list(env.action_manager.active_terms) == ["joint_pos"]
            assert set(env.observation_manager.active_terms.keys()) == {"actor", "critic"}
            assert len(env.reward_manager.active_terms) >= 15
            assert set(env.termination_manager.active_terms) == {
                "time_out",
                "supermimic_root_z",
                "supermimic_gravity_z",
            }
            assert "reset" in env.event_manager.available_modes
            assert "startup" in env.event_manager.available_modes
            assert "interval" in env.event_manager.available_modes

            assert env.obs_groups_spec == {"obs": spec.actor_dim, "critic": spec.critic_dim(num_support)}
            assert env.action_manager.total_action_dim == spec.dof
            assert env.delay_prob_t is not None

            obs_dict, _ = env.reset()
            assert tuple(obs_dict["obs"].shape) == (2, spec.actor_dim)
            assert tuple(obs_dict["critic"].shape) == (2, spec.critic_dim(num_support))

            resolved = validate_training_config(rc, allow_uniform_fallback=True, require_runnable=True)
            scheduler = CurriculumScheduler(resolved.schedule_config)
            adapter = MBAWorldAdapter(env)
            scheduler.apply(0.9, world=adapter)
            assert float(adapter.acc_weight.item()) > 0.0
            assert float(adapter.delay_prob_t.item()) == pytest.approx(0.25)

            gen = torch.Generator().manual_seed(17)
            for _ in range(4):
                u = torch.empty((2, spec.dof), dtype=torch.float32).uniform_(-0.2, 0.2, generator=gen)
                st = env.step(u)
                vr = st.info["vec_rewards"]
                assert tuple(vr.shape) == (2, 4)
                assert torch.allclose(vr.sum(dim=1), st.reward, atol=1e-6)
                assert torch.isfinite(st.obs["obs"]).all().item()
                assert torch.isfinite(st.obs["critic"]).all().item()
                assert torch.isfinite(vr).all().item()

            rbt_cfg = deepcopy(rc["algo"]["algo_params"]["replay_batch_transform"])
            rbt_cfg["kwargs"]["fused_cuda"] = False
            tx = build_replay_batch_transform(rbt_cfg)
            assert tx is not None
            batch = {
                "obs": adapter.obs.clone(),
                "next_obs": adapter.obs.clone(),
                "critic": adapter.critic.clone(),
                "next_critic": adapter.critic.clone(),
                "actions": torch.zeros((2, spec.dof), dtype=torch.float32),
            }
            tx(batch)
            assert torch.isfinite(batch["obs"]).all().item()
            assert torch.isfinite(batch["critic"]).all().item()

            with pytest.raises(ValueError, match="requires AssetSpec\\(backend='mba'\\)"):
                TrainingRunner(
                    resolved,
                    assets=AssetSpec(backend="direct", motion_ref=ref, motion_ends=ends),
                )
        finally:
            env.close()


@pytest.mark.skipif(not _has_mjbatch(), reason="requires unilab[mujoco] (mjbatch-uni) for real CPU MBA physics")
@pytest.mark.parametrize("spec,cfg_name,xml_fn", [
    (G1, "configs/g1_unilab_mba.yaml", _make_headless_g1_xml),
    (T800, "configs/t800_unilab_mba.yaml", _make_headless_t800_xml),
])
def test_mba_replay_bootstrap_mask_failure_precedence_g1_and_t800(
    tmp_path: Path, spec, cfg_name: str, xml_fn
) -> None:
    """Verify failure precedence over clip-end truncation through real MBAWorldAdapter and replay."""
    from flashmimic.engine.unilab_mba import MBAWorldAdapter, build_mba_env_cfg, make_mba_env

    xml_path = xml_fn(tmp_path / f"{spec.name}_boot.xml")
    ref_base, ends = _make_standing_motion(xml_path, spec, clip_lengths=(32,))
    rc = load_config(cfg_name)

    def _run_case(*, at_end: bool, force_fail: bool) -> tuple[bool, bool, float, int]:
        ref = ref_base.clone()
        mba_cfg = build_mba_env_cfg(
            rc,
            robot=spec.name,
            motion_ref=ref,
            motion_ends=ends,
            xml_path=xml_path,
            allow_uniform_fallback=True,
            training=True,
            enable_dr=False,
            enable_obs_noise=False,
            reset_perturbation=False,
            seed=42,
        )
        env = make_mba_env(mba_cfg, num_envs=2, backend_type="mujoco")
        try:
            adapter = MBAWorldAdapter(env)
            cmd = env.motion_command
            # Put lane 0 at last frame (31) or mid-clip (10), lane 1 safely at frame 5.
            cmd.clip.zero_()
            cmd.frame[0] = 31 if at_end else 10
            cmd.frame[1] = 5
            if force_fail:
                target_f = int(cmd.frame[0].item())
                cmd.ref[target_f, 2] += 1.0  # > spec.root_z_error failure on lane 0 only
            adapter.units.zero_()
            adapter.step()

            # Vector-C51 replay bootstrap formula: clamp(1 - done + timeout, 0, 1).
            done_f = adapter.done.float()
            trunc_f = adapter.timeout.float()
            bootstrap = torch.clamp(1.0 - done_f + trunc_f, 0.0, 1.0)
            # Lane 1 must remain unaffected (not done, not truncated, advanced to frame 6).
            assert bool(adapter.done[1].item()) is False
            assert bool(adapter.timeout[1].item()) is False
            assert int(cmd.frame[1].item()) == 6
            return (
                bool(adapter.done[0].item()),
                bool(adapter.timeout[0].item()),
                float(bootstrap[0].item()),
                int(cmd.episode_steps[0].item()),
            )
        finally:
            env.close()

    # Case 1: end only -> done=True, timeout=True, bootstrap=1.0
    d1, t1, b1, s1 = _run_case(at_end=True, force_fail=False)
    assert (d1, t1, b1, s1) == (True, True, 1.0, 0)

    # Case 2: failure only -> done=True, timeout=False, bootstrap=0.0
    d2, t2, b2, s2 = _run_case(at_end=False, force_fail=True)
    assert (d2, t2, b2, s2) == (True, False, 0.0, 0)

    # Case 3: end + failure simultaneously -> failure takes precedence (timeout=False, bootstrap=0.0!)
    d3, t3, b3, s3 = _run_case(at_end=True, force_fail=True)
    assert (d3, t3, b3, s3) == (True, False, 0.0, 0)


@pytest.mark.skipif(not _has_mjbatch(), reason="requires unilab[mujoco] (mjbatch-uni) for real CPU MBA physics")
@pytest.mark.parametrize("spec,cfg_name,xml_fn", [
    (G1, "configs/g1_unilab_mba.yaml", _make_headless_g1_xml),
    (T800, "configs/t800_unilab_mba.yaml", _make_headless_t800_xml),
])
def test_mba_training_horizon_matches_direct_past_500_steps_g1_and_t800(
    tmp_path: Path, spec, cfg_name: str, xml_fn
) -> None:
    """Verify MBA training horizon advances cleanly past step 499 on a 620-frame clip."""
    from flashmimic.engine.unilab_mba import build_mba_env_cfg, make_mba_env

    xml_path = xml_fn(tmp_path / f"{spec.name}_long.xml")
    ref, ends = _make_standing_motion(xml_path, spec, clip_lengths=(620,))
    rc = load_config(cfg_name)
    mba_cfg = build_mba_env_cfg(
        rc,
        robot=spec.name,
        motion_ref=ref,
        motion_ends=ends,
        xml_path=xml_path,
        allow_uniform_fallback=True,
        training=True,
        enable_dr=False,
        enable_obs_noise=False,
        reset_perturbation=False,
        seed=42,
    )
    env = make_mba_env(mba_cfg, num_envs=1, backend_type="mujoco")
    try:
        env.reset()
        cmd = env.motion_command
        cmd.clip.zero_()
        cmd.frame.fill_(499)
        cmd.prev_frame.fill_(499)
        cmd.episode_steps.fill_(499)

        # Advance 5 steps across the 500-step boundary: must NOT truncate or reset!
        u = torch.zeros((1, spec.dof), dtype=torch.float32)
        for expected_step in range(500, 505):
            st = env.step(u)
            assert bool(st.terminated[0].item()) is False
            assert bool(st.truncated[0].item()) is False
            assert int(cmd.episode_steps[0].item()) == expected_step
            assert int(cmd.frame[0].item()) == expected_step

        # At the final frame (619), clip-end truncation must trigger cleanly.
        cmd.frame.fill_(619)
        st_end = env.step(u)
        assert bool(st_end.terminated[0].item()) is False
        assert bool(st_end.truncated[0].item()) is True
    finally:
        env.close()


@pytest.mark.skipif(not _has_mjbatch(), reason="requires unilab[mujoco] (mjbatch-uni) for real CPU MBA physics")
@pytest.mark.parametrize("spec,cfg_name,xml_fn", [
    (G1, "configs/g1_unilab_mba.yaml", _make_headless_g1_xml),
    (T800, "configs/t800_unilab_mba.yaml", _make_headless_t800_xml),
])
def test_mba_contact_peak_first_substep_impulse_parity_g1_and_t800(
    tmp_path: Path, spec, cfg_name: str, xml_fn
) -> None:
    """Verify solve-time contact peak parity on a 15 mm lowered standing first-substep impulse."""
    from flashmimic.engine.unilab_mba import build_mba_env_cfg, make_mba_env

    xml_path = xml_fn(tmp_path / f"{spec.name}_impulse.xml")
    # Lower standing reference root by 15 mm to induce a strong first-substep ground contact impulse.
    ref, ends = _make_standing_motion(xml_path, spec, clip_lengths=(20,), z_offset=-0.015)
    rc = load_config(cfg_name)
    act_cfg = rc["env"]["actions"]["joint_pos"]

    mba_cfg = build_mba_env_cfg(
        rc,
        robot=spec.name,
        motion_ref=ref,
        motion_ends=ends,
        xml_path=xml_path,
        allow_uniform_fallback=True,
        training=True,
        enable_dr=False,
        enable_obs_noise=False,
        reset_perturbation=False,
        seed=42,
    )
    env = make_mba_env(mba_cfg, num_envs=1, backend_type="mujoco")
    try:
        env.reset()
        cmd = env.motion_command
        # Step with zero normalized action.
        u = torch.zeros((1, spec.dof), dtype=torch.float32)
        env.step(u)
        mba_peaks = cmd.support_peak_forces[0].detach().cpu().numpy()

        # Independent native MuJoCo 4.1 solve-time contact peaks (reading d.contact right after each mj_step).
        xml_prep, _ = prepare_mjcf_xml(xml_path, act_cfg, spec=spec)
        m_ref = mj.MjModel.from_xml_string(xml_prep)
        d_ref = mj.MjData(m_ref)
        f0 = int(cmd.prev_frame[0].item())
        d_ref.qpos[:7] = ref[f0, :7].numpy()
        d_ref.qpos[7:] = ref[f0, 182 : 182 + spec.dof].numpy()
        d_ref.qvel[:] = 0.0
        mj.mj_forward(m_ref, d_ref)
        d_ref.ctrl[:] = env.joint_action.processed_actions[0].detach().cpu().numpy()

        support_bodies = cmd.support_body_names
        foot_bodies = cmd.contact_foot_bodies
        direct_peaks = np.zeros((len(support_bodies) + len(foot_bodies),), dtype=np.float32)
        for _ in range(4):
            mj.mj_step(m_ref, d_ref)
            step_f = _solve_time_world_contact_forces(m_ref, d_ref, support_bodies, foot_bodies)
            direct_peaks = np.maximum(direct_peaks, step_f)

        # Verify large non-trivial impulse occurred (> 350 N on G1, > 1000 N on T800).
        foot_direct = direct_peaks[-2:]
        foot_mba = mba_peaks[-2:]
        min_expected_n = 350.0 if spec is G1 else 1000.0
        assert float(foot_direct.min()) > min_expected_n, f"impulse too small: {foot_direct}"
        assert np.allclose(mba_peaks, direct_peaks, atol=5e-2, rtol=1e-4), (
            f"{spec.name} contact peak mismatch: MBA={foot_mba} vs Direct solve-time={foot_direct}"
        )
    finally:
        env.close()


@pytest.mark.skipif(not _has_mjbatch(), reason="requires unilab[mujoco] (mjbatch-uni) for real CPU MBA physics")
@pytest.mark.parametrize("spec,cfg_name,xml_fn", [
    (G1, "configs/g1_unilab_mba.yaml", _make_headless_g1_xml),
    (T800, "configs/t800_unilab_mba.yaml", _make_headless_t800_xml),
])
def test_mba_four_channel_and_obs_parity_with_real_production_sampler(
    tmp_path: Path, spec, cfg_name: str, xml_fn
) -> None:
    """Verify all 4 reward channels and obs parity using real production Sampling (zero doubles)."""
    from flashmimic.engine.unilab_mba import build_mba_env_cfg, make_mba_env
    from flashmimic.engine.unilab_mba.math_ops import (
        quat_angle_sq,
        quat_conj,
        quat_mul,
        quat_rotate,
        quat_rotate_inv,
        quat_to_rot6d,
        quat_to_rotmat,
        yaw_quat,
    )

    xml_path = xml_fn(tmp_path / f"{spec.name}_parity.xml")
    rc = load_config(cfg_name)
    act_cfg = rc["env"]["actions"]["joint_pos"]

    xml_prep, _ = prepare_mjcf_xml(xml_path, act_cfg, spec=spec)
    m_ref = mj.MjModel.from_xml_string(xml_prep)
    drive = extract_drive(m_ref, act_cfg, spec=spec)
    d_ref = mj.MjData(m_ref)
    body_ids = [m_ref.body(b).id for b in spec.bodies]

    n_frames = 30
    rows = np.zeros((n_frames, spec.ref_width), dtype=np.float32)
    q0 = m_ref.key("stand").qpos.copy()
    for t in range(n_frames):
        d_ref.qpos[:] = q0
        d_ref.qpos[7] += 0.03 * np.sin(0.2 * t)
        d_ref.qpos[10] += 0.04 * np.sin(0.2 * t)
        d_ref.qvel[:] = 0.0
        d_ref.qvel[6] = 0.03 * 0.2 * 50.0 * np.cos(0.2 * t)
        d_ref.qvel[9] = 0.04 * 0.2 * 50.0 * np.cos(0.2 * t)
        mj.mj_forward(m_ref, d_ref)
        for bi, bid in enumerate(body_ids):
            rows[t, 13 * bi : 13 * bi + 3] = d_ref.xpos[bid]
            rows[t, 13 * bi + 3 : 13 * bi + 7] = d_ref.xquat[bid]
        rows[t, 182 : 182 + spec.dof] = d_ref.qpos[7:]
        rows[t, 182 + spec.dof : 182 + 2 * spec.dof] = d_ref.qvel[6:]

    ref = torch.from_numpy(rows).contiguous()
    ends = np.array([n_frames], dtype=np.int64)

    # Real production Sampling (no test double!).
    real_sampler = Sampling(ref, ends, device="cpu")
    mba_cfg = build_mba_env_cfg(
        rc,
        robot=spec.name,
        motion_ref=ref,
        motion_ends=ends,
        xml_path=xml_path,
        sampler=real_sampler,
        training=True,
        enable_dr=False,
        enable_obs_noise=False,
        reset_perturbation=False,
        seed=42,
    )
    env = make_mba_env(mba_cfg, num_envs=1, backend_type="mujoco")
    try:
        env.acc_weight.fill_(1.0)
        env.reset()
        cmd = env.motion_command
        # Initialize the Direct reference rollout from the REAL frame sampled by Sampling!
        cur_f = int(cmd.frame[0].item())
        # Ensure at least 4 steps remain before clip end; if real sampler landed on the very end, resample once.
        if cur_f > n_frames - 5:
            env.reset()
            cur_f = int(cmd.frame[0].item())
        assert 0 <= cur_f < n_frames

        d_dir = mj.MjData(m_ref)
        d_dir.qpos[:7] = rows[cur_f, :7]
        d_dir.qpos[7:] = rows[cur_f, 182 : 182 + spec.dof]
        d_dir.qvel[:] = 0.0
        d_dir.qvel[6:] = rows[cur_f, 182 + spec.dof : 182 + 2 * spec.dof]
        mj.mj_forward(m_ref, d_dir)

        default_j = torch.tensor(drive[-1], dtype=torch.float32)
        scale_j = torch.tensor(drive[-2], dtype=torch.float32)
        vff_j = torch.tensor(spec.resolve_vff(act_cfg["reference_velocity_feedforward"]), dtype=torch.float32)
        p2j = torch.tensor(spec.policy_to_joint, dtype=torch.long)
        j2p = torch.tensor(spec.joint_to_policy, dtype=torch.long)

        gen = torch.Generator().manual_seed(99)
        prev_res = torch.zeros((spec.dof,), dtype=torch.float32)
        prev2_res = torch.zeros((spec.dof,), dtype=torch.float32)
        delta_buf = torch.zeros((25, 2), dtype=torch.float32)

        steps_to_run = min(4, n_frames - 1 - cur_f)
        assert steps_to_run >= 1
        for step_idx in range(steps_to_run):
            f_step = cur_f + step_idx
            u = torch.empty((1, spec.dof), dtype=torch.float32).uniform_(-0.2, 0.2, generator=gen)
            cmd_root_pos = torch.tensor(d_dir.qpos[:3], dtype=torch.float32)
            cmd_root_q = torch.tensor(d_dir.qpos[3:7], dtype=torch.float32)

            ref_q_pol = ref[f_step, 182 : 182 + spec.dof].index_select(0, p2j)
            vff_dq_pol = ref[min(f_step + 1, n_frames - 1), 182 + spec.dof : 182 + 2 * spec.dof].index_select(0, p2j)
            def_pol = default_j.index_select(0, p2j)
            sc_pol = scale_j.index_select(0, p2j)
            vf_pol = vff_j.index_select(0, p2j)
            res_pol = 2.25 * u[0] + 2.25 * (u[0] ** 3)
            phys_dir = torch.clamp((ref_q_pol - def_pol) / sc_pol + vf_pol * vff_dq_pol / sc_pol + res_pol, -20.0, 20.0)
            ctrl_dir = (def_pol + sc_pol * phys_dir).index_select(0, j2p)
            if spec.yaw_limit is not None:
                yi, ylo, yhi = spec.yaw_limit
                ctrl_dir[yi] = torch.clamp(ctrl_dir[yi], float(ylo), float(yhi))

            st = env.step(u)
            assert torch.allclose(env.joint_action.physical_action[0], phys_dir, atol=1e-6)
            assert torch.allclose(env.joint_action.processed_actions[0], ctrl_dir, atol=1e-6)

            d_dir.ctrl[:] = ctrl_dir.numpy()
            ankle_before = None
            peak_f = np.zeros((len(cmd.support_body_names) + len(cmd.contact_foot_bodies),), dtype=np.float32)
            for sub in range(4):
                if sub == 3:
                    ankle_before = torch.tensor(d_dir.qvel[6:][list(spec.ankle_joint_indices)], dtype=torch.float32)
                mj.mj_step(m_ref, d_dir)
                step_f = _solve_time_world_contact_forces(m_ref, d_dir, cmd.support_body_names, cmd.contact_foot_bodies)
                peak_f = np.maximum(peak_f, step_f)
            mj.mj_kinematics(m_ref, d_dir)
            mj.mj_comPos(m_ref, d_dir)
            mj.mj_comVel(m_ref, d_dir)

            # Verify contact peaks match solve-time Direct forces.
            assert np.allclose(cmd.support_peak_forces[0].cpu().numpy(), peak_f, atol=5e-2, rtol=1e-4)

            q_dir = torch.tensor(d_dir.qpos, dtype=torch.float32)
            v_dir = torch.tensor(d_dir.qvel, dtype=torch.float32)
            pos_dir = torch.tensor(d_dir.xpos[body_ids], dtype=torch.float32)
            rot_dir = torch.tensor(d_dir.xquat[body_ids], dtype=torch.float32)

            actor_obs = st.obs["obs"][0]
            assert torch.allclose(actor_obs[27:30], v_dir[3:6], atol=1e-5)
            qrel_dir = (q_dir[7:] - default_j).index_select(0, p2j)
            assert torch.allclose(actor_obs[30 + 9 * spec.dof : 30 + 10 * spec.dof], qrel_dir, atol=1e-5)
            assert torch.allclose(actor_obs[30 + 29 * spec.dof : 30 + 30 * spec.dof], phys_dir, atol=1e-6)

            next_f = min(f_step + 1, n_frames - 1)
            goal_off = 120 + 31 * spec.dof
            cur_ref_next = ref[next_f]
            inv_y = quat_conj(yaw_quat(cur_ref_next[3:7], 1.0))
            goal_parts = []
            for off in (1, 2, 3, 5, 8, 12, 18, 26, 37, 50):
                g_row = ref[min(next_f + off, n_frames - 1)]
                xyz = quat_rotate(inv_y, g_row[:3] - cur_ref_next[:3])
                rot6 = quat_to_rot6d(quat_mul(inv_y, g_row[3:7]))
                lin_b = quat_rotate_inv(g_row[3:7], g_row[7:10])
                ang_b = quat_rotate_inv(g_row[3:7], g_row[10:13])
                jpos_g = g_row[182 : 182 + spec.dof].index_select(0, p2j)
                jvel_g = 0.1 * g_row[182 + spec.dof : 182 + 2 * spec.dof].index_select(0, p2j)
                goal_parts.append(torch.cat((xyz, rot6, lin_b, ang_b, jpos_g, jvel_g), dim=0))
            goal_dir = torch.cat(goal_parts, dim=0)
            assert torch.allclose(actor_obs[goal_off : goal_off + spec.goal_dim], goal_dir, atol=1e-5)

            critic_obs = st.obs["critic"][0]
            assert torch.allclose(critic_obs[: spec.goal_dim], goal_dir, atol=1e-5)
            root_mat_dir = quat_to_rotmat(q_dir[3:7])
            anc_pos_dir = (cur_ref_next[:3] - q_dir[:3]) @ root_mat_dir
            assert torch.allclose(critic_obs[spec.goal_dim : spec.goal_dim + 3], anc_pos_dir, atol=1e-5)

            # Verify ALL 4 reward channels explicitly against Direct equations!
            drift = pos_dir[0] - ref[f_step, :3]
            if step_idx == 0:
                disp_err = torch.zeros((2,), dtype=torch.float32)
                delta_buf[:] = drift[:2]
            else:
                disp_err = drift[:2] - delta_buf[0]
                delta_buf = torch.cat((delta_buf[1:], drift[:2].unsqueeze(0)), dim=0)
            root_sq = quat_angle_sq(rot_dir[0], ref[f_step, 3:7])
            drift_sq = float(drift.square().sum().item())
            drift_c = float(np.sqrt(drift_sq + 1.0e-5) - 3.1622777e-3)
            ang_c = float(np.sqrt(float(root_sq.item()) + 2.5e-5) - 5.0e-3)
            vel0_xy = torch.tensor(d_dir.qvel[:2], dtype=torch.float32)
            expected_ch0 = 0.02 * (
                np.exp(-drift_sq / 0.09)
                + np.exp(-float(root_sq.item()) / 0.16)
                + np.exp(-float((vel0_xy - ref[f_step, 7:9]).square().sum().item()) / 0.0625)
                + np.exp(-float(disp_err.square().sum().item()) / 0.04)
                + 1.2 * (0.5 * np.exp(-drift_c / 0.06) + 0.5 * np.exp(-drift_sq / 0.0064))
                + 0.8 * np.exp(-float(drift[2].square().item()) / 0.001225)
                + 1.0 * (0.5 * np.exp(-ang_c / 0.045) + 0.5 * np.exp(-float(root_sq.item()) / 0.0036))
            )

            # Channel 1 (whole-body, local keypoints, velocities & dual_ee fine terms)
            nb = len(spec.bodies)
            ref_b = ref[f_step, : 13 * nb].reshape(nb, 13)
            heading_dir = yaw_quat(quat_mul(cmd_root_q, quat_conj(ref[f_step, 3:7])), 0.5)
            anchor_dir = torch.stack((cmd_root_pos[0], cmd_root_pos[1], ref[f_step, 2]), dim=0)
            rel_pos_ref = quat_rotate(heading_dir.unsqueeze(0).expand(nb, -1), ref_b[:, :3] - ref[f_step, :3].unsqueeze(0))
            ep_dir = float((anchor_dir.unsqueeze(0) + rel_pos_ref - pos_dir).square().sum(dim=-1).mean().item())
            t_q_dir = quat_mul(heading_dir.unsqueeze(0).expand(nb, -1), ref_b[:, 3:7])
            er_dir = float(quat_angle_sq(t_q_dir, rot_dir).mean().item())
            r_bpos = 0.3 * np.exp(-ep_dir / 0.09) + 0.7 * np.exp(-ep_dir / (0.105 ** 2))
            r_bori = 0.3 * np.exp(-er_dir / 0.16) + 0.7 * np.exp(-er_dir / (0.15 ** 2))

            head_i, kl_i, kr_i, fl_i, fr_i, el_i, er_i, wl_i, wr_i = spec.body_role_indices
            rotm_rob = quat_to_rotmat(rot_dir)
            rotm_ref = quat_to_rotmat(ref_b[:, 3:7])
            head_off = torch.zeros((nb, 3), dtype=torch.float32)
            head_off[head_i] = torch.tensor(spec.head_spec[1], dtype=torch.float32)
            loc_a = (pos_dir - pos_dir[:1] + (rotm_rob @ head_off.unsqueeze(-1)).squeeze(-1)) @ rotm_rob[0]
            loc_b = (ref_b[:, :3] - ref_b[:1, :3] + (rotm_ref @ head_off.unsqueeze(-1)).squeeze(-1)) @ rotm_ref[0]
            pts_7 = torch.tensor([head_i, wl_i, wr_i, kl_i, kr_i, fl_i, fr_i], dtype=torch.long)
            narrow_7 = torch.tensor([0.1, 0.075, 0.075, 0.1, 0.1, 0.075, 0.075], dtype=torch.float32).square()
            err_7 = (loc_a - loc_b).index_select(0, pts_7).square().sum(dim=-1)
            r_7pt = 2.0 * float((0.3 * torch.exp(-err_7 / 0.09) + 0.7 * torch.exp(-err_7 / narrow_7)).mean().item())

            dist_idx = torch.tensor([fl_i, fr_i, wl_i, wr_i], dtype=torch.long)
            prox_idx = torch.tensor([kl_i, kr_i, el_i, er_i], dtype=torch.long)
            da_seg = loc_a.index_select(0, dist_idx) - loc_a.index_select(0, prox_idx)
            db_seg = loc_b.index_select(0, dist_idx) - loc_b.index_select(0, prox_idx)
            r_cos = 0.5 + 0.5 * float(torch.nn.functional.cosine_similarity(da_seg, db_seg, dim=-1).mean().item())

            lin_vel_dir = np.zeros((nb, 3), dtype=np.float32)
            ang_vel_dir = np.zeros((nb, 3), dtype=np.float32)
            vel6_tmp = np.zeros(6, dtype=np.float64)
            for bi, bid in enumerate(body_ids):
                mj.mj_objectVelocity(m_ref, d_dir, mj.mjtObj.mjOBJ_XBODY, bid, vel6_tmp, 0)
                ang_vel_dir[bi] = vel6_tmp[:3]
                lin_vel_dir[bi] = vel6_tmp[3:6]
            r_blin = float(torch.exp(-(torch.from_numpy(lin_vel_dir) - ref_b[:, 7:10]).square().sum(dim=-1).mean() / 1.0).item())
            r_bang = float(torch.exp(-(torch.from_numpy(ang_vel_dir) - ref_b[:, 10:13]).square().sum(dim=-1).mean() / (3.14 ** 2)).item())

            # dual_ee fine body/EE/joint terms
            rel_p = pos_dir[1:] - pos_dir[:1]
            rel_t = ref_b[1:, :3] - ref_b[:1, :3]
            d_wrel = (rel_p - rel_t).square().sum(dim=-1)
            d_wrel_c = torch.sqrt(d_wrel + 4.0e-6) - 2.0e-3
            r_wrel_f = 1.2 * float((0.5 * torch.exp(-d_wrel_c / 0.020) + 0.5 * torch.exp(-d_wrel / 0.000625)).mean().item())
            d_loc = (rel_p @ rotm_rob[0] - rel_t @ rotm_ref[0]).square().sum(dim=-1)
            d_loc_c = torch.sqrt(d_loc + 4.0e-6) - 2.0e-3
            r_loc_f = 0.8 * float((0.5 * torch.exp(-d_loc_c / 0.020) + 0.5 * torch.exp(-d_loc / 0.000625)).mean().item())
            ori_w = (3.0 - (rotm_rob[1:] * rotm_ref[1:]).sum(dim=(-2, -1))).clamp_min(0.0)
            ow_c = torch.sqrt(ori_w + 2.5e-5) - 5.0e-3
            r_ori_f = 1.2 * float((0.5 * torch.exp(-ow_c / 0.050) + 0.5 * torch.exp(-ori_w / 0.0049)).mean().item())
            ee_idx = torch.tensor([fl_i - 1, fr_i - 1, wl_i - 1, wr_i - 1], dtype=torch.long)
            d_ee = d_wrel.index_select(0, ee_idx)
            d_ee_c = torch.sqrt(d_ee + 4.0e-6) - 2.0e-3
            r_ee_m = 1.2 * float((0.5 * torch.exp(-d_ee_c / 0.080) + 0.5 * torch.exp(-d_ee / 0.0025)).mean().item())
            dq_err2 = (q_dir[7:] - ref[f_step, 182 : 182 + spec.dof]).square()
            dq_c = torch.sqrt(dq_err2 + 2.5e-5) - 5.0e-3
            r_jpos_f = 1.3 * float((0.35 * torch.exp(-dq_err2 / 0.0225) + 0.65 * torch.exp(-dq_c / 0.035)).mean().item())
            r_jvel_f = 0.3 * float(torch.exp(-(v_dir[6:] - ref[f_step, 182 + spec.dof : 182 + 2 * spec.dof]).square() / 2.25).mean().item())
            expected_ch1 = 0.02 * (
                r_bpos + r_bori + r_7pt + r_cos + r_blin + r_bang
                + r_wrel_f + r_loc_f + r_ori_f + r_ee_m + r_jpos_f + r_jvel_f
            )

            # Channel 2 (feet): standing clip has feet below swing_z_min -> clearance penalty == 0;
            # swing-gated ankle acceleration uses exp(-||ref_foot_vel||^2 / 0.64) * ||ankle_acc||^2.
            ankle_after = torch.tensor(d_dir.qvel[6:][list(spec.ankle_joint_indices)], dtype=torch.float32)
            ankle_acc = ((ankle_after - ankle_before) / 0.005).reshape(2, 2)
            ref_fl_v = ref_b[fl_i, 7:10]
            ref_fr_v = ref_b[fr_i, 7:10]
            gl = float(torch.exp(-ref_fl_v.square().sum() / 0.64).item())
            gr = float(torch.exp(-ref_fr_v.square().sum() / 0.64).item())
            feet_acc_val = gl * float(ankle_acc[0].square().sum().item()) + gr * float(ankle_acc[1].square().sum().item())
            expected_ch2 = 0.02 * (-2.5e-6 * feet_acc_val)

            # Channel 3 (regularizers): action rate + acc + reference-aware joint limits
            d_res = res_pol - prev_res
            a_res = d_res - prev_res + prev2_res
            reg_rate = 1.35 * (-0.02 * float(d_res.square().sum().item()))
            reg_acc = 1.35 * (-0.025 * float(a_res.square().sum().item())) if step_idx >= 2 else 0.0
            lo_j = cmd.joint_limits_lo
            hi_j = cmd.joint_limits_hi
            mid = 0.5 * (lo_j + hi_j)
            half = 0.5 * (hi_j - lo_j) * 0.9
            ref_q_j = ref[f_step, 182 : 182 + spec.dof]
            eff_lo = torch.maximum(lo_j + 0.02, torch.minimum(mid - half, ref_q_j - 0.03))
            eff_hi = torch.minimum(hi_j - 0.02, torch.maximum(mid + half, ref_q_j + 0.03))
            q_j = q_dir[7:]
            jlim_pen = float(((eff_lo - q_j).relu() + (q_j - eff_hi).relu()).sum().item())
            expected_ch3 = 0.02 * (reg_rate + reg_acc - 10.0 * jlim_pen)

            vr_out = st.info["vec_rewards"][0]
            assert float(vr_out[0].item()) == pytest.approx(expected_ch0, abs=1e-5)
            assert float(vr_out[1].item()) == pytest.approx(expected_ch1, abs=1e-5)
            assert float(vr_out[2].item()) == pytest.approx(expected_ch2, abs=1e-5)
            assert float(vr_out[3].item()) == pytest.approx(expected_ch3, abs=1e-5)
            assert float(vr_out.sum().item()) == pytest.approx(float(st.reward[0].item()), abs=1e-6)

            prev2_res = prev_res.clone()
            prev_res = res_pol.clone()
            assert cmd_root_pos.shape == (3,) and cmd_root_q.shape == (4,)
    finally:
        env.close()


@pytest.mark.skipif(not _has_mjbatch(), reason="requires unilab[mujoco] (mjbatch-uni) for real CPU MBA physics")
@pytest.mark.parametrize("spec,cfg_name,xml_fn", [
    (G1, "configs/g1_unilab_mba.yaml", _make_headless_g1_xml),
    (T800, "configs/t800_unilab_mba.yaml", _make_headless_t800_xml),
])
def test_mba_plant_transmission_contact_sensor_and_dr_geom_guards(
    tmp_path: Path, spec, cfg_name: str, xml_fn
) -> None:
    """Verify swapped actuator joints, missing floor, misbound sensors, and missing DR geoms fail loudly."""
    from flashmimic.engine.unilab_mba import all_contact_sensor_name, build_mba_env_cfg, ground_contact_sensor_name

    base_xml = xml_fn(tmp_path / f"{spec.name}_clean.xml")
    ref, ends = _make_standing_motion(base_xml, spec, clip_lengths=(8,))
    rc = load_config(cfg_name)

    # 1. Swapped actuator joint attributes -> rejected by compiled extract_drive transmission check.
    swapped_xml = tmp_path / f"{spec.name}_swapped.xml"
    root = ET.parse(base_xml).getroot()
    act_el = root.find("actuator")
    assert act_el is not None and len(act_el) >= 2
    j0 = act_el[0].get("joint")
    j1 = act_el[1].get("joint")
    act_el[0].set("joint", j1)
    act_el[1].set("joint", j0)
    swapped_xml.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    with pytest.raises(ValueError, match="plant"):
        build_mba_env_cfg(
            rc,
            robot=spec.name,
            motion_ref=ref,
            motion_ends=ends,
            xml_path=swapped_xml,
            allow_uniform_fallback=True,
            training=True,
        )

    # 2. Renamed floor geom -> refuses to silently emit 0 N contact forces.
    no_floor_xml = tmp_path / f"{spec.name}_no_floor.xml"
    root_nf = ET.parse(base_xml).getroot()
    floor_g = root_nf.find(".//geom[@name='floor']")
    assert floor_g is not None
    floor_g.set("name", "ground")
    no_floor_xml.write_text(ET.tostring(root_nf, encoding="unicode"), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required 'floor' geom"):
        build_mba_env_cfg(
            rc,
            robot=spec.name,
            motion_ref=ref,
            motion_ends=ends,
            xml_path=no_floor_xml,
            allow_uniform_fallback=True,
            training=True,
        )

    # 3. Missing configured DR collision/friction geom -> refuses to silently drop startup_friction.
    bad_geom_xml = tmp_path / f"{spec.name}_bad_geom.xml"
    root_bg = ET.parse(base_xml).getroot()
    target_geom = rc["env"]["scene"]["entities"]["robot"]["geom_names"][0]
    g_el = root_bg.find(f".//geom[@name='{target_geom}']")
    assert g_el is not None
    g_el.set("name", f"{target_geom}_renamed")
    bad_geom_xml.write_text(ET.tostring(root_bg, encoding="unicode"), encoding="utf-8")
    with pytest.raises(ValueError, match="collision/friction geom"):
        build_mba_env_cfg(
            rc,
            robot=spec.name,
            motion_ref=ref,
            motion_ends=ends,
            xml_path=bad_geom_xml,
            allow_uniform_fallback=True,
            training=True,
            enable_dr=True,
        )

    # 4. Pre-existing pelvis-bound <contact> sensor under reserved left-foot name -> rejected loudly!
    foot_sensor = all_contact_sensor_name(spec.resolved_contact_foot_bodies[0])
    pelvis_body = spec.bodies[0]
    misbound_xml = tmp_path / f"{spec.name}_misbound_sensor.xml"
    root_mb = ET.parse(base_xml).getroot()
    sens_mb = root_mb.find("sensor")
    if sens_mb is None:
        sens_mb = ET.SubElement(root_mb, "sensor")
    ET.SubElement(
        sens_mb,
        "contact",
        {"name": foot_sensor, "body1": pelvis_body, "data": "force", "reduce": "netforce"},
    )
    misbound_xml.write_text(ET.tostring(root_mb, encoding="unicode"), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible pre-existing <contact> sensor"):
        build_mba_env_cfg(
            rc,
            robot=spec.name,
            motion_ref=ref,
            motion_ends=ends,
            xml_path=misbound_xml,
            allow_uniform_fallback=True,
            training=True,
        )

    # 5. Pre-existing non-contact <framepos> sensor under reserved left-foot name -> rejected loudly!
    framepos_xml = tmp_path / f"{spec.name}_framepos_sensor.xml"
    root_fp = ET.parse(base_xml).getroot()
    sens_fp = root_fp.find("sensor")
    if sens_fp is None:
        sens_fp = ET.SubElement(root_fp, "sensor")
    ET.SubElement(
        sens_fp,
        "framepos",
        {"name": foot_sensor, "objtype": "body", "objname": pelvis_body},
    )
    framepos_xml.write_text(ET.tostring(root_fp, encoding="unicode"), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible pre-existing <framepos> sensor"):
        build_mba_env_cfg(
            rc,
            robot=spec.name,
            motion_ref=ref,
            motion_ends=ends,
            xml_path=framepos_xml,
            allow_uniform_fallback=True,
            training=True,
        )

    # 6. Pre-existing misbound ground contact sensor under reserved ground name -> rejected loudly!
    ground_sensor = ground_contact_sensor_name(pelvis_body)
    bad_ground_xml = tmp_path / f"{spec.name}_bad_ground_sensor.xml"
    root_bg_s = ET.parse(base_xml).getroot()
    sens_bg = root_bg_s.find("sensor")
    if sens_bg is None:
        sens_bg = ET.SubElement(root_bg_s, "sensor")
    ET.SubElement(
        sens_bg,
        "contact",
        {"name": ground_sensor, "body1": pelvis_body, "data": "force", "reduce": "netforce"},
    )
    bad_ground_xml.write_text(ET.tostring(root_bg_s, encoding="unicode"), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible pre-existing <contact> sensor"):
        build_mba_env_cfg(
            rc,
            robot=spec.name,
            motion_ref=ref,
            motion_ends=ends,
            xml_path=bad_ground_xml,
            allow_uniform_fallback=True,
            training=True,
        )


@pytest.mark.skipif(not _has_mjbatch(), reason="requires unilab[mujoco] (mjbatch-uni) for real CPU MBA physics")
@pytest.mark.parametrize("spec,cfg_name,task_name,xml_fn", [
    (G1, "configs/g1_unilab_mba.yaml", "FlashMimicMBAG1Tracking", _make_headless_g1_xml),
    (T800, "configs/t800_unilab_mba.yaml", "FlashMimicMBAT800Tracking", _make_headless_t800_xml),
])
def test_mba_registry_validation_and_prototype_sampler_binding(
    tmp_path: Path, spec, cfg_name: str, task_name: str, xml_fn
) -> None:
    """Verify registry.make strict config checks, strict bool fallback, and two-stage sampler binding."""
    from unilab.base import registry

    import flashmimic.registration  # noqa: F401
    from flashmimic.engine.unilab_mba import build_mba_env_cfg, make_mba_env

    xml_path = xml_fn(tmp_path / f"{spec.name}_reg.xml")
    ref, ends = _make_standing_motion(xml_path, spec, clip_lengths=(10, 10))
    rc = load_config(cfg_name)

    # 1. Core-configured preset WITHOUT core_index and WITHOUT allow_uniform_fallback=True must fail closed!
    with pytest.raises(ValueError, match="source_core_index"):
        registry.make(
            task_name,
            sim_backend="mujoco",
            num_envs=1,
            env_cfg_override={
                "run_config": rc,
                "motion_ref": ref,
                "motion_ends": ends,
                "xml_path": str(xml_path),
            },
        )

    # 1b. Non-boolean allow_uniform_fallback ('false', '0', 1) must be rejected at all public boundaries!
    for bad_flag in ("false", "0", 1):
        with pytest.raises(ValueError, match="allow_uniform_fallback must be a strict bool"):
            registry.make(
                task_name,
                sim_backend="mujoco",
                num_envs=1,
                env_cfg_override={
                    "run_config": rc,
                    "motion_ref": ref,
                    "motion_ends": ends,
                    "xml_path": str(xml_path),
                    "allow_uniform_fallback": bad_flag,
                },
            )
        with pytest.raises(ValueError, match="allow_uniform_fallback must be a strict bool"):
            build_mba_env_cfg(
                rc,
                robot=spec.name,
                motion_ref=ref,
                motion_ends=ends,
                xml_path=xml_path,
                allow_uniform_fallback=bad_flag,  # type: ignore[arg-type]
            )

    # 2. Invalid wrapper/mapping/JSON configs must be rejected identically to YAML.
    other_robot = T800.name if spec is G1 else G1.name
    bad_configs = [
        {"robot": other_robot, "config": deepcopy(rc)},
        (lambda d: (d["env"]["actions"]["joint_pos"].__setitem__("actuator_names", list(reversed(spec.joints))), d)[1])(deepcopy(rc)),
        (lambda d: (d["env"]["actions"]["joint_pos"]["scale"].__setitem__(spec.joints[0], -0.25), d)[1])(deepcopy(rc)),
        (lambda d: (d["flashmimic"].__setitem__("engine", "flashmimic.engine"), d)[1])(deepcopy(rc)),
        (lambda d: (d["training"].__setitem__("unknown_key", 123), d)[1])(deepcopy(rc)),
        (lambda d: (d["flashmimic"].__setitem__("motion_table_storage", "cpu_pinned"), d)[1])(deepcopy(rc)),
    ]
    for idx, bad in enumerate(bad_configs):
        with pytest.raises(ValueError):
            registry.make(
                task_name,
                sim_backend="mujoco",
                num_envs=1,
                env_cfg_override={
                    "run_config": bad,
                    "motion_ref": ref,
                    "motion_ends": ends,
                    "xml_path": str(xml_path),
                    "allow_uniform_fallback": True,
                },
            )
        # Also test JSON file path input.
        if idx == 0:
            jpath = tmp_path / f"bad_wrap_{spec.name}.json"
            jpath.write_text(json.dumps(bad), encoding="utf-8")
            with pytest.raises(ValueError):
                registry.make(
                    task_name,
                    sim_backend="mujoco",
                    num_envs=1,
                    env_cfg_override={
                        "run_config": str(jpath),
                        "motion_ref": ref,
                        "motion_ends": ends,
                        "xml_path": str(xml_path),
                        "allow_uniform_fallback": True,
                    },
                )

    # 3. Binding a SHA-256-verified core_index + corpus_clip_ids constructs real PrototypeCriticalSampling!
    core_path = tmp_path / f"{spec.name}_core.json"
    core_path.write_text(json.dumps({"eligible": [101, 202], "core": [101]}), encoding="utf-8")
    core_sha = _sha256_file(core_path)
    rc_core = deepcopy(rc)
    rc_core["flashmimic"]["source_core_index"] = str(core_path)
    rc_core["flashmimic"]["source_core_sha256"] = core_sha

    env = registry.make(
        task_name,
        sim_backend="mujoco",
        num_envs=2,
        env_cfg_override={
            "run_config": rc_core,
            "motion_ref": ref,
            "motion_ends": ends,
            "xml_path": str(xml_path),
            "corpus_clip_ids": [101, 202],
            "seed": 42,
        },
    )
    try:
        assert isinstance(env.sampler, PrototypeCriticalSampling)
        env.reset()
        st = env.step(torch.zeros((2, spec.dof), dtype=torch.float32))
        assert torch.isfinite(st.obs["obs"]).all().item()
    finally:
        env.close()

    # 4. Two-stage API: build_mba_env_cfg() with default preset num_envs (6144) followed by
    #    make_mba_env(..., num_envs=2) must reconcile PrototypeCriticalSampling lanes to 2 cleanly!
    two_stage_cfg = build_mba_env_cfg(
        rc_core,
        robot=spec.name,
        motion_ref=ref,
        motion_ends=ends,
        xml_path=xml_path,
        corpus_clip_ids=[101, 202],
        seed=42,
    )
    two_stage_env = make_mba_env(two_stage_cfg, num_envs=2, backend_type="mujoco")
    try:
        assert isinstance(two_stage_env.sampler, PrototypeCriticalSampling)
        assert int(two_stage_env.sampler.critical.shape[0]) == 2
        two_stage_env.reset()
        st2 = two_stage_env.step(torch.zeros((2, spec.dof), dtype=torch.float32))
        assert torch.isfinite(st2.obs["obs"]).all().item()
    finally:
        two_stage_env.close()


def test_mba_fail_fast_cuda_guard_before_world_construction(tmp_path: Path) -> None:
    """Verify TrainingRunner.run() with default FlashSAC fails fast on CPU before building the MBA world."""
    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this host")

    rc = load_config("configs/g1_unilab_mba.yaml")
    resolved = validate_training_config(rc, allow_uniform_fallback=True, require_runnable=True)
    bad_assets = AssetSpec(
        backend="mba",
        mba_sim_backend="mujoco",
        motion_store_dir=tmp_path / "does_not_exist",
        motion_manifest_path=tmp_path / "does_not_exist" / "manifest.json",
    )
    # Test both implicit MBA AssetSpec AND explicit build_mba_world_factory(assets).
    for runner in (
        TrainingRunner(resolved, assets=bad_assets),
        TrainingRunner(resolved, world_factory=build_mba_world_factory(bad_assets)),
    ):
        with pytest.raises(RuntimeError, match="NVIDIA CUDA GPU") as exc_info:
            runner.run(max_updates=1, output_dir=tmp_path / "out")
        msg = str(exc_info.value)
        assert "flashmimic-eval --device cpu" in msg
        assert "--sim-backend mujoco' with flashmimic-eval" not in msg


@pytest.mark.skipif(not _has_mjbatch(), reason="requires unilab[mujoco] (mjbatch-uni) for real CPU MBA physics")
def test_mba_real_learner_save_run_artifacts_export_and_cpu_eval_compat(tmp_path: Path) -> None:
    """Verify real learner save_run_artifacts round-trip, G1 ONNX export, CPU eval, and G1-only deploy guard."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort

    from flashmimic.engine.unilab_mba import build_mba_env_cfg, make_mba_env

    for spec, cfg_name, xml_fn, num_support in (
        (G1, "configs/g1_unilab_mba.yaml", _make_headless_g1_xml, 18),
        (T800, "configs/t800_unilab_mba.yaml", _make_headless_t800_xml, 21),
    ):
        xml_path = xml_fn(tmp_path / f"{spec.name}_art.xml")
        ref, ends = _make_standing_motion(xml_path, spec, clip_lengths=(8,))
        rc = load_config(cfg_name)
        rc["training"]["use_amp"] = False
        rc["algo"]["critic_hidden_dim"] = 64
        rc["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=1)
        rc["algo"]["algo_params"]["critic_num_blocks"] = 1
        rc["algo"]["algo_params"]["use_compile"] = False
        rc["algo"]["algo_params"]["compile_full_objectives"] = False
        rc["algo"]["algo_params"]["use_learner_cuda_graph"] = False
        rc["algo"]["algo_params"]["use_whole_cycle_cuda_graph"] = False
        rc["algo"]["algo_params"]["dp_whole_cycle_cuda_graph"] = False

        mba_cfg = build_mba_env_cfg(
            rc,
            robot=spec.name,
            motion_ref=ref,
            motion_ends=ends,
            xml_path=xml_path,
            allow_uniform_fallback=True,
            training=False,
            enable_dr=False,
            enable_obs_noise=False,
            reset_perturbation=False,
            seed=7,
        )
        env = make_mba_env(mba_cfg, num_envs=1, backend_type="mujoco")
        try:
            obs_dict, _ = env.reset()
            live_obs = obs_dict["obs"].clone()
            assert tuple(live_obs.shape) == (1, spec.actor_dim)
        finally:
            env.close()

        # Construct real SonicFlashSACLearner on CPU and save via real save_run_artifacts!
        torch.manual_seed(7)
        learner = make_learner(
            rc, critic_dim=spec.critic_dim(num_support), obs_dim=spec.actor_dim, spec=spec, device="cpu"
        )
        resolved = validate_training_config(rc, allow_uniform_fallback=True, require_runnable=True)
        snap = ClockSnapshot(
            progress_clock="updates",
            progress=0.1,
            env_steps=50,
            critic_updates=100,
            actor_updates=100,
            pure_train_elapsed_s=1.0,
            total_env_steps=50,
            total_critic_updates=100,
            total_actor_updates=100,
            total_collection_calls=50,
            fps=200.0,
            ups=100.0,
        )
        swa_states = [
            {k: v.detach().cpu().clone() for k, v in learner.actor.state_dict().items()},
            {k: v.detach().cpu().clone() for k, v in learner.actor.state_dict().items()},
        ]
        art_dir = tmp_path / f"art_{spec.name}"
        saved = save_run_artifacts(
            art_dir, resolved, snap, learner=learner, swa_actor_states=swa_states
        )
        ema_pt = Path(saved["ema_checkpoint"])
        swa_pt = Path(saved["swa_checkpoint"])
        final_pt = Path(saved["final_checkpoint"])
        assert ema_pt.is_file() and swa_pt.is_file() and final_pt.is_file()

        # Verify checkpoint restoration for EMA, SWA, and final.
        from flashmimic.robots import from_cfg as _from_cfg

        for pt in (ema_pt, swa_pt, final_pt):
            loaded = load_actor_checkpoint(pt, device="cpu")
            assert _from_cfg(loaded.config) is spec
            act_out = loaded.deterministic_action(live_obs)
            assert tuple(act_out.shape) == (1, spec.dof) and torch.isfinite(act_out).all().item()

        # Prepare a real 8-frame standing clip store and run flashmimic-eval + check_eval.py.
        clip_dir = tmp_path / f"eval_store_{spec.name}" / "clips"
        clip_dir.mkdir(parents=True, exist_ok=True)
        m = mj.MjModel.from_xml_path(str(xml_path))
        d = mj.MjData(m)
        d.qpos[:] = m.key("stand").qpos
        mj.mj_forward(m, d)
        bids = [m.body(b).id for b in spec.bodies]
        clip_npz = clip_dir / "000000.npz"
        np.savez(
            clip_npz,
            fps=np.asarray(50, dtype=np.int32),
            body_pos_w=np.tile(d.xpos[bids].astype(np.float32)[None], (8, 1, 1)),
            body_quat_w=np.tile(d.xquat[bids].astype(np.float32)[None], (8, 1, 1)),
            body_lin_vel_w=np.zeros((8, len(spec.bodies), 3), dtype=np.float32),
            body_ang_vel_w=np.zeros((8, len(spec.bodies), 3), dtype=np.float32),
            joint_pos=np.tile(d.qpos[7:].astype(np.float32)[None], (8, 1)),
            joint_vel=np.zeros((8, spec.dof), dtype=np.float32),
        )
        manifest_path = tmp_path / f"eval_store_{spec.name}" / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "schema": "unilab.sonic.motion",
                    "version": 1,
                    "fps": 50,
                    "joint_order": list(spec.joints),
                    "body_order": list(spec.bodies),
                    "clips": [
                        {
                            "id": "stand_0",
                            "path": "clips/000000.npz",
                            "num_frames": 8,
                            "fps": 50,
                            "sha256": _sha256_file(clip_npz),
                            "has_smpl": False,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        eval_out = tmp_path / f"eval_out_{spec.name}"
        assert (
            cli_evaluate.main(
                [
                    "--checkpoint",
                    str(ema_pt),
                    "--manifest",
                    str(manifest_path),
                    "--xml-path",
                    str(xml_path),
                    "--protocol",
                    "supermimic",
                    "--device",
                    "cpu",
                    "--output-dir",
                    str(eval_out),
                ]
            )
            == 0
        )
        eval_summary = eval_out / "eval_summary.json"
        assert eval_summary.is_file()
        ce = subprocess.run(
            [sys.executable, str(CHECK_EVAL), str(eval_summary), "--require-pd-aligned"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ce.returncode == 0, ce.stdout + ce.stderr
        assert json.loads(ce.stdout)["ok"] is True

        # G1 exports to ONNX and passes Gate 1 parity; T800 preserves the explicit G1-only deploy guard.
        export_dir = tmp_path / f"onnx_{spec.name}"
        if spec is G1:
            assert cli_export.main(["--checkpoint", str(ema_pt), "--output-dir", str(export_dir)]) == 0
            onnx_path = export_dir / "exported" / "policy.onnx"
            assert onnx_path.is_file()
            loaded_ema = load_actor_checkpoint(ema_pt, device="cpu")
            torch_act = loaded_ema.deterministic_action(live_obs).numpy()
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            onnx_out = sess.run(None, {sess.get_inputs()[0].name: live_obs.numpy()})[0]
            assert np.max(np.abs(onnx_out - torch_act)) < 1e-5
        else:
            with pytest.raises((ValueError, SystemExit)):
                rc_exp = cli_export.main(["--checkpoint", str(ema_pt), "--output-dir", str(export_dir)])
                if rc_exp != 0:
                    raise ValueError("T800 G1-only export guard rejected export")


@pytest.mark.parametrize("robot", ["g1", "t800"])
@pytest.mark.parametrize("placement", ["flashmimic", "env"])
@pytest.mark.parametrize(
    "hook_key,hook_val",
    [
        ("hardware_dr", {"enabled": True}),
        ("acceleration_gate", {"enabled": True, "mode": "tight"}),
        ("physics_feasible_dr", {"enabled": True}),
        ("excitation_sampling", {"enabled": True}),
        ("upper_body_lead", {"enabled": True}),
    ],
)
def test_mba_rejects_direct_only_ported_hooks_fail_closed(
    tmp_path: Path, robot: str, placement: str, hook_key: str, hook_val: dict[str, object]
) -> None:
    """P1-5: Direct-only hooks fail closed under BOTH flashmimic.* and env.* on BOTH G1 and T800 MBA."""
    import yaml
    from flashmimic.cli import train as train_cli

    cfg = load_config(REPO_ROOT / "configs" / f"{robot}_unilab_mba.yaml")

    # Clean resolved MBA document (including T800!) must pass standalone check_contract.py even with --base-config!
    clean_yaml = tmp_path / f"clean_{robot}_{placement}_{hook_key}.yaml"
    clean_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    proc_clean = subprocess.run(
        [
            sys.executable,
            str(CHECK_CONTRACT),
            "config",
            str(clean_yaml),
            "--base-config",
            str(REPO_ROOT / "configs" / "base.yaml"),
            "--allow-uniform-fallback",
            "--require-runnable",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_clean.returncode == 0, f"Clean resolved {robot} MBA failed check_contract:\n{proc_clean.stdout}\n{proc_clean.stderr}"

    cfg[placement][hook_key] = hook_val
    with pytest.raises(ValueError, match=hook_key):
        validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)

    bad_yaml = tmp_path / f"bad_mba_{robot}_{placement}_{hook_key}.yaml"
    bad_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Public --validate-only CLI must also fail closed.
    rc_cli = train_cli.main(
        [
            "--config",
            str(bad_yaml),
            "--allow-uniform-fallback",
            "--output-dir",
            str(tmp_path / f"out_{robot}_{placement}_{hook_key}"),
            "--validate-only",
        ]
    )
    assert rc_cli != 0

    proc = subprocess.run(
        [
            sys.executable,
            str(CHECK_CONTRACT),
            "config",
            str(bad_yaml),
            "--base-config",
            str(REPO_ROOT / "configs" / "base.yaml"),
            "--allow-uniform-fallback",
            "--require-runnable",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert hook_key in combined, f"Expected {hook_key} error for {robot}/{placement}, got:\n{combined}"
    assert "joint" not in combined.lower() or hook_key in combined
