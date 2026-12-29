"""UniLab 1.7.0 Manager-Based Architecture (MBA) environment for FlashMimic.

Wraps the exact FlashMimic whole-body humanoid motion tracking contract (Unitree G1 29-DoF
& EngineAI T800 25-DoF, 1.0 s 10-frame multi-scale lookahead, cubic reference-residual
decoder with per-joint VFF, 4-channel Vector-C51 rewards, Contact-Shock History Critic,
unified terminations, and startup/interval domain randomization) inside standard UniLab
1.7.0 ``ManagerBasedRLEnv`` / ``ManagerBasedRLEnvCfg`` with all six managers:

  - ``CommandManager`` (``FlashMimicMotionCommand``)
  - ``ActionManager`` (``ReferenceResidualJointPositionAction``)
  - ``ObservationManager`` (``actor`` + ``critic`` groups with history & noise)
  - ``RewardManager`` (all FlashMimic terms + exact 4-channel Vector-C51 aggregation)
  - ``TerminationManager`` (``time_out``, ``supermimic_root_z``, ``supermimic_gravity_z``)
  - ``EventManager`` (startup friction/mass/CoM/encoder-bias DR + 4–6 s velocity push)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, is_dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import torch
from unilab.base import registry
from unilab.base.scene import EntityCfg, SceneCfg
from unilab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg, make_manager_based_rl_env
from unilab.base.torch_env import TorchEnvState
from unilab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
    UniformNoiseCfg,
)

from flashmimic.assets.mjcf import (
    FINE_REWARD_MODES,
    MULTISCALE_1S_FUTURE_OFFSETS,
    extract_drive,
    prepare_mjcf_xml,
)
from flashmimic.assets.scene import materialize_scene
from flashmimic.robots import G1, T800, RobotSpec, from_cfg
from flashmimic.tasks.constants import GROUND_SUPPORT_BODY_NAMES

from . import events as mba_events
from . import observations as mba_obs
from . import rewards as mba_rewards
from . import terminations as mba_terms
from .actions import ReferenceResidualJointPositionActionCfg
from .command import (
    DEFAULT_POSE_RANGE,
    DEFAULT_VELOCITY_RANGE,
    FlashMimicMotionCommandCfg,
    all_contact_sensor_name,
    ground_contact_sensor_name,
)

MBA_G1_TASK_NAME = "FlashMimicMBAG1Tracking"
MBA_T800_TASK_NAME = "FlashMimicMBAT800Tracking"
__unilab_registry_modules__ = ("flashmimic.engine.unilab_mba",)


@dataclass
class FlashMimicMBAEnvCfg(ManagerBasedRLEnvCfg):
    """Typed UniLab 1.7.0 ``ManagerBasedRLEnvCfg`` for FlashMimic MBA tasks."""

    sim_dt: float = 0.005
    ctrl_dt: float = 0.02
    max_episode_seconds: float = 10.0
    scene: SceneCfg = field(default_factory=SceneCfg)
    policy_observation_group: str = "actor"
    critic_observation_group: str | None = "critic"
    robot: str = G1.name
    run_config: dict[str, Any] | str | Path | None = None
    motion_ref: torch.Tensor | None = None
    motion_ends: np.ndarray | None = None
    motion_store_dir: str | None = None
    motion_manifest_path: str | None = None
    core_index: str | None = None
    expected_eligible_sha256: str | None = None
    corpus_clip_ids: Sequence[int] | None = None
    allow_uniform_fallback: bool = False
    sampler: Any = None
    _auto_built_sampler: bool = field(default=False, repr=False)
    training: bool = True
    enable_dr: bool = True
    enable_obs_noise: bool = True
    trim: bool = False
    noslip: bool = False
    xml_path: str | None = None


def _require_strict_bool(name: str, val: Any) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a strict bool, got {val!r} ({type(val).__name__})")
    return val


def _validate_compiled_contact_sensors(
    compiled: Any,
    support_body_names: Sequence[str],
    foot_body_names: Sequence[str],
) -> None:
    """Verify every required reserved contact sensor is a 3D netforce <contact> with exact bindings."""
    import mujoco as mj

    contact_type = int(mj.mjtSensor.mjSENS_CONTACT)
    obj_geom = int(mj.mjtObj.mjOBJ_GEOM)
    obj_body = int(mj.mjtObj.mjOBJ_BODY)
    obj_unknown = int(mj.mjtObj.mjOBJ_UNKNOWN)

    floor_gid: int | None = None
    if support_body_names:
        try:
            floor_gid = int(compiled.geom("floor").id)
        except KeyError as exc:
            raise ValueError("Compiled MJCF missing required 'floor' geom for ground contact sensors") from exc

    for bname in support_body_names:
        sname = ground_contact_sensor_name(bname)
        try:
            sid = int(compiled.sensor(sname).id)
            bid = int(compiled.body(bname).id)
        except KeyError as exc:
            raise ValueError(f"Compiled MJCF missing required ground contact sensor or body: {sname!r}") from exc
        if (
            int(compiled.sensor_type[sid]) != contact_type
            or int(compiled.sensor_dim[sid]) != 3
            or int(compiled.sensor_objtype[sid]) != obj_geom
            or int(compiled.sensor_objid[sid]) != floor_gid
            or int(compiled.sensor_reftype[sid]) != obj_body
            or int(compiled.sensor_refid[sid]) != bid
            or compiled.sensor_intprm[sid].tolist() != [2, 3, 1]
        ):
            raise ValueError(
                f"Incompatible compiled sensor under reserved name {sname!r}: expected "
                f"<contact geom1='floor' body2={bname!r} data='force' reduce='netforce'>"
            )

    for fname in foot_body_names:
        sname = all_contact_sensor_name(fname)
        try:
            sid = int(compiled.sensor(sname).id)
            fid = int(compiled.body(fname).id)
        except KeyError as exc:
            raise ValueError(f"Compiled MJCF missing required foot contact sensor or body: {sname!r}") from exc
        if (
            int(compiled.sensor_type[sid]) != contact_type
            or int(compiled.sensor_dim[sid]) != 3
            or int(compiled.sensor_objtype[sid]) != obj_body
            or int(compiled.sensor_objid[sid]) != fid
            or int(compiled.sensor_reftype[sid]) != obj_unknown
            or int(compiled.sensor_refid[sid]) != -1
            or compiled.sensor_intprm[sid].tolist() != [2, 3, 1]
        ):
            raise ValueError(
                f"Incompatible compiled sensor under reserved name {sname!r}: expected "
                f"<contact body1={fname!r} data='force' reduce='netforce'>"
            )


def _resolve_mba_run_config(
    raw: Mapping[str, Any] | str | Path | None,
    robot: str | None,
) -> dict[str, Any]:
    from flashmimic.config import load_config, validate_config_structure

    extra_sources = {"explicit.robot": robot} if robot is not None else None
    if raw is None:
        resolved_robot = robot or G1.name
        name = "t800_unilab_mba.yaml" if from_cfg(resolved_robot) is T800 else "g1_unilab_mba.yaml"
        loaded = load_config(name)
        validate_config_structure(loaded, extra_robot_sources=extra_sources)
        return loaded
    if isinstance(raw, (str, Path)):
        path = Path(raw)
        if path.suffix.lower() in (".yaml", ".yml"):
            loaded = load_config(path)
            validate_config_structure(loaded, extra_robot_sources=extra_sources)
            return loaded
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping):
            raise ValueError(f"Expected JSON mapping in {path}, got {type(doc).__name__}")
        outer_robot = doc.get("robot") if isinstance(doc.get("config"), Mapping) else None
        inner = deepcopy(dict(doc["config"]) if isinstance(doc.get("config"), Mapping) else dict(doc))
        validate_config_structure(inner, outer_robot=outer_robot, extra_robot_sources=extra_sources)
        return inner
    if isinstance(raw, Mapping):
        outer_robot = raw.get("robot") if isinstance(raw.get("config"), Mapping) else None
        inner = deepcopy(dict(raw["config"]) if isinstance(raw.get("config"), Mapping) else dict(raw))
        validate_config_structure(inner, outer_robot=outer_robot, extra_robot_sources=extra_sources)
        return inner
    raise TypeError(f"Unsupported run_config type: {type(raw).__name__}")


def _prepare_mba_mjcf(
    xml: str | Path,
    action_cfg: Mapping[str, Any],
    *,
    support_body_names: Sequence[str],
    spec: RobotSpec,
    trim: bool = False,
    noslip: bool = False,
    cache_root: Path | None = None,
) -> tuple[Path, set[str]]:
    """Prepare a single-file MJCF with sole priority, compiled drive checks, and contact sensors."""
    import mujoco as mj

    xml_str, resolved_spec = prepare_mjcf_xml(
        xml,
        dict(action_cfg),
        trim=trim,
        terrain_box_slots=0,
        spec=spec,
    )
    root = ET.fromstring(xml_str)
    if noslip:
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        opt.set("noslip_iterations", "2")

    # Require floor geom when ground support contact sensors are configured (never emit 0 N silently).
    has_floor = root.find(".//geom[@name='floor']") is not None
    if support_body_names and not has_floor:
        raise ValueError(
            "MJCF scene is missing required 'floor' geom for ground contact sensors; "
            "refusing to silently disable contact force sensing"
        )

    # Inject or strictly validate MuJoCo 4.1 <contact> netforce sensors for ground support & feet.
    sensor_el = root.find("sensor")
    if sensor_el is None:
        sensor_el = ET.SubElement(root, "sensor")
    existing_by_name: dict[str, list[ET.Element]] = {}
    for child in list(sensor_el):
        cname = child.get("name")
        if cname is not None:
            existing_by_name.setdefault(cname, []).append(child)

    def _ensure_canonical_contact_sensor(sname: str, expected_attrs: dict[str, str]) -> None:
        matches = existing_by_name.get(sname)
        if not matches:
            ET.SubElement(sensor_el, "contact", {"name": sname, **expected_attrs})
            return
        if len(matches) != 1:
            raise ValueError(
                f"Duplicate pre-existing sensor definitions under reserved name {sname!r}"
            )
        el = matches[0]
        if el.tag != "contact":
            raise ValueError(
                f"Incompatible pre-existing <{el.tag}> sensor under reserved contact sensor name {sname!r}; "
                "expected <contact>"
            )
        binding_keys = ("geom1", "geom2", "body1", "body2", "subtree1", "subtree2", "site", "data", "reduce", "num")
        for key in binding_keys:
            got_v = el.get(key)
            exp_v = expected_attrs.get(key)
            if got_v != exp_v:
                raise ValueError(
                    f"Incompatible pre-existing <contact> sensor under reserved name {sname!r}: "
                    f"attribute {key!r} is {got_v!r}, expected {exp_v!r}"
                )

    for bname in support_body_names:
        _ensure_canonical_contact_sensor(
            ground_contact_sensor_name(bname),
            {"geom1": "floor", "body2": bname, "data": "force", "reduce": "netforce"},
        )
    for fname in resolved_spec.resolved_contact_foot_bodies:
        _ensure_canonical_contact_sensor(
            all_contact_sensor_name(fname),
            {"body1": fname, "data": "force", "reduce": "netforce"},
        )

    present_geoms = {
        g.get("name") for g in root.findall(".//geom") if g.get("name") is not None
    }
    final_xml = ET.tostring(root, encoding="unicode")

    # Compile and verify actuator transmissions, DoF counts, timestep, integrator, decoder contract,
    # and compiled contact sensor types/bindings (catches swapped joints and misbound sensors).
    compiled = mj.MjModel.from_xml_string(final_xml)
    extract_drive(compiled, action_cfg, spec=resolved_spec)
    _validate_compiled_contact_sensors(
        compiled, support_body_names, resolved_spec.resolved_contact_foot_bodies
    )

    payload = final_xml.encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:20]
    base = cache_root or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    out_dir = base / "flashmimic_mba" / digest
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "scene_mba.xml"
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=out_dir, delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
        tmp_path.replace(target)
    return target, present_geoms


def _build_reward_terms(
    run_cfg: Mapping[str, Any],
    spec: RobotSpec,
) -> dict[str, RewardTermCfg]:
    """Translate FlashMimic resolved config reward terms into UniLab ``RewardTermCfg`` map."""
    env_cfg = run_cfg.get("env", {})
    fm_cfg = run_cfg.get("flashmimic", {})
    rew_cfg = run_cfg.get("reward", {})

    raw_fine = env_cfg.get("fine_local_reward", fm_cfg.get("fine_local_reward", "off"))
    fine_mode = str(raw_fine) if raw_fine else "off"
    if fine_mode not in FINE_REWARD_MODES:
        raise ValueError(f"Unsupported fine_local_reward: {raw_fine!r}")
    fine_mode_id = FINE_REWARD_MODES[fine_mode]
    reg_scale = float(env_cfg.get("reward_reg_scale", fm_cfg.get("reward_reg_scale", 1.0)))

    def _w(name: str, default: float) -> float:
        entry = rew_cfg.get(name)
        if isinstance(entry, Mapping) and entry.get("weight") is not None:
            return float(entry["weight"])
        return float(default)

    def _p(name: str) -> dict[str, Any]:
        entry = rew_cfg.get(name)
        if isinstance(entry, Mapping) and isinstance(entry.get("params"), Mapping):
            return dict(entry["params"])
        return {}

    terms: dict[str, RewardTermCfg] = {
        # Channel 0: Root
        "motion_global_root_pos": RewardTermCfg(
            func=mba_rewards.motion_global_anchor_position_error_exp,
            weight=_w("motion_global_root_pos", 1.0),
            params={"command_name": "motion", "std": float(_p("motion_global_root_pos").get("std", 0.3))},
        ),
        "motion_global_root_ori": RewardTermCfg(
            func=mba_rewards.motion_global_anchor_orientation_error_exp,
            weight=_w("motion_global_root_ori", 1.0),
            params={"command_name": "motion", "std": float(_p("motion_global_root_ori").get("std", 0.4))},
        ),
        "motion_anchor_lin_vel_xy": RewardTermCfg(
            func=mba_rewards.motion_anchor_lin_vel_xy,
            weight=_w("motion_anchor_lin_vel_xy", 1.0),
            params={"command_name": "motion", "std": float(_p("motion_anchor_lin_vel_xy").get("std", 0.25))},
        ),
        "motion_anchor_displacement_xy": RewardTermCfg(
            func=mba_rewards.motion_anchor_displacement_xy,
            weight=_w("motion_anchor_displacement_xy", 1.0),
            params={"command_name": "motion", "std": float(_p("motion_anchor_displacement_xy").get("std", 0.2))},
        ),
        # Channel 1: Whole-body & local keypoints
        "motion_body_pos": RewardTermCfg(
            func=mba_rewards.motion_relative_body_position_error_exp,
            weight=_w("motion_body_pos", 1.0),
            params={"command_name": "motion", "std": float(_p("motion_body_pos").get("std", 0.3))},
        ),
        "motion_body_ori": RewardTermCfg(
            func=mba_rewards.motion_relative_body_orientation_error_exp,
            weight=_w("motion_body_ori", 1.0),
            params={"command_name": "motion", "std": float(_p("motion_body_ori").get("std", 0.4))},
        ),
        "tracking_vr_5point": RewardTermCfg(
            func=mba_rewards.tracking_wholebody_7point_multiscale_local,
            weight=_w("tracking_vr_5point", 2.0),
            params={
                "command_name": "motion",
                "std": float(_p("tracking_vr_5point").get("std", 0.1)),
                "std_wide": float(_p("tracking_vr_5point").get("std_wide", 0.3)),
                "wide_fraction": float(_p("tracking_vr_5point").get("wide_fraction", 0.3)),
                "distal_std": float(_p("tracking_vr_5point").get("distal_std", 0.075)),
            },
        ),
        "limb_segment_direction_cosine": RewardTermCfg(
            func=mba_rewards.limb_segment_direction_cosine,
            weight=_w("limb_segment_direction_cosine", 1.0),
            params={"command_name": "motion"},
        ),
        "motion_body_lin_vel": RewardTermCfg(
            func=mba_rewards.motion_global_body_linear_velocity_error_exp,
            weight=_w("motion_body_lin_vel", 1.0),
            params={"command_name": "motion", "std": float(_p("motion_body_lin_vel").get("std", 1.0))},
        ),
        "motion_body_ang_vel": RewardTermCfg(
            func=mba_rewards.motion_global_body_angular_velocity_error_exp,
            weight=_w("motion_body_ang_vel", 1.0),
            params={"command_name": "motion", "std": float(_p("motion_body_ang_vel").get("std", 3.14))},
        ),
        # Channel 2: Feet
        "upright_swing_foot_clearance_penalty": RewardTermCfg(
            func=mba_rewards.upright_swing_foot_clearance_penalty,
            weight=_w("upright_swing_foot_clearance_penalty", -2.5),
            params={
                "command_name": "motion",
                "upright_anchor_z": float(
                    _p("upright_swing_foot_clearance_penalty").get(
                        "upright_anchor_z", spec.upright_anchor_z
                    )
                ),
                "upright_temp": float(_p("upright_swing_foot_clearance_penalty").get("upright_temp", 0.04)),
                "swing_z_min": float(_p("upright_swing_foot_clearance_penalty").get("swing_z_min", 0.12)),
                "swing_z_span": float(_p("upright_swing_foot_clearance_penalty").get("swing_z_span", 0.08)),
                "clearance_margin": float(_p("upright_swing_foot_clearance_penalty").get("clearance_margin", 0.02)),
                "smooth_l1_beta": float(_p("upright_swing_foot_clearance_penalty").get("smooth_l1_beta", 0.10)),
                "contact_z_threshold": float(_p("upright_swing_foot_clearance_penalty").get("contact_z_threshold", 0.15)),
                "contact_force_scale": float(_p("upright_swing_foot_clearance_penalty").get("contact_force_scale", 25.0)),
                "contact_weight": float(_p("upright_swing_foot_clearance_penalty").get("contact_weight", 1.0)),
                "z_weight": float(_p("upright_swing_foot_clearance_penalty").get("z_weight", 0.5)),
                "ext3d_weight": float(_p("upright_swing_foot_clearance_penalty").get("ext3d_weight", 0.5)),
                "ext3d_margin": float(_p("upright_swing_foot_clearance_penalty").get("ext3d_margin", 0.03)),
            },
        ),
        "feet_acc": RewardTermCfg(
            func=mba_rewards.sonic_swing_gated_feet_acc_l2,
            weight=_w("feet_acc", -2.5e-6),
            params={"command_name": "motion", "vel_std": float(_p("feet_acc").get("vel_std", 0.8))},
        ),
        # Channel 3: Regularizers
        "action_rate_l2": RewardTermCfg(
            func=mba_rewards.sonic_residual_action_rate_l2,
            weight=reg_scale * _w("action_rate_l2", -0.02),
            params={"action_name": "joint_pos"},
        ),
        "residual_action_acc_l2": RewardTermCfg(
            func=mba_rewards.sonic_residual_action_acc_l2,
            weight=reg_scale * _w("residual_action_acc_l2", -0.025),
            params={"command_name": "motion", "action_name": "joint_pos"},
        ),
        "joint_limit": RewardTermCfg(
            func=mba_rewards.sonic_joint_pos_limits,
            weight=_w("joint_limit", -10.0),
            params={
                "command_name": "motion",
                "soft_limit_factor": float(_p("joint_limit").get("soft_limit_factor", 0.9)),
                "reference_aware": bool(_p("joint_limit").get("reference_aware", True)),
                "reference_margin": float(_p("joint_limit").get("reference_margin", 0.03)),
                "hard_limit_margin": float(_p("joint_limit").get("hard_limit_margin", 0.02)),
            },
        ),
    }

    if fine_mode_id > 0:
        w_rp, w_rz, w_ro = (1.2, 0.8, 1.0) if fine_mode_id == 2 else (1.0, 0.7, 1.3)
        terms["root_pos_fine"] = RewardTermCfg(
            func=mba_rewards.root_pos_fine, weight=w_rp, params={"command_name": "motion"}
        )
        terms["root_z_fine"] = RewardTermCfg(
            func=mba_rewards.root_z_fine, weight=w_rz, params={"command_name": "motion"}
        )
        terms["root_ori_fine"] = RewardTermCfg(
            func=mba_rewards.root_ori_fine, weight=w_ro, params={"command_name": "motion"}
        )
        terms["body_pos_wrel_fine"] = RewardTermCfg(
            func=mba_rewards.body_pos_wrel_fine, weight=1.2, params={"command_name": "motion"}
        )
        terms["body_pos_loc_fine"] = RewardTermCfg(
            func=mba_rewards.body_pos_loc_fine, weight=0.8, params={"command_name": "motion"}
        )
        if fine_mode_id == 2:
            terms["body_ori_w_fine"] = RewardTermCfg(
                func=mba_rewards.body_ori_w_fine, weight=1.2, params={"command_name": "motion"}
            )
            terms["ee_pos_wrel_mid"] = RewardTermCfg(
                func=mba_rewards.ee_pos_wrel_mid, weight=1.2, params={"command_name": "motion"}
            )
            terms["joint_pos_fine"] = RewardTermCfg(
                func=mba_rewards.joint_pos_fine, weight=1.3, params={"command_name": "motion"}
            )
            terms["joint_vel_fine"] = RewardTermCfg(
                func=mba_rewards.joint_vel_fine, weight=0.3, params={"command_name": "motion"}
            )
        else:
            terms["body_ori_w_fine"] = RewardTermCfg(
                func=mba_rewards.body_ori_w_fine, weight=1.0, params={"command_name": "motion"}
            )
            terms["joint_pos_fine"] = RewardTermCfg(
                func=mba_rewards.joint_pos_fine, weight=1.5, params={"command_name": "motion"}
            )
            terms["joint_vel_fine"] = RewardTermCfg(
                func=mba_rewards.joint_vel_fine, weight=0.5, params={"command_name": "motion"}
            )
    return terms


def _as_mapping(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    raise TypeError(f"Expected mapping or dataclass config, got {type(obj).__name__}")


def build_mba_env_cfg(
    run_cfg: Mapping[str, Any] | str | Path | None = None,
    *,
    robot: str | None = None,
    motion_ref: torch.Tensor,
    motion_ends: np.ndarray | Sequence[int],
    xml_path: str | Path | None = None,
    num_envs: int | None = None,
    sampler: Any = None,
    core_index: str | Path | None = None,
    motion_manifest_path: str | Path | None = None,
    expected_eligible_sha256: str | None = None,
    allow_uniform_fallback: bool = False,
    corpus_clip_ids: Sequence[int] | None = None,
    training: bool = True,
    enable_dr: bool = True,
    enable_obs_noise: bool = True,
    reset_perturbation: bool = True,
    seed: int | None = None,
    trim: bool = False,
    noslip: bool = False,
    cache_root: Path | None = None,
) -> FlashMimicMBAEnvCfg:
    """Assemble a complete UniLab 1.7.0 ``FlashMimicMBAEnvCfg`` from a resolved FlashMimic config."""
    from flashmimic.config_schema import MBA_ENGINE_NAME
    from flashmimic.engine.runner import (
        AssetSpec,
        _build_verified_sampler,
        validate_training_config,
    )

    strict_fallback = _require_strict_bool("allow_uniform_fallback", allow_uniform_fallback)
    strict_training = _require_strict_bool("training", training)

    resolved_cfg = _resolve_mba_run_config(run_cfg, robot)
    # Run the full canonical training config validator so registry/mapping/JSON paths enforce
    # identical engine, task, storage, scale, actuator-order, and core-index contracts as YAML.
    resolved = validate_training_config(
        resolved_cfg,
        core_index=core_index,
        require_core_index=bool(strict_training and sampler is None),
        allow_uniform_fallback=(strict_fallback or (not strict_training) or (sampler is not None)),
        verify_paths=bool(strict_training and sampler is None),
        require_runnable=False,
    )
    cfg_engine = resolved.raw_config.get("flashmimic", {}).get("engine")
    if cfg_engine != MBA_ENGINE_NAME:
        raise ValueError(
            f"FlashMimicMBAEnv requires flashmimic.engine={MBA_ENGINE_NAME!r}, got {cfg_engine!r}"
        )
    spec = resolved.robot_spec
    if robot is not None and from_cfg(robot) is not spec:
        raise ValueError(
            f"Explicit robot={robot!r} conflicts with config robot {spec.name!r}"
        )

    ends_np = np.asarray(motion_ends, dtype=np.int64)
    effective_sampler = sampler
    auto_built_sampler = False
    if effective_sampler is None and strict_training:
        resolved_for_sampler = (
            replace(resolved, num_envs=int(num_envs)) if num_envs is not None else resolved
        )
        sampler_assets = AssetSpec(
            backend="mba",
            motion_manifest_path=motion_manifest_path,
            expected_eligible_sha256=expected_eligible_sha256,
        )
        effective_sampler, _core_meta = _build_verified_sampler(
            resolved_for_sampler,
            motion_ref,
            ends_np,
            sampler_assets,
            corpus_clip_ids=corpus_clip_ids,
            device=motion_ref.device if isinstance(motion_ref, torch.Tensor) else "cpu",
        )
        auto_built_sampler = True

    resolved_cfg = resolved.raw_config
    env_cfg = resolved_cfg["env"]
    fm_cfg = resolved_cfg.get("flashmimic", {})
    act_cfg = _as_mapping(env_cfg["actions"]["joint_pos"])
    mot_cfg = _as_mapping(env_cfg["commands"]["motion"])
    mot_params = dict(mot_cfg.get("params") or {})

    bs_term = (
        env_cfg.get("observations", {})
        .get("critic", {})
        .get("terms", {})
        .get("body_support", {})
    )
    bs_params = bs_term.get("params", {}) if isinstance(bs_term, Mapping) else {}
    support_bodies = tuple(bs_params.get("body_names") or GROUND_SUPPORT_BODY_NAMES)
    include_log_force = bool(bs_params.get("include_log_force", True))
    support_threshold = float(bs_params.get("threshold", 1.0))
    support_history = int(bs_term.get("history_length", 4)) if isinstance(bs_term, Mapping) else 4

    raw_xml = (
        Path(xml_path)
        if xml_path is not None
        else materialize_scene(robot=spec.name, terrain_box_slots=0)
    )
    prepared_xml, present_geoms = _prepare_mba_mjcf(
        raw_xml,
        act_cfg,
        support_body_names=support_bodies,
        spec=spec,
        trim=trim,
        noslip=noslip,
        cache_root=cache_root,
    )

    entity_raw = env_cfg.get("scene", {}).get("entities", {}).get("robot", {})
    declared_bodies = list(entity_raw.get("body_names") or spec.bodies)
    all_entity_bodies: list[str] = []
    for bname in (*declared_bodies, *spec.bodies, *spec.mass_bodies, *support_bodies):
        if bname not in all_entity_bodies:
            all_entity_bodies.append(bname)
    declared_geoms = list(entity_raw.get("geom_names") or ())
    trimmed_geoms = (
        {"left_linkage_brace_collision", "right_linkage_brace_collision"}
        if (trim and spec is G1)
        else set()
    )
    expected_geoms = [g for g in declared_geoms if g not in trimmed_geoms]
    missing_geoms = [g for g in expected_geoms if g not in present_geoms]
    if missing_geoms:
        raise ValueError(
            f"Configured robot collision/friction geom(s) missing from compiled MJCF for {spec.name!r}: "
            f"{missing_geoms[:8]} (total missing: {len(missing_geoms)})"
        )
    if enable_dr and training and not expected_geoms:
        raise ValueError(
            "enable_dr=True requires non-empty env.scene.entities.robot.geom_names for startup_friction DR"
        )

    default_kf = env_cfg.get("scene", {}).get("default_keyframe_name")
    scene_cfg = SceneCfg(
        model_file=str(prepared_xml),
        default_keyframe_name=str(default_kf) if default_kf else "stand",
        entities={
            "robot": EntityCfg(
                root_body_name=str(entity_raw.get("root_body_name") or spec.bodies[0]),
                joint_names=list(spec.joints),
                actuator_names=list(spec.joints),
                body_names=all_entity_bodies,
                geom_names=expected_geoms if expected_geoms else None,
            )
        },
    )

    offsets = tuple(
        int(x)
        for x in (
            mot_params.get("future_frame_offsets")
            or fm_cfg.get("future_frame_offsets")
            or MULTISCALE_1S_FUTURE_OFFSETS
        )
    )
    pose_range = {
        k: (float(v[0]), float(v[1]))
        for k, v in (mot_params.get("pose_range") or DEFAULT_POSE_RANGE).items()
    }
    vel_range = {
        k: (float(v[0]), float(v[1]))
        for k, v in (mot_params.get("velocity_range") or DEFAULT_VELOCITY_RANGE).items()
    }
    jp_raw = mot_params.get("joint_position_range") or (-0.1, 0.1)
    jp_range = (float(jp_raw[0]), float(jp_raw[1]))

    command_cfg = FlashMimicMotionCommandCfg(
        entity_name="robot",
        robot=spec.name,
        motion_ref=motion_ref,
        motion_ends=ends_np,
        sampler=effective_sampler,
        future_frame_offsets=offsets,
        support_body_names=support_bodies,
        training=bool(training),
        reset_perturbation=bool(reset_perturbation and training),
        pose_range=pose_range,
        velocity_range=vel_range,
        joint_position_range=jp_range,
    )

    delay_prob = float(env_cfg.get("control_delay_prob", fm_cfg.get("control_delay_prob", 0.0)))
    delay_start = env_cfg.get("control_delay_prob_start", fm_cfg.get("control_delay_prob_start"))
    action_cfg = ReferenceResidualJointPositionActionCfg(
        entity_name="robot",
        robot=spec.name,
        command_name="motion",
        scale=act_cfg["scale"],
        normalized_action_mode=str(act_cfg["normalized_action_mode"]),
        normalized_action_gain=float(act_cfg["normalized_action_gain"]),
        normalized_action_gain_max=float(act_cfg["normalized_action_gain_max"]),
        action_clip_value=float(act_cfg["action_clip_value"]),
        reference_velocity_feedforward=act_cfg["reference_velocity_feedforward"],
        control_delay_prob=delay_prob if training else 0.0,
        control_delay_prob_start=None if delay_start is None else float(delay_start),
    )

    use_noise = bool(enable_obs_noise and training)
    actor_group = ObservationGroupCfg(
        enable_corruption=use_noise,
        concatenate_terms=True,
        flatten_history_dim=True,
        terms={
            "base_ang_vel": ObservationTermCfg(
                func=mba_obs.sonic_base_ang_vel,
                params={"command_name": "motion"},
                noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2) if use_noise else None,
                history_length=10,
            ),
            "joint_pos": ObservationTermCfg(
                func=mba_obs.sonic_joint_pos_rel,
                params={"command_name": "motion"},
                noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01) if use_noise else None,
                history_length=10,
            ),
            "joint_vel": ObservationTermCfg(
                func=mba_obs.sonic_joint_vel_rel,
                params={"command_name": "motion"},
                noise=UniformNoiseCfg(n_min=-0.5, n_max=0.5) if use_noise else None,
                history_length=10,
            ),
            "actions": ObservationTermCfg(
                func=mba_obs.sonic_last_action,
                params={"action_name": "joint_pos"},
                history_length=10,
            ),
            "gravity_dir": ObservationTermCfg(
                func=mba_obs.sonic_projected_gravity,
                params={"command_name": "motion"},
                noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05) if use_noise else None,
                history_length=10,
            ),
            "root_rotation": ObservationTermCfg(
                func=mba_obs.supermimic_root_relative_rotation,
                params={"command_name": "motion"},
                noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05) if use_noise else None,
                history_length=10,
            ),
            "reference_joint_pos": ObservationTermCfg(
                func=mba_obs.supermimic_reference_joint_pos,
                params={"command_name": "motion"},
            ),
            "goal": ObservationTermCfg(
                func=mba_obs.supermimic_goal,
                params={"command_name": "motion"},
            ),
        },
    )

    disp_std = float(
        env_cfg.get("observations", {})
        .get("critic", {})
        .get("terms", {})
        .get("displacement_error", {})
        .get("params", {})
        .get("std", 0.1)
    )
    critic_group = ObservationGroupCfg(
        enable_corruption=False,
        concatenate_terms=True,
        flatten_history_dim=True,
        terms={
            "goal": ObservationTermCfg(
                func=mba_obs.supermimic_goal,
                params={"command_name": "motion"},
            ),
            "motion_anchor_pos_b": ObservationTermCfg(
                func=mba_obs.motion_anchor_pos_b,
                params={"command_name": "motion"},
            ),
            "motion_anchor_ori_b": ObservationTermCfg(
                func=mba_obs.motion_anchor_ori_b,
                params={"command_name": "motion"},
            ),
            "body_pos": ObservationTermCfg(
                func=mba_obs.robot_body_pos_b,
                params={"command_name": "motion"},
            ),
            "body_ori": ObservationTermCfg(
                func=mba_obs.robot_body_ori_b,
                params={"command_name": "motion"},
            ),
            "base_lin_vel": ObservationTermCfg(
                func=mba_obs.sonic_base_lin_vel,
                params={"command_name": "motion"},
                history_length=10,
            ),
            "base_ang_vel": ObservationTermCfg(
                func=mba_obs.sonic_base_ang_vel,
                params={"command_name": "motion"},
                history_length=10,
            ),
            "joint_pos": ObservationTermCfg(
                func=mba_obs.sonic_joint_pos_rel,
                params={"command_name": "motion"},
                history_length=10,
            ),
            "joint_vel": ObservationTermCfg(
                func=mba_obs.sonic_joint_vel_rel,
                params={"command_name": "motion"},
                history_length=10,
            ),
            "actions": ObservationTermCfg(
                func=mba_obs.sonic_last_action,
                params={"action_name": "joint_pos"},
                history_length=10,
            ),
            "gravity_dir": ObservationTermCfg(
                func=mba_obs.sonic_projected_gravity,
                params={"command_name": "motion"},
                history_length=10,
            ),
            "displacement_error": ObservationTermCfg(
                func=mba_obs.motion_anchor_displacement_error,
                params={"command_name": "motion", "std": disp_std},
            ),
            "body_support": ObservationTermCfg(
                func=mba_obs.robot_body_support,
                params={
                    "command_name": "motion",
                    "threshold": support_threshold,
                    "include_log_force": include_log_force,
                },
                history_length=support_history,
            ),
        },
    )

    reward_terms = _build_reward_terms(resolved_cfg, spec)

    termination_terms = {
        "time_out": TerminationTermCfg(
            func=mba_terms.motion_clip_end,
            time_out=True,
            params={"command_name": "motion"},
        ),
        "supermimic_root_z": TerminationTermCfg(
            func=mba_terms.supermimic_root_z,
            time_out=False,
            params={"command_name": "motion", "threshold": float(spec.root_z_error)},
        ),
        "supermimic_gravity_z": TerminationTermCfg(
            func=mba_terms.supermimic_gravity_z,
            time_out=False,
            params={"command_name": "motion", "threshold": 0.8},
        ),
    }

    event_terms: dict[str, EventTermCfg] = {}
    if enable_dr and training:
        fric_strat = env_cfg.get("friction_stratified", fm_cfg.get("friction_stratified"))
        wrist_dr = env_cfg.get("wrist_load_dr", fm_cfg.get("wrist_load_dr"))
        event_terms["startup_friction"] = EventTermCfg(
            func=mba_events.StratifiedGeomFriction,
            mode="reset",
            params={"entity_name": "robot", "friction_stratified": fric_strat},
        )
        event_terms["startup_mass_com"] = EventTermCfg(
            func=mba_events.MassInertiaWristLoadAndComDR,
            mode="reset",
            params={"entity_name": "robot", "robot": spec.name, "wrist_load_dr": wrist_dr},
        )
        event_terms["startup_default_joint_bias"] = EventTermCfg(
            func=mba_events.randomize_startup_default_joint_bias,
            mode="startup",
            params={"command_name": "motion", "bias_range": 0.01},
        )
        event_terms["interval_push_robot"] = EventTermCfg(
            func=mba_events.push_robot_root_velocity,
            mode="interval",
            interval_range_s=(4.0, 6.0),
            params={"entity_name": "robot"},
        )

    eff_seed = int(
        seed if seed is not None else resolved_cfg.get("algo", {}).get("seed", env_cfg.get("seed", 42))
    )
    return FlashMimicMBAEnvCfg(
        sim_dt=float(env_cfg.get("sim_dt", 0.005)),
        ctrl_dt=float(env_cfg.get("ctrl_dt", 0.02)),
        max_episode_seconds=float(env_cfg.get("max_episode_seconds", 10.0)),
        scene=scene_cfg,
        seed=eff_seed,
        auto_reset=True,
        scale_rewards_by_dt=True,
        policy_observation_group="actor",
        critic_observation_group="critic",
        finite_validation_mode=str(env_cfg.get("finite_validation_mode", "deferred")),
        finite_validation_interval=int(env_cfg.get("finite_validation_interval", 32)),
        mjwarp_nconmax=int(env_cfg.get("mjwarp_nconmax", 64)),
        mjwarp_njmax=int(env_cfg.get("mjwarp_njmax", 768)),
        commands={"motion": command_cfg},
        actions={"joint_pos": action_cfg},
        observations={"actor": actor_group, "critic": critic_group},
        rewards=reward_terms,
        terminations=termination_terms,
        events=event_terms,
        robot=spec.name,
        run_config=resolved_cfg,
        motion_ref=motion_ref,
        motion_ends=ends_np,
        core_index=None if core_index is None else str(core_index),
        motion_manifest_path=None if motion_manifest_path is None else str(motion_manifest_path),
        expected_eligible_sha256=expected_eligible_sha256,
        corpus_clip_ids=None if corpus_clip_ids is None else tuple(int(x) for x in corpus_clip_ids),
        allow_uniform_fallback=strict_fallback,
        sampler=effective_sampler,
        _auto_built_sampler=auto_built_sampler,
        training=strict_training,
        enable_dr=bool(enable_dr),
        enable_obs_noise=bool(enable_obs_noise),
        trim=bool(trim),
        noslip=bool(noslip),
        xml_path=str(prepared_xml),
    )


class FlashMimicMBAEnv(ManagerBasedRLEnv):
    """UniLab 1.7.0 ``ManagerBasedRLEnv`` implementing FlashMimic whole-body tracking.

    Preserves 100% of UniLab's standard six-manager step/reset lifecycle while exposing:
      - Exact 4-channel Vector-C51 rewards in ``state.info["vec_rewards"]`` ``(N, 4)``
        (guaranteed to sum to ``state.reward``).
      - Exact 4-substep peak contact force accumulation and pre-last-substep ankle velocity
        capture inside ``advance_physics(ctrl)``.
      - Live curriculum hooks (``acc_weight``, ``delay_prob_t``, ``set_delay_prob``,
        ``sampler``) matching ``CurriculumScheduler``.
    """

    def __init__(self, cfg: FlashMimicMBAEnvCfg, backend: Any, num_envs: int):
        self.spec: RobotSpec = from_cfg(cfg.robot)
        # Allocate acc_weight before super().__init__ so RewardManager probing can read it.
        dev = torch.device(cfg.collector_tensor_device) if cfg.collector_tensor_device else (
            torch.device("cuda", torch.cuda.current_device())
            if getattr(backend, "backend_type", "") == "mjwarp" and torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.acc_weight = torch.zeros((1,), dtype=torch.float32, device=dev)
        super().__init__(cfg, backend, num_envs)
        self.acc_weight = self.acc_weight.to(device=self.device)

        cmd = self.motion_command
        expected_spec = {
            "obs": int(self.spec.actor_dim),
            "critic": int(self.spec.critic_dim(cmd.num_support)),
        }
        if self.obs_groups_spec != expected_spec:
            raise ValueError(
                f"FlashMimicMBAEnv observation dimensions {self.obs_groups_spec} "
                f"do not match expected {expected_spec} for {self.spec.name}"
            )
        if self.action_manager.total_action_dim != self.spec.dof:
            raise ValueError(
                f"FlashMimicMBAEnv action dim {self.action_manager.total_action_dim} != {self.spec.dof}"
            )

        # Precompute 4-channel Vector-C51 aggregation matrix from RewardManager term ordering.
        term_names = list(self.reward_manager.active_terms)
        self._channel_matrix = torch.zeros(
            (len(term_names), 4), dtype=torch.float32, device=self.device
        )
        for idx, tname in enumerate(term_names):
            ch = mba_rewards.REWARD_CHANNEL_INDEX.get(tname)
            if ch is None:
                raise ValueError(
                    f"Reward term {tname!r} has no 4-channel Vector-C51 mapping in REWARD_CHANNEL_INDEX"
                )
            self._channel_matrix[idx, ch] = 1.0
        self._vec_rewards_buf = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)

    @property
    def motion_command(self) -> Any:
        return self.command_manager.get_term("motion")

    @property
    def joint_action(self) -> Any:
        return self.action_manager.get_term("joint_pos")

    @property
    def sampler(self) -> Any:
        return self.motion_command.sampler

    @property
    def delay_prob_t(self) -> torch.Tensor | None:
        return self.joint_action.delay_prob_t

    def set_delay_prob(self, p: float) -> None:
        self.joint_action.set_delay_prob(p)

    def advance_physics(self, ctrl: torch.Tensor) -> dict[str, Any] | None:
        """Advance all ``sim_substeps`` while tracking 4-substep peak contacts & ankle velocity."""
        substeps = int(self._cfg.sim_substeps)
        cmd = self.motion_command
        last_result: dict[str, Any] | None = None
        for sub in range(substeps):
            if sub == substeps - 1:
                cmd.capture_pre_last_substep_ankle_vel()
            last_result = self._backend.step_tensor(ctrl, nsteps=1)
            cmd.accumulate_substep_contacts()
        return last_result

    def _update_state_in_read_phase(self, state: TorchEnvState) -> TorchEnvState:
        self.motion_command.update_post_step_tracking()
        updated = super()._update_state_in_read_phase(state)
        # Aggregate RewardManager._step_reward (pre-dt weighted per-term values) into 4 channels * dt.
        step_mat = self.reward_manager._step_reward
        dt = float(self.step_dt) if self._cfg.scale_rewards_by_dt else 1.0
        torch.matmul(step_mat, self._channel_matrix, out=self._vec_rewards_buf)
        self._vec_rewards_buf.mul_(dt)
        updated.info["vec_rewards"] = self._vec_rewards_buf
        return updated


class _MBAStepProxy:
    """Expose ``MBAWorldAdapter.step()`` under ``.replay()`` for ``FlashSAC`` / ``TrainingRunner``."""

    def __init__(self, adapter: "MBAWorldAdapter"):
        self._adapter = adapter

    def replay(self) -> None:
        self._adapter.step()


class MBAWorldAdapter:
    """Thin adapter exposing :class:`FlashMimicMBAEnv` under the ``TrainingRunner`` world contract."""

    def __init__(self, env: FlashMimicMBAEnv):
        self.env = env
        self.spec = env.spec
        self.n = int(env.num_envs)
        self.device = env.device
        self.fast_env = False
        self.obs_dim = int(env.obs_groups_spec["obs"])
        self.critic_dim = int(env.obs_groups_spec["critic"])

        self.obs = torch.zeros((self.n, self.obs_dim), dtype=torch.float32, device=self.device)
        self.critic = torch.zeros((self.n, self.critic_dim), dtype=torch.float32, device=self.device)
        self.terminal_obs = torch.zeros_like(self.obs)
        self.terminal_critic = torch.zeros_like(self.critic)
        self.units = torch.zeros((self.n, self.spec.dof), dtype=torch.float32, device=self.device)
        self.channels = torch.zeros((self.n, 4), dtype=torch.float32, device=self.device)
        self.done = torch.zeros((self.n,), dtype=torch.bool, device=self.device)
        self.timeout = torch.zeros((self.n,), dtype=torch.bool, device=self.device)
        self.reset()

    @property
    def acc_weight(self) -> torch.Tensor:
        return self.env.acc_weight

    @property
    def delay_prob_t(self) -> torch.Tensor | None:
        return self.env.delay_prob_t

    def set_delay_prob(self, p: float) -> None:
        self.env.set_delay_prob(p)

    @property
    def sampler(self) -> Any:
        return self.env.sampler

    def as_step_proxy(self) -> _MBAStepProxy:
        return _MBAStepProxy(self)

    def reset(self) -> None:
        obs_dict, _ = self.env.reset()
        self.obs.copy_(obs_dict["obs"])
        self.critic.copy_(obs_dict["critic"])
        self.terminal_obs.copy_(self.obs)
        self.terminal_critic.copy_(self.critic)
        self.channels.zero_()
        self.done.zero_()
        self.timeout.zero_()

    def step(self) -> None:
        st = self.env.step(self.units)
        self.obs.copy_(st.obs["obs"])
        self.critic.copy_(st.obs["critic"])
        if st.final_observation is not None:
            self.terminal_obs.copy_(st.final_observation["obs"])
            self.terminal_critic.copy_(st.final_observation["critic"])
        else:
            self.terminal_obs.copy_(self.obs)
            self.terminal_critic.copy_(self.critic)
        self.channels.copy_(st.info["vec_rewards"])
        failed = st.terminated.bool()
        timeout = st.truncated.bool() & ~failed
        self.timeout.copy_(timeout)
        self.done.copy_(failed | timeout)

    def check(self) -> None:
        self.env.poll_finite_validation()
        for t in (self.obs, self.critic, self.channels, self.units):
            if not torch.isfinite(t).all().item():
                raise FloatingPointError("nonfinite MBA transition")

    def close(self) -> None:
        self.env.close()


def make_mba_env(
    cfg: FlashMimicMBAEnvCfg,
    *,
    num_envs: int = 1,
    backend_type: str = "mjwarp",
) -> FlashMimicMBAEnv:
    """Build a :class:`FlashMimicMBAEnv` via UniLab's standard ``make_manager_based_rl_env``."""
    if backend_type not in ("mujoco", "mjwarp"):
        raise ValueError(
            f"FlashMimicMBAEnv supports backend_type in ('mujoco', 'mjwarp'), got {backend_type!r}"
        )
    strict_fallback = _require_strict_bool("allow_uniform_fallback", cfg.allow_uniform_fallback)
    strict_training = _require_strict_bool("training", cfg.training)
    target_num_envs = int(num_envs)
    if target_num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs!r}")

    if cfg.commands and cfg.actions and cfg.observations and cfg.scene is not None and cfg.scene.model_file:
        resolved_cfg = cfg
        # Reconcile two-stage PrototypeCriticalSampling lane count when build_mba_env_cfg() was
        # called without an explicit num_envs override and make_mba_env() selects a different count.
        motion_cmd = cfg.commands.get("motion") if isinstance(cfg.commands, Mapping) else None
        cur_sampler = getattr(motion_cmd, "sampler", None)
        if cur_sampler is not None and hasattr(cur_sampler, "critical"):
            sampler_lanes = int(cur_sampler.critical.shape[0])
            if sampler_lanes != target_num_envs:
                if not getattr(cfg, "_auto_built_sampler", False):
                    raise ValueError(
                        f"Explicit sampler lane count ({sampler_lanes}) does not match "
                        f"num_envs ({target_num_envs})"
                    )
                from flashmimic.engine.runner import (
                    AssetSpec,
                    _build_verified_sampler,
                    validate_training_config,
                )

                resolved_run = validate_training_config(
                    _resolve_mba_run_config(cfg.run_config, cfg.robot),
                    core_index=cfg.core_index,
                    require_core_index=strict_training,
                    allow_uniform_fallback=strict_fallback or not strict_training,
                    verify_paths=strict_training,
                    require_runnable=False,
                )
                resolved_run = replace(resolved_run, num_envs=target_num_envs)
                rebound_sampler, _meta = _build_verified_sampler(
                    resolved_run,
                    motion_cmd.motion_ref,
                    np.asarray(motion_cmd.motion_ends, dtype=np.int64),
                    AssetSpec(
                        backend="mba",
                        motion_manifest_path=cfg.motion_manifest_path,
                        expected_eligible_sha256=cfg.expected_eligible_sha256,
                    ),
                    corpus_clip_ids=cfg.corpus_clip_ids,
                    device=(
                        motion_cmd.motion_ref.device
                        if isinstance(motion_cmd.motion_ref, torch.Tensor)
                        else "cpu"
                    ),
                )
                rebound_cmd = replace(motion_cmd, sampler=rebound_sampler)
                rebound_cmds = dict(cfg.commands)
                rebound_cmds["motion"] = rebound_cmd
                resolved_cfg = replace(cfg, commands=rebound_cmds, sampler=rebound_sampler)
    else:
        corpus_clip_ids: list[int] | None = (
            [int(x) for x in cfg.corpus_clip_ids] if cfg.corpus_clip_ids is not None else None
        )
        if cfg.motion_ref is not None and cfg.motion_ends is not None:
            ref, ends = cfg.motion_ref, cfg.motion_ends
            if cfg.motion_manifest_path is not None:
                from flashmimic.engine.runner import _extract_manifest_clip_ids

                manifest_ids = _extract_manifest_clip_ids(cfg.motion_manifest_path)
                if corpus_clip_ids is not None and manifest_ids is not None and corpus_clip_ids != manifest_ids:
                    raise ValueError(
                        "Conflicting clip-ID order between cfg.corpus_clip_ids and cfg.motion_manifest_path"
                    )
                if corpus_clip_ids is None:
                    corpus_clip_ids = manifest_ids
        elif cfg.motion_store_dir is not None and cfg.motion_manifest_path is not None:
            from flashmimic.engine.motion import load_store_tensor
            from flashmimic.engine.runner import _extract_manifest_clip_ids

            spec = from_cfg(cfg.robot)
            dev = (
                torch.device("cuda", torch.cuda.current_device())
                if backend_type == "mjwarp" and torch.cuda.is_available()
                else torch.device("cpu")
            )
            ref, ends = load_store_tensor(
                cfg.motion_store_dir, cfg.motion_manifest_path, spec=spec, device=dev
            )
            manifest_ids = _extract_manifest_clip_ids(cfg.motion_manifest_path)
            if corpus_clip_ids is not None and manifest_ids is not None and corpus_clip_ids != manifest_ids:
                raise ValueError(
                    "Conflicting clip-ID order between cfg.corpus_clip_ids and cfg.motion_manifest_path"
                )
            if corpus_clip_ids is None:
                corpus_clip_ids = manifest_ids
        else:
            raise ValueError(
                "FlashMimicMBAEnvCfg requires either (motion_ref, motion_ends) "
                "or (motion_store_dir, motion_manifest_path)"
            )
        resolved_cfg = build_mba_env_cfg(
            cfg.run_config,
            robot=cfg.robot,
            motion_ref=ref,
            motion_ends=ends,
            xml_path=cfg.xml_path,
            num_envs=target_num_envs,
            sampler=cfg.sampler,
            core_index=cfg.core_index,
            motion_manifest_path=cfg.motion_manifest_path,
            expected_eligible_sha256=cfg.expected_eligible_sha256,
            allow_uniform_fallback=strict_fallback,
            corpus_clip_ids=corpus_clip_ids,
            training=strict_training,
            enable_dr=cfg.enable_dr,
            enable_obs_noise=cfg.enable_obs_noise,
            seed=cfg.seed,
            trim=cfg.trim,
            noslip=cfg.noslip,
        )
    return make_manager_based_rl_env(
        resolved_cfg,
        num_envs=target_num_envs,
        backend_type=backend_type,
        env_cls=FlashMimicMBAEnv,
    )


def register_mba_tasks() -> None:
    """Idempotently register FlashMimic MBA tasks in ``unilab.base.registry``."""
    for name, robot_name in (
        (MBA_G1_TASK_NAME, G1.name),
        (MBA_T800_TASK_NAME, T800.name),
    ):
        if not registry.contains(name):
            registry.register_env_config(
                name,
                lambda r=robot_name: FlashMimicMBAEnvCfg(robot=r),
            )
            registry.register_env(name, make_mba_env, sim_backend="mjwarp")
            registry.register_env(name, make_mba_env, sim_backend="mujoco")


register_mba_tasks()
