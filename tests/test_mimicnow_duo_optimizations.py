"""Unit tests for MimicNow & MimicDuo optimizations in FlashMimic (0-GPU CPU safe)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest
import torch

from flashmimic.config import load_config
from flashmimic.engine.carried_state import (
    CarriedStateCache,
    CarriedStateConfig,
    parse_carried_state_config,
)
from flashmimic.engine.clearance_barrier import (
    ClearanceBarrier,
    ClearanceBarrierConfig,
    _seg_seg_dist_torch,
    extract_collision_capsule_pairs,
    parse_clearance_barrier_config,
)
from flashmimic.engine.motion import PrototypeCriticalSampling, Sampling
from flashmimic.engine.runner import validate_training_config
from flashmimic.engine.screening import (
    ForwardPhysicsScreener,
    ForwardScreeningConfig,
    parse_forward_screening_config,
)
from flashmimic.robots import G1


def _load_meshless_g1_model() -> mj.MjModel:
    xml_path = Path(__file__).resolve().parents[1] / "src/flashmimic/assets/g1/g1_flashmimic.xml"
    root = ET.parse(xml_path).getroot()
    for asset in list(root.findall("asset")):
        for mesh in list(asset.findall("mesh")):
            asset.remove(mesh)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom" and child.get("class") == "visual":
                parent.remove(child)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def test_carried_state_config_and_cache_cpu_roundtrip():
    assert parse_carried_state_config(None) is None
    assert parse_carried_state_config(False) is None
    assert parse_carried_state_config({"enabled": False}) is None

    with pytest.raises(ValueError, match="power of 2"):
        parse_carried_state_config({"enabled": True, "cache_slots": 100})

    cfg = parse_carried_state_config({
        "enabled": True,
        "segment_frames": 50,
        "cache_slots": 256,
        "carried_prob": 1.0,
        "branch_pool_size": 64,
        "branch_prob": 0.0,
        "frame0_prob": 0.0,
        "start_frac": 0.0,
    })
    assert isinstance(cfg, CarriedStateConfig)

    ends = torch.tensor([200, 400], dtype=torch.int32)
    ref = torch.zeros((400, G1.ref_width), dtype=torch.float32)
    ref[:, 2] = 0.78
    cache = CarriedStateCache(
        num_envs=4,
        ends=ends,
        nq=36,
        nv=35,
        dof=29,
        cfg=cfg,
        device="cpu",
        seed=7,
    )
    # Mock engine tensors on CPU
    eng = SimpleNamespace(
        ref=ref,
        clip=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        old_frame=torch.tensor([50, 100, 250, 210], dtype=torch.int32),
        frame=torch.tensor([50, 100, 250, 210], dtype=torch.int32),
        done=torch.tensor([False, False, False, False], dtype=torch.bool),
        q=torch.arange(4 * 36, dtype=torch.float32).reshape(4, 36),
        v=torch.arange(4 * 35, dtype=torch.float32).reshape(4, 35) * 0.1,
        act=torch.ones((4, 29), dtype=torch.float32) * 0.5,
        residual_history=torch.ones((4, 58), dtype=torch.float32) * 0.25,
        stats=torch.zeros((4, 4), dtype=torch.float32),
    )
    # Only env 0, 1, 2 have valid lineage; env 3 is not at boundary anyway
    cache.lineage[:] = torch.tensor([1, 1, 1, 0], dtype=torch.uint8)
    cache.record_boundaries(eng)
    st = cache.snapshot_stats()
    assert st["carried_boundary_writes"] == 3
    assert st["carried_cache_occupied"] == 3

    # Now reset env 0 to mid-clip frame 73 (clip 0, seg 1 -> cached at frame 50!)
    eng.done[:] = torch.tensor([True, False, False, False], dtype=torch.bool)
    eng.clip[0] = 0
    eng.frame[0] = 73
    saved_q0 = eng.q[0].clone()
    eng.q[0].fill_(-99.0)
    cache.apply_resets(eng)
    assert int(eng.frame[0].item()) == 50
    assert torch.allclose(eng.q[0], saved_q0)
    assert int(cache.lineage[0].item()) == 1
    assert cache.snapshot_stats()["carried_boundary_hits"] == 1

    # Test pre-failure branch pool ingestion & reset
    cfg_br = parse_carried_state_config({
        "enabled": True,
        "segment_frames": 50,
        "cache_slots": 256,
        "carried_prob": 0.0,
        "branch_pool_size": 64,
        "branch_prob": 1.0,
        "frame0_prob": 0.0,
        "start_frac": 0.0,
    })
    assert cfg_br is not None
    cache_br = CarriedStateCache(num_envs=2, ends=ends, nq=36, nv=35, dof=29, cfg=cfg_br, device="cpu")
    bq = torch.full((3, 36), 3.25)
    bv = torch.full((3, 35), -0.5)
    bact = torch.full((3, 29), 0.125)
    bprev = torch.full((3, 58), 0.25)
    written = cache_br.ingest_branch_states(
        torch.tensor([1, 1, 1], dtype=torch.int32),
        torch.tensor([260, 275, 290], dtype=torch.int32),
        bq, bv, bact, bprev,
    )
    assert written == 3
    eng2 = SimpleNamespace(
        ref=ref,
        clip=torch.tensor([0, 0], dtype=torch.int32),
        frame=torch.tensor([10, 10], dtype=torch.int32),
        done=torch.tensor([True, False], dtype=torch.bool),
        q=torch.zeros((2, 36), dtype=torch.float32),
        v=torch.zeros((2, 35), dtype=torch.float32),
        act=torch.zeros((2, 29), dtype=torch.float32),
        residual_history=torch.zeros((2, 58), dtype=torch.float32),
        stats=torch.zeros((2, 4), dtype=torch.float32),
    )
    cache_br.apply_resets(eng2)
    assert int(eng2.clip[0].item()) == 1
    assert int(eng2.frame[0].item()) in (260, 275, 290)
    assert torch.allclose(eng2.q[0], torch.full((36,), 3.25))
    assert cache_br.snapshot_stats()["carried_branch_hits"] == 1


def test_clearance_barrier_exact_geometry_and_survival_boundary():
    assert parse_clearance_barrier_config(None) is None
    assert parse_clearance_barrier_config({"enabled": False}) is None

    # Exact segment-to-segment distance checks
    p0 = torch.tensor([[0.0, 0.0, 0.0]])
    q0 = torch.tensor([[0.0, 0.0, 1.0]])
    p1 = torch.tensor([[0.15, 0.0, 0.2]])
    q1 = torch.tensor([[0.15, 0.0, 0.8]])
    d = _seg_seg_dist_torch(p0, q0, p1, q1)
    assert float(d.item()) == pytest.approx(0.15, abs=1e-6)

    m = _load_meshless_g1_model()
    cfg = parse_clearance_barrier_config({
        "enabled": True,
        "leg_margin": 0.05,
        "leg_weight": 1.0,
        "pair_clip": 2.0,
        "survival_beta": 0.5,
    })
    assert isinstance(cfg, ClearanceBarrierConfig)
    pairs = extract_collision_capsule_pairs(m, cfg)
    # G1 has 5 left-leg capsules (hip, thigh, shin, brace, foot4) x 5 right-leg minus excluded hip_roll pair
    assert len(pairs["b0"]) >= 16

    barrier = ClearanceBarrier(m, cfg, device="cpu", root_z_err=0.25)
    d_mj = mj.MjData(m)
    mujoco_q = np.zeros(m.nq, dtype=np.float64)
    mujoco_q[2] = 0.793
    mujoco_q[3] = 1.0
    d_mj.qpos[:] = mujoco_q
    mj.mj_forward(m, d_mj)

    # Nominal stand pose -> legs ~13-18cm apart -> zero leg clearance penalty; near-zero survival penalty
    pos_stand = torch.as_tensor(d_mj.xpos, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
    rot_stand = torch.as_tensor(d_mj.xquat, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
    q_t = torch.as_tensor(d_mj.qpos, dtype=torch.float32).unsqueeze(0).repeat(2, 1)
    ref = torch.zeros((10, G1.ref_width), dtype=torch.float32)
    ref[:, 2] = 0.793
    ref[:, 3] = 1.0
    # Make env 1 drop pelvis height by 0.24m (right near 0.25m termination cliff!) and pull legs together
    q_t[1, 2] = 0.793 - 0.24
    # Pull right leg bodies onto left leg positions in env 1 -> guaranteed leg overlap!
    for idx_k in range(barrier.num_pairs):
        pos_stand[1, int(barrier.b1[idx_k].item())] = pos_stand[1, int(barrier.b0[idx_k].item())]

    channels = torch.zeros((2, 4), dtype=torch.float32)
    mock_eng = SimpleNamespace(
        n=2,
        pos=pos_stand,
        rot=rot_stand,
        q=q_t,
        old_frame=torch.tensor([0, 0], dtype=torch.int32),
        channels=channels,
        _gather_ref=lambda idx: ref.index_select(0, idx.long()),
    )
    barrier.apply(mock_eng)
    # Env 0 (clean stand) has tiny or zero penalty; Env 1 (overlapping legs + near fall) has bounded single-min-leg penalty
    # Max possible = -0.02 * (leg_weight * pair_clip + survival_beta) = -0.02 * (2.0 + 0.5) = -0.05
    assert float(channels[0, 3].item()) > float(channels[1, 3].item())
    assert -0.051 <= float(channels[1, 3].item()) < -0.04


def test_thompson_sampling_and_screening_injection():
    torch.manual_seed(0)
    ends = np.array([200, 400, 600, 800], dtype=np.int64)
    ref = torch.zeros((800, G1.ref_width), dtype=torch.float32)
    ref[:, 2] = 0.75
    s = Sampling(
        ref,
        ends,
        fail_mix=0.7,
        fail_decay=0.99,
        thompson_sampling=True,
        thompson_pool_k=4,
        thompson_pseudo_success=1.0,
        device="cpu",
    )
    # Inject a failure at frame 620 (clip 3, bin 12); refresh() applies one 0.99 decay step -> 19.8
    s.inject_screening_results(fail_frames=[620], fail_boost=20.0)
    assert float(s.screen_boost[12].item()) >= 19.0
    # Sample many times and verify clip 3 is heavily prioritized
    clips, frames = s.sample(4000)
    c3_frac = float((clips == 3).float().mean().item())
    assert c3_frac > 0.35
    assert int(frames.min().item()) >= 0
    assert int(frames.max().item()) < 800


def test_forward_screening_config_and_window_selection():
    assert parse_forward_screening_config(None) is None
    assert parse_forward_screening_config({"enabled": False}) is None
    cfg = parse_forward_screening_config({
        "enabled": True,
        "start_frac": 0.25,
        "interval_frac": 0.15,
        "shard_size": 2,
        "max_steps_per_clip": 500,
    })
    assert isinstance(cfg, ForwardScreeningConfig)
    mock_world = SimpleNamespace(
        ends=torch.tensor([300, 1500, 1800, 2200], dtype=torch.int32),
        sampler=SimpleNamespace(excluded_clip_set=frozenset()),
    )
    sc = ForwardPhysicsScreener(mock_world, cfg)
    assert not sc.should_screen(0.20)
    assert sc.should_screen(0.25)
    # Clip 1 has length 1200 (> 500) -> split into overlapping windows
    wins = sc._select_round_windows()
    clip1_wins = [w for w in wins if w[0] == 1]
    assert len(clip1_wins) >= 3
    assert clip1_wins[0][1] == 300  # starts at frame 0 of clip 1


def test_config_schema_accepts_new_optin_fields():
    cfg = load_config("configs/g1_default.yaml")
    cfg["flashmimic"]["sampler_thompson_sampling"] = True
    cfg["flashmimic"]["sampler_thompson_pool_k"] = 256
    cfg["flashmimic"]["carried_state"] = {"enabled": True, "cache_slots": 4096}
    cfg["flashmimic"]["clearance_barrier"] = {"enabled": True, "leg_margin": 0.04}
    cfg["flashmimic"]["forward_screening"] = {"enabled": True, "start_frac": 0.30}
    res = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)
    assert res.is_runnable
