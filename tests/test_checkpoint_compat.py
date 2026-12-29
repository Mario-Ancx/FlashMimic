"""Tests for checkpoint save/load, EMA/SWA aggregation, weights_only safety, and ONNX export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from flashmimic.algorithms.actors import build_resrms_actor
from flashmimic.algorithms.checkpoint import ACTOR_PACK_SCHEMA, load_actor_checkpoint
from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
from flashmimic.cli import export as cli_export
from flashmimic.config import load_config
from flashmimic.engine.runner import build_swa_actor_state, save_run_artifacts, validate_training_config
from flashmimic.engine.schedule import ClockSnapshot
from flashmimic.robots import G1


def _make_actor_and_norm(hidden_dim: int = 64, num_blocks: int = 1):
    torch.manual_seed(5)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        device="cpu",
        goal_dim=G1.goal_dim,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        hyperspherical_norm=True,
        exact_reflection_equivariance=True,
    ).eval()
    obs_norm_sd = {
        "_mean": torch.randn(1, G1.actor_dim, dtype=torch.float32) * 0.2,
        "_std": torch.rand(1, G1.actor_dim, dtype=torch.float32) + 0.5,
        "count": torch.tensor(10000, dtype=torch.int64),
    }
    return actor, obs_norm_sd


def test_actor_pack_ema_swa_and_weights_only_safety(tmp_path: Path) -> None:
    actor, obs_norm_sd = _make_actor_and_norm()
    cfg = load_config("configs/g1_default.yaml")
    cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=1, hyperspherical_norm=True
    )
    semantics = {
        "schema_version": 1,
        "kind": "custom",
        "builder": "flashmimic.algorithms.actors:build_resrms_actor",
        "kwargs": {
            "goal_dim": G1.goal_dim,
            "hidden_dim": 64,
            "num_blocks": 1,
            "hyperspherical_norm": True,
            "exact_reflection_equivariance": True,
        },
        "obs_dim": G1.actor_dim,
        "action_dim": G1.dof,
    }
    actor_ema, _ = _make_actor_and_norm()
    with torch.no_grad():
        for p_e, p_r in zip(actor_ema.parameters(), actor.parameters(), strict=True):
            p_e.copy_(p_r * 0.5)

    ckpt_path = tmp_path / "actor_ema.pt"
    torch.save(
        {
            "schema": ACTOR_PACK_SCHEMA,
            "actor": actor.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": semantics,
            "actor_ema": {"half_lives": [5000.0], "states": [actor_ema.state_dict()]},
            "portable_run_config": {"config": cfg},
        },
        ckpt_path,
    )

    x = torch.randn(4, G1.actor_dim)
    restored_raw = load_actor_checkpoint(ckpt_path, device="cpu")
    with torch.inference_mode():
        mean_ref, _ = actor.get_mean_and_std((x - obs_norm_sd["_mean"]) / (obs_norm_sd["_std"] + 1e-2), training=False)
        ref_act = torch.tanh(mean_ref)
    torch.testing.assert_close(restored_raw.deterministic_action(x), ref_act, atol=1e-6, rtol=0.0)

    restored_ema = load_actor_checkpoint(ckpt_path, device="cpu", ema_half_life=5000.0)
    assert float((restored_raw.deterministic_action(x) - restored_ema.deterministic_action(x)).abs().max()) > 1e-3

    # Safe weights_only=True rejects arbitrary pickled non-tensor objects.
    bad_ckpt = tmp_path / "untrusted.pt"
    torch.save({"actor": {}, "non_tensor_obj": Path("example")}, bad_ckpt)
    with pytest.raises(ValueError, match="Safe weights_only=True load failed"):
        load_actor_checkpoint(bad_ckpt, device="cpu")

    # FP64 SWA arithmetic average across 3 states.
    swa, _ = build_swa_actor_state(
        [
            {"w": torch.tensor([1.0, 2.0]), "tag": torch.tensor(10, dtype=torch.int64)},
            {"w": torch.tensor([4.0, 5.0]), "tag": torch.tensor(10, dtype=torch.int64)},
            {"w": torch.tensor([7.0, 8.0]), "tag": torch.tensor(10, dtype=torch.int64)},
        ],
        reproject_unit_linear=False,
    )
    torch.testing.assert_close(swa["w"], torch.tensor([4.0, 5.0]))
    assert int(swa["tag"].item()) == 10


def test_full_learner_save_reload_and_export_roundtrip(tmp_path: Path) -> None:
    cfg = load_config("configs/g1_default.yaml")
    cfg["algo"].update(num_envs=4, batch_size=4, replay_buffer_n=16, learning_starts=1)
    cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=1, hyperspherical_norm=True
    )
    cfg["training"]["log_dir"] = str(tmp_path / "run_out")
    resolved = validate_training_config(
        cfg, progress_clock="updates", allow_uniform_fallback=True, require_runnable=True, verify_paths=False
    )

    torch.manual_seed(23)
    learner = SonicFlashSACLearner(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        critic_obs_dim=16,
        device="cpu",
        use_amp=False,
        use_compile=False,
        obs_normalization=True,
        actor_config=cfg["algo"]["algo_params"]["actor_config"],
        actor_ema_half_lives=[5000.0],
        critic_hidden_dim=64,
        critic_num_blocks=1,
    )
    snap = ClockSnapshot(
        progress_clock="updates", progress=1.0, env_steps=2, critic_updates=4, actor_updates=4,
        total_env_steps=2, total_critic_updates=4, total_actor_updates=4,
        prefill_steps=0, graph_warmup_steps=0, total_collection_calls=2, pure_train_elapsed_s=1.0,
    )
    saved = save_run_artifacts(
        tmp_path / "run_out",
        resolved,
        snap,
        learner=learner,
        swa_actor_states=[{k: v.detach().cpu().clone() for k, v in learner.actor.state_dict().items()}],
    )
    final_pt = Path(saved["final_checkpoint"])
    assert final_pt.is_file() and Path(saved["run_config"]).is_file()

    restored = load_actor_checkpoint(final_pt, device="cpu")
    assert restored.metadata["source_kind"] == "full_learner_checkpoint"
    assert restored.deterministic_action(torch.zeros((2, G1.actor_dim))).shape == (2, G1.dof)

    bundle_dir = tmp_path / "export_bundle"
    assert cli_export.main(["--checkpoint", str(final_pt), "--output-dir", str(bundle_dir), "--verify-samples", "4"]) == 0
    rep = json.loads((bundle_dir / "export_report.json").read_text(encoding="utf-8"))
    assert rep["gate1_policy_random"]["gate1_random_pass"] is True
    assert rep["gate1_decoder_random"]["gate1_random_pass"] is True
