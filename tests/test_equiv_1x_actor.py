"""CPU contracts for the single-batch reflection-equivariant ResRMS policy."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from flashmimic.algorithms.actor_ema import ActorEMA
from flashmimic.algorithms.actors import build_resrms_actor
from flashmimic.algorithms.checkpoint import ACTOR_PACK_SCHEMA, load_actor_checkpoint
from flashmimic.algorithms.fast_learner_ops import SonicRowRenormalizer
from flashmimic.algorithms.fast_param_ops import build_fast_normalize_fn
from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
from flashmimic.cli import export as cli_export
from flashmimic.config import load_config
from flashmimic.robots import G1


def _actor(**overrides):
    kwargs = dict(
        goal_dim=G1.goal_dim,
        hidden_dim=1024,
        num_blocks=3,
        hyperspherical_norm=True,
        exact_reflection_equivariance=True,
        equivariant_mode="paired_1x",
        temporal_smoothness_weight=0.015,
    )
    kwargs.update(overrides)
    return build_resrms_actor(
        obs_dim=G1.actor_dim + kwargs.get("height_scan_dim", 0),
        action_dim=G1.dof,
        device="cpu",
        **kwargs,
    )


@torch.no_grad()
def _check_reflection(actor, obs):
    reflected = actor._mirror_obs(obs)
    mean, std = actor.get_mean_and_std(obs, training=False)
    mean_m, std_m = actor.get_mean_and_std(reflected, training=False)
    assert (mean_m - actor._mirror_act(mean)).abs().max() < 1e-5
    assert (std_m - std.index_select(-1, actor._eq_act_perm)).abs().max() < 1e-5


def test_g1_paired_equivariance_through_training():
    torch.manual_seed(17)
    actor = _actor()
    assert actor.in_proj.w.weight.shape == (512, 1749)
    assert actor.encoder[0].fc1.w.weight.shape == (512, 1024)
    assert actor.encoder[0].alpha.shape == actor.post_norm.weight.shape == (512,)
    obs = torch.randn(32, 1749)
    obs[:2] += actor._mirror_obs(obs[:2])
    _check_reflection(actor, obs)
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    for _ in range(2):
        optimizer.zero_grad()
        mean, std = actor.get_mean_and_std(obs, training=True)
        loss = (mean - torch.randn_like(mean)).square().mean() + std.mean()
        loss.backward()
        optimizer.step()
        _check_reflection(actor, obs)
        actor.normalize_parameters()
        _check_reflection(actor, obs)

    # Verify the hidden representation itself, independently of the output projection.
    with torch.no_grad():
        h = actor._encode(obs, training=False)
        h_m = actor._encode(actor._mirror_obs(obs), training=False)
        torch.testing.assert_close(h_m, h.roll(512, dims=-1), atol=1e-5, rtol=0)
        mean, log_std = actor._paired_head(h, len(obs))
        mean_m, log_std_m = actor._paired_head(h.roll(512, dims=-1), len(obs))
        torch.testing.assert_close(mean_m, actor._mirror_act(mean), atol=1e-5, rtol=0)
        torch.testing.assert_close(log_std_m, log_std[:, actor._eq_act_perm], atol=1e-5, rtol=0)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _check_reflection(actor, obs)


def test_single_batch_update_matches_policy_and_smoothness():
    torch.manual_seed(42)
    actor = _actor()
    obs, nxt = torch.randn(2, 16, G1.actor_dim)
    rows = []
    actor.in_proj.register_forward_pre_hook(lambda mod, args: rows.append(args[0].shape[0]))
    both = torch.cat((obs, nxt))
    mean, std = actor.get_mean_and_std(both, training=True)
    _, info = actor(both, training=True)
    assert torch.equal(mean, info["mean"])
    assert torch.equal(std, info["std"])
    mu_t, mu_next = mean.tanh().chunk(2)
    expected = actor.temporal_smoothness_weight * (mu_next - mu_t).square().sum(-1).mean()
    for mirrored in (False, True):
        x, y = (actor._mirror_obs(obs), actor._mirror_obs(nxt)) if mirrored else (obs, nxt)
        with patch("torch.distributions.Normal", wraps=torch.distributions.Normal) as normal:
            _, _, losses = actor.forward_actor_update(x, y)
        mean_t, std_t = normal.call_args.args
        if mirrored:
            torch.testing.assert_close(mean_t, actor._mirror_act(mean[:16]), atol=1e-5, rtol=0)
            torch.testing.assert_close(std_t, std[:16, actor._eq_act_perm], atol=1e-5, rtol=0)
            torch.testing.assert_close(losses["temporal_smoothness"], expected)
        else:
            torch.testing.assert_close(mean_t, mean[:16], atol=1e-5, rtol=0)
            torch.testing.assert_close(std_t, std[:16], atol=1e-5, rtol=0)
            assert torch.equal(losses["temporal_smoothness"], expected)
    assert rows == [32] * 4


@torch.no_grad()
def test_paired_halves_policy_and_update_flops(monkeypatch):
    obs, nxt = torch.randn(2, 32, G1.actor_dim)
    counts = {}
    for label, mode, hadamard in (
        ("output_avg", "output_avg", "1"),
        ("paired_dense", "paired_1x", "0"),
        ("paired_hadamard", "paired_1x", "1"),
    ):
        monkeypatch.setenv("FLASHMIMIC_PAIRED_HADAMARD", hadamard)
        actor = _actor(equivariant_mode=mode)
        with FlopCounterMode(display=False) as policy:
            actor.get_mean_and_std(obs, training=False)
        with FlopCounterMode(display=False) as update:
            actor.forward_actor_update(obs, nxt)
        counts[label] = policy.get_total_flops(), update.get_total_flops()
    for dense, baseline in zip(counts["paired_dense"], counts["output_avg"], strict=True):
        assert dense / baseline == pytest.approx(0.5, abs=0.01)
    for had, baseline in zip(counts["paired_hadamard"], counts["output_avg"], strict=True):
        assert had / baseline < 0.36

    # Verify exact numerical parity between default Hadamard and dense paired_1x paths.
    actor = _actor(equivariant_mode="paired_1x")
    monkeypatch.setenv("FLASHMIMIC_PAIRED_HADAMARD", "1")
    mean_h, std_h = actor.get_mean_and_std(obs, training=False)
    monkeypatch.setenv("FLASHMIMIC_PAIRED_HADAMARD", "0")
    mean_d, std_d = actor.get_mean_and_std(obs, training=False)
    torch.testing.assert_close(mean_h, mean_d, atol=1e-5, rtol=0)
    torch.testing.assert_close(std_h, std_d, atol=1e-5, rtol=0)


@pytest.mark.parametrize("renormalize", [SonicRowRenormalizer, build_fast_normalize_fn])
def test_paired_fast_normalization_and_terrain(renormalize):
    actor = _actor(hidden_dim=64, height_scan_dim=121, height_hidden_dim=32, height_gate_init=0.3)
    with torch.no_grad():
        for param in actor.parameters():
            param.mul_(1.25)
    reference = copy.deepcopy(actor)
    reference.normalize_parameters()
    renormalize(actor)()
    torch.testing.assert_close(actor.state_dict(), reference.state_dict())
    _check_reflection(actor, torch.randn(16, G1.actor_dim + 121))


def test_checkpoint_roundtrip(tmp_path: Path):
    config = load_config("configs/g1_default.yaml")
    cfg = config["algo"]["algo_params"]["actor_config"]
    cfg["kwargs"].update(equivariant_mode="paired_1x", hidden_dim=64, num_blocks=1)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim, action_dim=G1.dof, device="cpu", **cfg["kwargs"]
    ).eval()
    with torch.no_grad():
        actor.post_norm.weight.uniform_(0.5, 1.5)
    ema = ActorEMA(actor, [100])
    ema.update(actor)
    path = tmp_path / "paired.pt"
    state = {
        "schema": ACTOR_PACK_SCHEMA,
        "actor": actor.state_dict(),
        "actor_ema": ema.state_dict(),
        "actor_semantics": {**cfg, "obs_dim": G1.actor_dim, "action_dim": G1.dof},
        "obs_normalizer": {
            "_mean": torch.zeros(1, G1.actor_dim),
            "_std": torch.ones(1, G1.actor_dim),
        },
        "config": config,
    }
    torch.save(state, path)
    obs = torch.randn(8, G1.actor_dim)
    expected = actor.explore(obs / 1.01, deterministic=True)
    for half_life in (None, 100):
        loaded = load_actor_checkpoint(path, device="cpu", ema_half_life=half_life)
        assert torch.equal(loaded.deterministic_action(obs), expected)

    bundle = tmp_path / "bundle"
    args = [
        "--checkpoint",
        str(path),
        "--output-dir",
        str(bundle),
        "--fold-post-norm",
        "--verify-samples",
        "4",
    ]
    assert cli_export.main(args) == 0
    report = json.loads((bundle / "export_report.json").read_text())
    assert report["gate1_policy_random"]["gate1_random_pass"]
    assert report["gate1_decoder_random"]["gate1_random_pass"]
    assert report["decoder_config"]["post_norm_folded"]


def test_mode_validation_and_opt_in():
    with pytest.raises(ValueError, match="equivariant_mode"):
        _actor(equivariant_mode="unknown")
    with pytest.raises(ValueError, match="even hidden_dim"):
        _actor(hidden_dim=63)
    actor = _actor(hidden_dim=63, exact_reflection_equivariance=False)
    assert actor.in_proj.w.weight.shape == (63, G1.actor_dim)
    _check_reflection(
        _actor(hidden_dim=64, hyperspherical_norm=False), torch.randn(4, G1.actor_dim)
    )


@pytest.mark.parametrize("power", [1.0, 1.25])
def test_delayed_actor_powered_cosine(power):
    def learner(every):
        return SonicFlashSACLearner(
            obs_dim=16,
            action_dim=6,
            critic_obs_dim=16,
            device="cpu",
            use_amp=False,
            use_compile=False,
            actor_hidden_dim=32,
            critic_hidden_dim=32,
            actor_num_blocks=1,
            critic_num_blocks=1,
            learning_rate_init=1e-4,
            learning_rate_peak=4e-4,
            learning_rate_end=4e-5,
            learning_rate_warmup_steps=10,
            learning_rate_decay_steps=110,
            actor_update_every=every,
            lr_cosine_power=power,
        )

    base, delayed = learner(1), learner(2)
    expected = 4e-5 + (4e-4 - 4e-5) * 0.5**power
    assert base._lr_for_scheduler_step(base.actor_scheduler, 60) == pytest.approx(expected)
    base.configure_temperature_lr_schedule(temperature_lr=8e-4, temperature_lr_end=8e-5)
    assert base._lr_for_scheduler_step(base.temperature_scheduler, 60) == pytest.approx(4.4e-4)
    assert delayed._lr_for_scheduler_step(delayed.critic_scheduler, 60) == pytest.approx(expected)
    for scheduler in (delayed.actor_scheduler, delayed.temperature_scheduler):
        assert delayed._lr_for_scheduler_step(scheduler, 30) == pytest.approx(expected)
        assert scheduler.base_lrs[0] * scheduler.lr_lambdas[0](30) == pytest.approx(expected)
    delayed.configure_temperature_lr_schedule(temperature_lr=8e-4, temperature_lr_end=8e-5)
    delayed.configure_actor_lr_schedule(warmup_steps=4, decay_steps=44)
    assert delayed._lr_for_scheduler_step(delayed.actor_scheduler, 24) == pytest.approx(expected)
    assert delayed._lr_for_scheduler_step(delayed.temperature_scheduler, 24) == pytest.approx(
        2 * expected
    )
