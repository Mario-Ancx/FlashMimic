"""CPU-only parity tests for Warp's per-environment reference windows."""

from types import SimpleNamespace

import pytest
import torch

from flashmimic.config import load_config, validate_flashmimic_config
from flashmimic.engine.runner import validate_training_config
from flashmimic.robots import G1, T800


def test_cache_opt_in():
    cfg = load_config("g1_rtx4090_24gb.yaml")
    assert cfg["flashmimic"]["gpu_ref_cache_frames"] == 0
    for width in (0, 54, 128):
        cfg["flashmimic"]["gpu_ref_cache_frames"] = width
        resolved = validate_training_config(cfg, allow_uniform_fallback=True)
        assert resolved.motion_table_storage == "cpu_pinned"
        assert resolved.gpu_ref_cache_frames == width
        assert resolved.to_manifest()["gpu_ref_cache_frames"] == width
        assert resolved.raw_config["flashmimic"]["gpu_ref_cache_frames"] == width


@pytest.mark.parametrize("bad", [-1, False, True, 53, 1, 128.0, "128", None])
def test_invalid_cache_width(bad):
    cfg = load_config("g1_rtx4090_24gb.yaml")
    cfg["flashmimic"]["gpu_ref_cache_frames"] = bad
    for validate in (validate_training_config, validate_flashmimic_config):
        with pytest.raises(ValueError, match="gpu_ref_cache_frames"):
            validate(cfg)


def test_cache_width_uses_configured_horizon():
    cfg = load_config("g1_default.yaml")
    fm = cfg["flashmimic"]
    fm["gpu_ref_cache_frames"] = 128
    fm["future_frame_offsets"][-1] = 125
    with pytest.raises(ValueError, match="129"):
        validate_flashmimic_config(cfg)


@pytest.fixture
def warp_cpu():
    wp = pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    wp.init()
    with wp.ScopedDevice("cpu"):
        yield wp


def test_direct_cache_option(warp_cpu):
    pytest.importorskip("unilab")
    from flashmimic.engine.unilab_direct import FlashMimicDirectEnvCfg, _resolve_run_config

    cfg = FlashMimicDirectEnvCfg(run_config=load_config("g1_rtx4090_24gb.yaml"))
    assert _resolve_run_config(cfg)["flashmimic"]["gpu_ref_cache_frames"] == 0
    cfg.gpu_ref_cache_frames = 128
    assert _resolve_run_config(cfg)["flashmimic"]["gpu_ref_cache_frames"] == 128
    cfg.gpu_ref_cache_frames = False
    with pytest.raises(ValueError, match="gpu_ref_cache_frames"):
        _resolve_run_config(cfg)
    cfg.gpu_ref_cache_frames = 0
    cfg.run_config["flashmimic"]["gpu_ref_cache_frames"] = 64
    assert _resolve_run_config(cfg)["flashmimic"]["gpu_ref_cache_frames"] == 64


def _engine(wp, spec, width, reward):
    """Use production argument binding and launches with deterministic CPU buffers."""
    from flashmimic.engine import acceleration_gate as ag, dynamic_physics as dp, sim

    e = sim.TrainingEngine.__new__(sim.TrainingEngine)
    e.device = torch.device("cpu")
    n, d, support = 4, spec.dof, 3
    rng = torch.Generator().manual_seed(113)

    def rand(*shape):
        return torch.randn(*shape, generator=rng) * 0.15

    def ints(values):
        return torch.tensor(values, dtype=torch.int32)

    e.n, e.spec, e.seed, e.train = n, spec, 271, 2
    e.ref = rand(409, spec.ref_width)
    e._wp_ref = wp.from_torch(e.ref)
    e.ends = ints([200, 207, 409])
    e.clip = ints([0, 0, 1, 2])
    e.frame = ints([0, 38, 200, 408])
    e.old_frame = e.frame.clone()
    e.gpu_ref_cache_frames = width
    e.future_offsets = ints(sim.MULTISCALE_1S_FUTURE_OFFSETS)
    e._max_future = 50
    e.obs_rng = ints([2, 17, 32, 59])
    e.flags = torch.zeros(n, 3, dtype=torch.int32)
    e.done = torch.zeros(n, dtype=torch.bool)
    e.control = [None] * 5 + [ints(list(reversed(range(d))))]
    e.q, e.v, e.default, e.act = rand(n, d + 7), rand(n, d + 6), rand(n, d), rand(n, d)
    e.obs, e.critic = rand(n, spec.actor_dim), rand(n, spec.critic_dim(support))
    e.terminal_obs, e.terminal_critic = e.obs.clone(), e.critic.clone()
    e.pos, e.rot, e.cv, e.com = rand(n, 14, 3), rand(n, 14, 4), rand(n, 14, 6), rand(n, 14, 3)
    e.ids, e.ankle_i32, e.body_roles = (
        ints(range(14)),
        ints(spec.ankle_joint_indices),
        ints(spec.body_role_indices),
    )
    e.contacts = SimpleNamespace(
        peak=rand(n, support + 2).abs() * 40,
        ids_i32=ints(range(support)),
        num_support=support,
    )
    e.ankle_before, e.stats, e.score = rand(n, 4), rand(n, 4), rand(n, 4)
    e.stats[0, 3] = 1.0
    e.limits = torch.tensor([[-0.8, 0.8]]).repeat(d, 1)
    e.delta, e.error, e.channels = rand(n, 25, 2), rand(n, 2), rand(n, 4)
    e.acc_weight, e.acc_gate = torch.tensor([0.8]), torch.ones(n)
    e._ground_z_5pt, e.use_terrain_ground_z = rand(n, 5), False
    e.upright_anchor_z, e._head_off_vec = spec.upright_anchor_z, wp.vec3(*spec.head_spec[1])
    e.fine_mode_id, e.reg_scale = 2, 1.2
    e.hardware_dr = None
    e.transition = lambda initial, skip_obs: None  # Set post-transition frames explicitly.
    e._acc_gate_layout = ag.resolve_ref_acc_layout(spec.ref_width, d, spec=spec)
    e.acc_gate_cfg = None
    if reward != "plain":
        e.acc_gate_cfg = ag.AccelerationGateConfig(
            window_back=4 if reward != "gated" else 2,
            window_fwd=12,
        )
    e._precomputed_w_gate = torch.rand(409, generator=rng) if reward == "precomputed" else None
    e._dynamic_rew_enabled = reward in ("dynamic", "precomputed")
    if e._dynamic_rew_enabled:
        e.command_root = e.q[:, :7].contiguous()
        e._arm_joint_mask = dp.build_arm_joint_mask(spec, e.device)
        e.upper_body_lead_cfg = dp.UpperBodyLeadConfig(lead_frames=3)
        e._dynamic_dummy_terrain = (rand(1, 1, 3), rand(1, 1, 3, 3), rand(1, 1, 3), rand(1, 1))
    e._init_fast_args()
    return e


def _assert_bits(actual, expected):
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_refresh_hits_and_clip_invalidation(warp_cpu):
    e = _engine(warp_cpu, G1, 128, "plain")
    assert e.ref_win.shape == (4, 128, 240)
    assert e.ref_win_base.tolist() == e.ref_win_clip.tolist() == [-1] * e.n
    assert e.clip_starts.tolist() == [0, 200, 207]
    e._fast_transition(1)
    assert e.ref_win_base.tolist() == [0, 36, 200, 406]
    for i, base in enumerate(e.ref_win_base.tolist()):
        rows = torch.arange(base, base + 128).clamp_max(int(e.ends[e.clip[i]]) - 1)
        _assert_bits(e.ref_win[i], e.ref[rows])

    # Change the backing store to prove hits perform no refill, even at hi == base+W-1.
    original = e.ref_win.clone()
    e.ref.add_(1)
    e.frame[0] = 77
    e._fast_transition(0)
    _assert_bits(e.ref_win, original)
    e.old_frame.copy_(e.frame)
    e.frame[0] += 1
    e._fast_transition(0)
    assert e.ref_win_base[0] == 75
    _assert_bits(e.ref_win[0], e.ref[torch.arange(75, 203).clamp_max(199)])
    _assert_bits(e.ref_win[1:], original[1:])

    # Clip 2 numerically fits inside clip 1's padded tail, but its tag must miss.
    e.clip[2], e.frame[2] = 2, 207
    e._fast_transition(2)
    assert e.ref_win_clip[2] == 2 and e.ref_win_base[2] == 207
    _assert_bits(e.ref_win[2], e.ref[207:335])


@pytest.mark.parametrize("spec", [G1, T800], ids=["g1", "t800"])
@pytest.mark.parametrize(
    "reward,width",
    [
        ("plain", 54),
        ("gated", 54),
        ("dynamic", 128),
        ("precomputed", 128),
        ("wide_gate", 54),
    ],
)
def test_cached_fast_step_bitwise_parity(warp_cpu, spec, reward, width):
    from flashmimic.engine import fast_env

    stock = _engine(warp_cpu, spec, 0, reward)
    cached = _engine(warp_cpu, spec, width, reward)
    assert stock._ref_refresh_args is None and not hasattr(stock, "ref_win")
    assert stock._fe_obs_kernel is fast_env.build_obs_2d
    assert cached._fe_obs_kernel is fast_env.build_obs_2d_cached
    assert cached._fe_critic_kernel is fast_env.fused_critic_2d_cached
    assert cached._cache_rewards == (reward != "wide_gate")

    # First/last frames, a short clip, hits, the last hit and first miss,
    # then a masked autoreset to different clips (including a backwards jump).
    for initial, first in [(1, 0), (0, 1), (0, width - 51), (0, width - 50), (2, 200)]:
        for e in (stock, cached):
            e.old_frame.copy_(e.frame)
            if initial == 0:
                e.old_frame[0] = first - 1
                e.frame[0] = first
                e.frame[1] += 1
                e.frame[2] += 1
                e.done[2:] = True
            elif initial == 2:
                e.done[:] = torch.tensor([True, False, True, True])
                e.flags[:, 0] = e.done
                e.clip[:] = torch.tensor([1, 0, 2, 0])
                e.frame[:] = torch.tensor([200, e.frame[1], 207, 125])
                e.old_frame.copy_(e.frame)
            e._fast_transition(initial)
            e._fast_rewards()
            e._fast_critic({1: 0, 0: 1, 2: 2}[initial])
        for field in (
            "obs",
            "critic",
            "terminal_obs",
            "terminal_critic",
            "channels",
            "acc_gate",
            "delta",
            "error",
            "obs_rng",
        ):
            _assert_bits(getattr(cached, field), getattr(stock, field))
        assert torch.equal(cached.ref_win_clip, cached.clip)
