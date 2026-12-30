"""CPU contracts for the optional compact replay layout and its CUDA launch sites."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flashmimic.algorithms.c51_per import C51PERConfig
from flashmimic.algorithms.replay import InProcessDeviceReplayBuffer, build_replay_batch_transform
from flashmimic.config import load_config, validate_config_structure
from flashmimic.engine import algo
from flashmimic.engine.fast_learner import fused_ring_add_step

G1 = (1749, 2043, 29)
SMALL = (7, 9, 2)


def ring(compact=True, *, dims=SMALL, **kwargs):
    o, c, a = dims
    params = dict(
        capacity=24,
        num_envs=4,
        obs_dim=o,
        critic_dim=c,
        action_dim=a,
        storage_dtype="float16",
        vec_reward_dim=4,
        n_step=3,
        sample_count=20,
        batch_size=20,
        device="cpu",
    )
    if compact:
        params["compact_replay"] = True
    return InProcessDeviceReplayBuffer(**(params | kwargs))


def transition(t, dims=SMALL, n=4):
    o, c, a = dims

    def state(seed):
        rng = torch.Generator().manual_seed(seed)
        obs = torch.randn(n, o, generator=rng)
        critic = torch.randn(n, c, generator=rng)
        if dims == G1:
            critic[:, :730] = obs[:, 1019:]
            critic[:, 1505:1795] = obs[:, 610:900]
        return obs, critic

    obs, critic = state(t)
    nxt, nc = state(t + 1)
    term, tc = state(1000 + t)
    # Env 0 never ends. Other envs include both true terminals and timeouts.
    env = torch.arange(n)
    done = (env != 0) & ((env + t) % 4 == 0)
    channels = torch.randn(n, 4, generator=torch.Generator().manual_seed(2000 + t))
    return dict(
        obs=obs,
        critic=critic,
        next_obs=nxt,
        next_critic=nc,
        actions=torch.randn(n, a, generator=torch.Generator().manual_seed(3000 + t)),
        rewards=channels.sum(1),
        dones=done,
        truncated=done & (env == 2),
        terminal_mask=done,
        terminal_next_obs=term,
        terminal_next_critic=tc,
        vec_rewards=channels,
    )


def append(rb, x, fused):
    if not fused:
        rb.add_step(**x)
        return
    world = SimpleNamespace(
        units=x["actions"],
        obs=x["next_obs"],
        critic=x["next_critic"],
        channels=x["vec_rewards"],
        rewards=x["rewards"],
        done=x["dones"],
        timeout=x["truncated"],
        terminal_obs=x["terminal_next_obs"],
        terminal_critic=x["terminal_next_critic"],
    )
    fused_ring_add_step(rb, x["obs"], x["critic"], world)


def assert_bitwise(actual, expected):
    assert actual.keys() == expected.keys()
    for key, tensor in actual.items():
        assert tensor.dtype == expected[key].dtype
        assert torch.equal(
            tensor.contiguous().view(torch.uint8), expected[key].contiguous().view(torch.uint8)
        ), key


def test_g1_memory_manifest_and_single_slot():
    from torch._subclasses.fake_tensor import FakeTensorMode

    # Inspect production shapes without allocating 17 GiB of CPU memory.
    with FakeTensorMode():
        opts = dict(dims=G1, capacity=786432, num_envs=3072, sample_count=8192, batch_size=8192)
        full, rb = ring(False, **opts), ring(**opts)
        assert full._storage_width == 7616 and not full.compact_replay
        assert rb._storage_width == 2801 and rb._critic_store_dim == 1023
        assert rb._gpu_storage.nbytes == 786432 * 2801 * 2
        assert rb._term_storage.nbytes == 131072 * 2772 * 2
        assert rb._term_slot.dtype == torch.int32
        assert rb.storage_manifest["storage_bytes"] == sum(
            t.nbytes
            for t in (
                rb._gpu_storage,
                rb._gpu_scalars,
                rb._gpu_vec_rewards,
                rb._term_storage,
                rb._term_slot,
                rb._term_ptr,
                rb._term_live,
                rb._term_overflow,
                rb._critic_cols,
            )
        )
        assert full.storage_manifest["storage_bytes"] > 2.2 * rb.storage_manifest["storage_bytes"]
        for name in ("_gpu_packed", "_nstep_slots", "_vec_reward_slots"):
            assert len(getattr(rb, name)) == 1 and len(getattr(full, name)) == 2


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("dims", [G1, SMALL])
def test_three_step_parity_every_row_wrap_timeout_and_frontier(dims, fused):
    full, rb = ring(False, dims=dims), ring(dims=dims)
    for t in range(15):
        x = transition(t, dims)
        append(full, x, fused)
        append(rb, x, fused)
        if t == 0:
            with pytest.raises(ValueError, match="committed successor"):
                rb.sample_batch(0, 20)
        if t not in (1, 4, 5, 6, 11, 14):
            continue
        # Use exactly the same committed window for the full reference. Include
        # every eligible start once after fill, including both shorter tails.
        ptr, size = rb.published_ptr - 4, rb._size_int - 4
        indices = (ptr - size + torch.arange(20) % size) % rb.capacity
        full._sample_indices = rb._sample_indices = lambda *args: indices
        expected = full.sample_raw_batch(
            t, 20, visible_ptr_override=ptr, visible_size_override=size
        )
        actual = rb.sample_batch(t, 20)
        assert_bitwise(actual, expected)
        rb._verify_compact_startup(indices, actual, rb.published_ptr)
        if t >= 5:
            assert actual["nstep_active"][[8, 12, 16]].sum(1).tolist() == [3, 2, 1]
            assert actual["truncated"].any() and actual["nstep_truncated"].any()
        keys = ("obs", "actions", "critic", "dones", "truncated", "rewards")
        assert_bitwise(
            rb.read_committed_fields(keys, start_ptr=0)[1],
            full.read_committed_fields(keys, start_ptr=0)[1],
        )
        end, fields = rb.read_committed_fields(("next_obs", "next_critic"), start_ptr=0)
        assert end == ptr
        for key, value in fields.items():
            assert torch.equal(value.float(), expected[key][:size])


@pytest.mark.parametrize("decay", [0, 12])
@pytest.mark.parametrize("per", [False, True])
def test_uniform_and_biased_draws_exclude_frontier_before_per(decay, per):
    opts = dict(
        decay_step=decay, c51_per_cfg=C51PERConfig(enabled=per), sample_count=8, batch_size=8
    )
    full, rb = ring(False, **opts), ring(**opts)
    for t in range(18):
        x = transition(t)
        full.add_step(**x)
        rb.add_step(**x)
        if t == 0:
            continue
        expected = full.sample_raw_batch(
            t, 8, visible_ptr_override=rb.published_ptr - 4, visible_size_override=rb._size_int - 4
        )
        assert_bitwise(rb.sample_batch(t, 8), expected)
        if per:
            assert torch.equal(rb.c51_per.last_chosen_indices, full.c51_per.last_chosen_indices)


@pytest.mark.parametrize("dims,nstep", [((7, 0, 2), 1), (SMALL, 2), (G1, 3)])
def test_float32_lazy_slot_and_mirror_filter(dims, nstep):
    opts = dict(dims=dims, n_step=nstep, storage_dtype="float32")
    full, rb = ring(False, **opts), ring(**opts)
    for t in range(8):
        x = transition(t, dims)
        full.add_step(**x)
        rb.add_step(**x)
    expected = full.sample_raw_batch(5, 20, visible_ptr_override=28, visible_size_override=20)
    actual = rb.sample_batch(5, 20, slot=1)
    assert_bitwise(actual, expected)
    assert len(rb._gpu_packed) == 2
    if dims == G1:
        ap = load_config("g1_default.yaml")["algo"]["algo_params"]
        mirror = build_replay_batch_transform(ap["replay_batch_transform"])
        mirror._bind(torch.device("cpu"))
        mirror._sym_checks = {
            name: (torch.tensor(cols), torch.tensor(-2.0), torch.tensor(2.0), width)
            for name, cols, width in (
                ("actor", [0, 610], 1749),
                ("critic", [0, 800, 1506, 1800], 2043),
            )
        }
        indices = rb._sample_indices(5, 32, 24, False)
        mask = torch.ones(20, dtype=torch.bool)
        assert torch.equal(
            rb._filter_fused_mirror_mask(indices, mask, mirror, 32),
            mirror.filter_mirror_mask(expected, mask),
        )
        mirror.probability = 1.0
        target = mirror(expected)
        rb._verify_compact_startup(
            indices, target, 32, mirror.filter_mirror_mask(expected, mask), mirror._tables
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("obs", float("nan")),
        ("actions", float("-inf")),
        ("next_obs", 65505.0),
        ("next_critic", float("inf")),
        ("terminal_next_obs", float("nan")),
        ("terminal_next_critic", -70000.0),
        ("vec_rewards", float("inf")),
    ],
)
@pytest.mark.parametrize("fused", [False, True])
def test_nonfinite_latch_matches_standard(field, value, fused):
    x = transition(2)
    x[field][2 if field.startswith("terminal") else 0, 0] = value
    full, rb = ring(False), ring()
    for replay in (full, rb):
        if fused:
            append(replay, x, True)
        else:
            with pytest.raises(FloatingPointError):
                append(replay, x, False)
        assert replay.has_nonfinite_latch()
        with pytest.raises(FloatingPointError):
            replay.sample_batch(1, 20)
    assert full.nonfinite_fields() == rb.nonfinite_fields()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 65505.0])
def test_g1_startup_guard_preserves_fused_latch(value):
    x = transition(0, G1)
    x["critic"][0, 1505] = value
    rb = ring(dims=G1)
    append(rb, x, True)
    assert rb.nonfinite_fields() == ["critic"]
    with pytest.raises(FloatingPointError, match="critic"):
        rb.check_nonfinite()


def test_g1_layout_guard_and_full_steps_only():
    with pytest.raises(TypeError, match="bool"):
        ring(compact_replay="false")
    with pytest.raises(ValueError, match="full num_envs"):
        ring().add_step(**transition(1, n=3))
    for col in (0, 1505):
        x = transition(0, G1)
        x["critic"][2, col] += 1.0
        with pytest.raises(ValueError, match="G1 critic"):
            ring(dims=G1).add_step(**x)


def test_side_pool_wrap_and_overflow_fail_closed():
    rb = ring(capacity=8192, num_envs=2048)
    for t in range(5):
        x = transition(t, n=2048)
        x["dones"].copy_(torch.arange(2048) % 2 == 0)
        rb.add_step(**x)
    assert rb._term_ptr.item() == 5120 and rb._term_live.item() == 4096
    assert torch.equal(rb._compact_next(torch.tensor([0]))[0, :7], x["terminal_next_obs"][0].half())
    x["dones"].fill_(True)
    with pytest.raises(RuntimeError, match="terminal pool exhausted"):
        rb.add_step(**x)
    with pytest.raises(RuntimeError, match="terminal pool exhausted"):
        rb.sample_batch(1, 20)


@pytest.mark.parametrize("section", [None, "training", "algo_params"])
def test_opt_in_config_passed_to_flashsac(section, monkeypatch):
    cfg = load_config("g1_default.yaml")
    if section:
        dest = cfg["training"] if section == "training" else cfg["algo"][section]
        dest["compact_replay"] = True
    validate_config_structure(cfg)
    monkeypatch.setattr(algo, "make_learner", lambda *a, **kw: None)

    class Constructed(Exception):
        pass

    def inspect(**kwargs):
        assert kwargs["compact_replay"] is (section is not None)
        raise Constructed

    monkeypatch.setattr("flashmimic.algorithms.replay.InProcessDeviceReplayBuffer", inspect)
    with pytest.raises(Constructed):
        algo.FlashSAC(cfg)


@pytest.mark.parametrize(
    "path,kernel",
    [
        ("algorithms/n_step_triton.py", "pack_three_mirror_direct_compact"),
        ("algorithms/n_step_triton.py", "_store_terminal_columns"),
        ("engine/fast_learner.py", "_ring_add_step_kernel"),
    ],
)
def test_triton_launch_matches_kernel_signature(path, kernel):
    source = Path(__file__).parents[1] / "src" / "flashmimic" / path
    tree = ast.parse(source.read_text())
    compile(tree, str(source), "exec")
    (definition,) = [
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == kernel
    ]
    (launch,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Subscript)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == kernel
    ]
    assert len(launch.args) == len(definition.args.args)
    assert [k.arg for k in launch.keywords] == ["num_warps"]
