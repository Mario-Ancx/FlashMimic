"""Fused Triton replay write with fail-closed non-finite detection and CUDA-graphed exploration."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _is_finite_f32(x):
        return tl.abs(x) <= 3.4028234663852886e+38

    @triton.jit
    def _is_representable_storage(x, IS_FP16: tl.constexpr):
        if IS_FP16:
            return tl.abs(x) <= 65504.0
        return tl.abs(x) <= 3.4028234663852886e+38

    @triton.jit
    def _clamp_finite_only(x, is_fin, lim: tl.constexpr):
        return tl.where(is_fin, tl.minimum(tl.maximum(x, -lim), lim), x)

    @triton.jit
    def _ring_add_step_kernel(
        storage_ptr, scalars_ptr, vec_rew_ptr, prev_obs_ptr, next_obs_ptr, term_obs_ptr,
        prev_critic_ptr, next_critic_ptr, term_critic_ptr, act_ptr, done_ptr, trunc_ptr,
        channels_ptr, scalar_rew_ptr, nonfinite_flag_ptr, nonfinite_mask_ptr, clamp_counts_ptr,
        start_ptr, nan_f32, CAP: tl.constexpr, SW: tl.constexpr, OBS: tl.constexpr,
        CRITIC: tl.constexpr, ACT: tl.constexpr, OBS_OFF: tl.constexpr, NOBS_OFF: tl.constexpr,
        ACT_OFF: tl.constexpr, CRITIC_OFF: tl.constexpr, NCRITIC_OFF: tl.constexpr,
        HAS_SCALARS: tl.constexpr, HAS_SCALAR_REW: tl.constexpr, CLAMP_FINITE: tl.constexpr,
        IS_FP16: tl.constexpr,
        term_storage, term_slots, COMPACT: tl.constexpr, DEDUP_G1: tl.constexpr,
        R_COL: tl.constexpr, D_COL: tl.constexpr, T_COL: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        dst_idx = (start_ptr.to(tl.int64) + row) % CAP
        dst = storage_ptr + dst_idx * SW
        is_done, is_trunc = tl.load(done_ptr + row) > 0, tl.load(trunc_ptr + row) > 0
        bad_mask = tl.zeros((), dtype=tl.int32)
        if COMPACT:
            slot = tl.load(term_slots + row).to(tl.int64)
            terminal = term_storage + slot * (SW - ACT)

        c0, c1 = tl.load(channels_ptr + row * 4 + 0), tl.load(channels_ptr + row * 4 + 1)
        c2, c3 = tl.load(channels_ptr + row * 4 + 2), tl.load(channels_ptr + row * 4 + 3)
        f0, f1, f2, f3 = _is_finite_f32(c0), _is_finite_f32(c1), _is_finite_f32(c2), _is_finite_f32(c3)
        bad_mask = bad_mask | tl.where((~f0) | (~f1) | (~f2) | (~f3), 256, 0)
        if HAS_SCALAR_REW:
            raw_rew = tl.load(scalar_rew_ptr + row)
            rew_fin = _is_finite_f32(raw_rew)
            bad_mask = bad_mask | tl.where(~rew_fin, 8, 0)
        if CLAMP_FINITE:
            ch_hits = (
                (f0 & (tl.abs(c0) > 1000.0)).to(tl.int32)
                + (f1 & (tl.abs(c1) > 1000.0)).to(tl.int32)
                + (f2 & (tl.abs(c2) > 1000.0)).to(tl.int32)
                + (f3 & (tl.abs(c3) > 1000.0)).to(tl.int32)
            )
            tl.atomic_add(clamp_counts_ptr + 6, ch_hits, mask=(ch_hits > 0))
            c0, c1 = _clamp_finite_only(c0, f0, 1000.0), _clamp_finite_only(c1, f1, 1000.0)
            c2, c3 = _clamp_finite_only(c2, f2, 1000.0), _clamp_finite_only(c3, f3, 1000.0)
            rew = c0 + c1 + c2 + c3
            if HAS_SCALAR_REW:
                rew = tl.where(rew_fin, rew, raw_rew)
        else:
            if HAS_SCALAR_REW:
                rew = raw_rew
            else:
                rew = c0 + c1 + c2 + c3
        if HAS_SCALARS:
            bad_mask = bad_mask | tl.where(~_is_finite_f32(rew), 8, 0)
        else:
            bad_mask = bad_mask | tl.where(~_is_representable_storage(rew, IS_FP16), 8, 0)

        offs_a = tl.arange(0, 64)
        am = offs_a < ACT
        a = tl.load(act_ptr + row * ACT + offs_a, mask=am, other=0.0)
        a_fin = _is_finite_f32(a)
        a_bad = tl.sum((am & (~a_fin)).to(tl.int32), axis=0)
        if CLAMP_FINITE:
            a_hits = tl.sum((am & a_fin & (tl.abs(a) > 60000.0)).to(tl.int32), axis=0)
            tl.atomic_add(clamp_counts_ptr + 2, a_hits, mask=(a_hits > 0))
            a = _clamp_finite_only(a, a_fin, 60000.0)
        a_bad = a_bad + tl.sum((am & (~_is_representable_storage(a, IS_FP16))).to(tl.int32), axis=0)
        bad_mask = bad_mask | tl.where(a_bad > 0, 4, 0)
        tl.store(dst + ACT_OFF + offs_a, a.to(dst.dtype.element_ty), mask=am)

        offs = tl.arange(0, BLOCK)
        no_src = tl.where(is_done, term_obs_ptr, next_obs_ptr)
        po_bad = tl.zeros((), dtype=tl.int32)
        no_bad = tl.zeros((), dtype=tl.int32)
        for base in tl.static_range(0, OBS, BLOCK):
            col = base + offs
            m = col < OBS
            po = tl.load(prev_obs_ptr + row * OBS + col, mask=m, other=0.0)
            no = tl.load(no_src + row * OBS + col, mask=m, other=0.0)
            po_f, no_f = _is_finite_f32(po), _is_finite_f32(no)
            po_bad = po_bad + tl.sum((m & (~po_f)).to(tl.int32), axis=0)
            no_bad = no_bad + tl.sum((m & (~no_f)).to(tl.int32), axis=0)
            if CLAMP_FINITE:
                po_h = tl.sum((m & po_f & (tl.abs(po) > 60000.0)).to(tl.int32), axis=0)
                no_h = tl.sum((m & no_f & (tl.abs(no) > 60000.0)).to(tl.int32), axis=0)
                tl.atomic_add(clamp_counts_ptr + 0, po_h, mask=(po_h > 0))
                tl.atomic_add(clamp_counts_ptr + 1, no_h, mask=(no_h > 0))
                po, no = _clamp_finite_only(po, po_f, 60000.0), _clamp_finite_only(no, no_f, 60000.0)
            po_bad = po_bad + tl.sum((m & (~_is_representable_storage(po, IS_FP16))).to(tl.int32), axis=0)
            no_bad = no_bad + tl.sum((m & (~_is_representable_storage(no, IS_FP16))).to(tl.int32), axis=0)
            tl.store(dst + OBS_OFF + col, po.to(dst.dtype.element_ty), mask=m)
            if COMPACT:
                tl.store(terminal + col, no.to(dst.dtype.element_ty), mask=m & is_done)
            else:
                tl.store(dst + NOBS_OFF + col, no.to(dst.dtype.element_ty), mask=m)
        bad_mask = bad_mask | tl.where(po_bad > 0, 1, 0) | tl.where(no_bad > 0, 2, 0)

        nc_src = tl.where(is_done, term_critic_ptr, next_critic_ptr)
        pc_bad = tl.zeros((), dtype=tl.int32)
        nc_bad = tl.zeros((), dtype=tl.int32)
        for base in tl.static_range(0, CRITIC, BLOCK):
            col = base + offs
            m = col < CRITIC
            pc = tl.load(prev_critic_ptr + row * CRITIC + col, mask=m, other=0.0)
            nc = tl.load(nc_src + row * CRITIC + col, mask=m, other=0.0)
            pc_f, nc_f = _is_finite_f32(pc), _is_finite_f32(nc)
            pc_bad = pc_bad + tl.sum((m & (~pc_f)).to(tl.int32), axis=0)
            nc_bad = nc_bad + tl.sum((m & (~nc_f)).to(tl.int32), axis=0)
            if CLAMP_FINITE:
                pc_h = tl.sum((m & pc_f & (tl.abs(pc) > 60000.0)).to(tl.int32), axis=0)
                nc_h = tl.sum((m & nc_f & (tl.abs(nc) > 60000.0)).to(tl.int32), axis=0)
                tl.atomic_add(clamp_counts_ptr + 4, pc_h, mask=(pc_h > 0))
                tl.atomic_add(clamp_counts_ptr + 5, nc_h, mask=(nc_h > 0))
                pc, nc = _clamp_finite_only(pc, pc_f, 60000.0), _clamp_finite_only(nc, nc_f, 60000.0)
            pc_bad = pc_bad + tl.sum((m & (~_is_representable_storage(pc, IS_FP16))).to(tl.int32), axis=0)
            nc_bad = nc_bad + tl.sum((m & (~_is_representable_storage(nc, IS_FP16))).to(tl.int32), axis=0)
            # Check every input above, even when only unique columns are written.
            if COMPACT:
                if DEDUP_G1:
                    keep = m & (((col >= 730) & (col < 1505)) | (col >= 1795))
                    offset = OBS + col - tl.where(col < 1505, 730, 1020)
                else:
                    keep = m
                    offset = OBS + col
                tl.store(dst + offset, pc.to(dst.dtype.element_ty), mask=keep)
                tl.store(terminal + offset, nc.to(dst.dtype.element_ty), mask=keep & is_done)
            else:
                tl.store(dst + CRITIC_OFF + col, pc.to(dst.dtype.element_ty), mask=m)
                tl.store(dst + NCRITIC_OFF + col, nc.to(dst.dtype.element_ty), mask=m)
        bad_mask = bad_mask | tl.where(pc_bad > 0, 64, 0) | tl.where(nc_bad > 0, 128, 0)

        is_bad = bad_mask != 0
        tl.atomic_or(nonfinite_flag_ptr, 1, mask=is_bad)
        tl.atomic_or(nonfinite_mask_ptr, bad_mask, mask=is_bad)
        rew_out, d_f, t_f = tl.where(is_bad, nan_f32, rew), is_done.to(tl.float32), is_trunc.to(tl.float32)
        tl.store(vec_rew_ptr + dst_idx * 4 + 0, c0)
        tl.store(vec_rew_ptr + dst_idx * 4 + 1, c1)
        tl.store(vec_rew_ptr + dst_idx * 4 + 2, c2)
        tl.store(vec_rew_ptr + dst_idx * 4 + 3, c3)
        if HAS_SCALARS:
            tl.store(scalars_ptr + dst_idx * 3 + 0, rew_out)
            tl.store(scalars_ptr + dst_idx * 3 + 1, d_f)
            tl.store(scalars_ptr + dst_idx * 3 + 2, t_f)
        else:
            tl.store(dst + R_COL, rew_out.to(dst.dtype.element_ty))
            tl.store(dst + D_COL, d_f.to(dst.dtype.element_ty))
            tl.store(dst + T_COL, t_f.to(dst.dtype.element_ty))


def _extract_scalar_reward_tensor(world, channels: torch.Tensor) -> torch.Tensor | None:
    """Return a standalone 1D scalar reward tensor matching ``channels``, or None (e.g., bound methods)."""
    cand = getattr(world, "rewards", None)
    if (
        not isinstance(cand, torch.Tensor)
        or not cand.is_floating_point()
        or cand.ndim != 1
        or cand.shape[0] != channels.shape[0]
        or cand.device != channels.device
    ):
        return None
    if cand.dtype != torch.float32 or not cand.is_contiguous():
        return cand.to(dtype=torch.float32).contiguous()
    return cand


@torch.no_grad()
def _fused_ring_add_step_eager(ring, prev_obs, prev_critic, world) -> tuple[int, int]:
    """Reference eager implementation matching ``_ring_add_step_kernel`` (latch-only, zero wash-to-0)."""
    from flashmimic.algorithms.replay import (
        REPLAY_CLAMP_LIMIT_OBS,
        REPLAY_CLAMP_LIMIT_VEC_REWARD,
        REPLAY_NONFINITE_ACTIONS,
        REPLAY_NONFINITE_CRITIC,
        REPLAY_NONFINITE_NEXT_CRITIC,
        REPLAY_NONFINITE_NEXT_OBS,
        REPLAY_NONFINITE_OBS,
        REPLAY_NONFINITE_REWARDS,
        REPLAY_NONFINITE_VEC_REWARDS,
        _ring_spans,
    )

    n, start = int(prev_obs.shape[0]), ring._ptr_int
    done_b = world.done.bool()
    eff_nobs = torch.where(done_b[:, None], world.terminal_obs, world.obs)
    eff_ncrit = (
        torch.where(done_b[:, None], world.terminal_critic, world.critic)
        if ring._critic_dim > 0
        else None
    )
    channels = world.channels
    raw_scalar = _extract_scalar_reward_tensor(world, channels)
    bad_mask = torch.zeros((), dtype=torch.int32, device=ring._device)
    checks = [
        (REPLAY_NONFINITE_OBS, prev_obs),
        (REPLAY_NONFINITE_NEXT_OBS, eff_nobs),
        (REPLAY_NONFINITE_ACTIONS, world.units),
        (REPLAY_NONFINITE_VEC_REWARDS, channels),
    ]
    if raw_scalar is not None:
        checks.append((REPLAY_NONFINITE_REWARDS, raw_scalar))
    if ring._critic_dim > 0:
        checks.append((REPLAY_NONFINITE_CRITIC, prev_critic))
        assert eff_ncrit is not None
        checks.append((REPLAY_NONFINITE_NEXT_CRITIC, eff_ncrit))
    for bit, tensor in checks:
        bad_mask = bad_mask | ((~torch.isfinite(tensor).all()).to(torch.int32) * bit)

    if getattr(ring, "_clamp_finite_rewards_in_replay", False):
        po = ring._clamp_finite_only_and_record(prev_obs, REPLAY_CLAMP_LIMIT_OBS, "obs")
        no = ring._clamp_finite_only_and_record(eff_nobs, REPLAY_CLAMP_LIMIT_OBS, "next_obs")
        act = ring._clamp_finite_only_and_record(world.units, REPLAY_CLAMP_LIMIT_OBS, "actions")
        ch = ring._clamp_finite_only_and_record(channels, REPLAY_CLAMP_LIMIT_VEC_REWARD, "vec_rewards")
        pc = (
            ring._clamp_finite_only_and_record(prev_critic, REPLAY_CLAMP_LIMIT_OBS, "critic")
            if ring._critic_dim > 0
            else None
        )
        nc = (
            ring._clamp_finite_only_and_record(eff_ncrit, REPLAY_CLAMP_LIMIT_OBS, "next_critic")
            if (ring._critic_dim > 0 and eff_ncrit is not None)
            else None
        )
        rew = ch.sum(dim=1)
        if raw_scalar is not None:
            rew = torch.where(torch.isfinite(raw_scalar), rew, raw_scalar)
    else:
        po, no, act, ch, pc, nc = prev_obs, eff_nobs, world.units, channels, prev_critic, eff_ncrit
        rew = raw_scalar if raw_scalar is not None else ch.sum(dim=1)
    bad_mask = bad_mask | ((~torch.isfinite(rew).all()).to(torch.int32) * REPLAY_NONFINITE_REWARDS)

    is_fp16 = ring._storage_dtype == torch.float16
    fp16_max = 65504.0

    def _storage_ok(tensor: torch.Tensor) -> torch.Tensor:
        if is_fp16:
            return torch.isfinite(tensor) & (tensor.abs() <= fp16_max)
        return torch.isfinite(tensor)

    storage_checks: list[tuple[int, torch.Tensor]] = [
        (REPLAY_NONFINITE_OBS, po),
        (REPLAY_NONFINITE_NEXT_OBS, no),
        (REPLAY_NONFINITE_ACTIONS, act),
    ]
    if ring._gpu_scalars is None:
        storage_checks.append((REPLAY_NONFINITE_REWARDS, rew))
    if ring._critic_dim > 0 and pc is not None and nc is not None:
        storage_checks.append((REPLAY_NONFINITE_CRITIC, pc))
        storage_checks.append((REPLAY_NONFINITE_NEXT_CRITIC, nc))
    for bit, tensor in storage_checks:
        bad_mask = bad_mask | ((~_storage_ok(tensor).all()).to(torch.int32) * bit)

    ring._nonfinite_field_mask.bitwise_or_(bad_mask)
    ring._nonfinite_flag.bitwise_or_((bad_mask != 0).to(torch.int32))
    if getattr(ring, "_trace_finite", False) and int(bad_mask.item()) != 0:
        ring.check_nonfinite(context="fused_ring_add_step_data")

    row_bad = (
        ~torch.isfinite(prev_obs).all(dim=1)
        | ~torch.isfinite(eff_nobs).all(dim=1)
        | ~torch.isfinite(world.units).all(dim=1)
        | ~torch.isfinite(channels).all(dim=1)
        | ~torch.isfinite(rew)
        | ~_storage_ok(po).all(dim=1)
        | ~_storage_ok(no).all(dim=1)
        | ~_storage_ok(act).all(dim=1)
    )
    if ring._gpu_scalars is None:
        row_bad = row_bad | ~_storage_ok(rew)
    if ring._critic_dim > 0 and eff_ncrit is not None and pc is not None and nc is not None:
        row_bad = (
            row_bad
            | ~torch.isfinite(prev_critic).all(dim=1)
            | ~torch.isfinite(eff_ncrit).all(dim=1)
            | ~_storage_ok(pc).all(dim=1)
            | ~_storage_ok(nc).all(dim=1)
        )
    rew_out = torch.where(row_bad, ring._nan_f32, rew)
    scalars = torch.stack([rew_out, done_b.float(), world.timeout.bool().float()], dim=1)
    if ring.compact_replay:
        ring._write_compact(po, pc, act, scalars, no, nc, ch)
        return start, start + n
    src_off = 0
    for dst_off, length in _ring_spans(start, start + n, ring.capacity):
        dst = ring._gpu_storage[dst_off : dst_off + length]
        s_sl = slice(src_off, src_off + length)
        dst[:, ring._obs_sl].copy_(po[s_sl])
        dst[:, ring._nobs_sl].copy_(no[s_sl])
        dst[:, ring._act_sl].copy_(act[s_sl])
        if ring._gpu_scalars is not None:
            ring._gpu_scalars[dst_off : dst_off + length].copy_(scalars[s_sl])
        else:
            dst[:, ring._scalar_sl].copy_(scalars[s_sl])
        if ring._critic_dim > 0 and pc is not None and nc is not None:
            dst[:, ring._critic_sl].copy_(pc[s_sl])
            dst[:, ring._ncritic_sl].copy_(nc[s_sl])
        if ring._gpu_vec_rewards is not None:
            ring._gpu_vec_rewards[dst_off : dst_off + length].copy_(ch[s_sl])
        src_off += length
    return start, start + n


@torch.no_grad()
def fused_ring_add_step_data(ring, prev_obs, prev_critic, world) -> tuple[int, int]:
    if (
        not _HAS_TRITON
        or ring._device.type != "cuda"
        or getattr(ring, "_trace_finite", False)
        or ring._critic_dim <= 0
        or ring._gpu_vec_rewards is None
        or (ring.compact_replay and (ring._vec_reward_dim != 4 or ring._action_dim > 64))
    ):
        return _fused_ring_add_step_eager(ring, prev_obs, prev_critic, world)
    n, start = int(prev_obs.shape[0]), ring._ptr_int
    has_scalars = ring._gpu_scalars is not None
    raw_scalar = _extract_scalar_reward_tensor(world, world.channels)
    has_scalar_rew = raw_scalar is not None
    clamp_finite = bool(getattr(ring, "_clamp_finite_rewards_in_replay", False))
    is_fp16 = ring._storage_dtype == torch.float16
    compact = ring.compact_replay
    slots = ring._reserve_terminal_slots(prev_obs, prev_critic, world.done) if compact else None
    _ring_add_step_kernel[(n,)](
        ring._gpu_storage, ring._gpu_scalars if has_scalars else ring._gpu_storage,
        ring._gpu_vec_rewards, prev_obs, world.obs, world.terminal_obs,
        prev_critic, world.critic, world.terminal_critic, world.units,
        world.done.view(torch.uint8), world.timeout.view(torch.uint8), world.channels,
        raw_scalar if has_scalar_rew else world.channels,
        ring._nonfinite_flag, ring._nonfinite_field_mask, ring._finite_clamp_counts,
        start, float("nan"), ring.capacity, ring._storage_width, ring._obs_dim, ring._critic_dim,
        ring._action_dim, ring._obs_sl.start, ring._nobs_sl.start,
        ring._state_width if compact else ring._act_sl.start,
        ring._critic_sl.start, ring._ncritic_sl.start, has_scalars, has_scalar_rew, clamp_finite,
        is_fp16, ring._term_storage if compact else None, slots, compact, ring._dedup_g1,
        ring._rew_col, ring._done_col, ring._trunc_col, 512, num_warps=8,
    )
    return start, start + n


@torch.no_grad()
def fused_ring_commit(ring, start: int, end: int, *, sync_meta: bool = True) -> None:
    if ring._c51_per is not None:
        ring._c51_per.initialize_ring_spans(start, end)
    ring._ptr_int = end
    ring._size_int = min(ring.capacity, ring._size_int + (end - start))
    if sync_meta:
        ring.ptr[0], ring.size[0] = ring._ptr_int, ring._size_int


@torch.no_grad()
def fused_ring_add_step(ring, prev_obs, prev_critic, world) -> None:
    start, end = fused_ring_add_step_data(ring, prev_obs, prev_critic, world)
    fused_ring_commit(ring, start, end, sync_meta=True)


class FastExploreGraph:
    """Single-launch CUDA-graphed correlated exploration writing directly to ``world.units``."""

    def __init__(self, learner, obs: torch.Tensor, dones: torch.Tensor, out_units: torch.Tensor):
        self.learner, self.obs, self.dones, self.out_units = learner, obs, dones, out_units
        self.n, self.device = int(obs.shape[0]), obs.device
        mu = float(getattr(learner.actor, "noise_zeta_mu", 2.0))
        nmax = int(getattr(learner.actor, "noise_zeta_max", 16))
        probs = torch.arange(1, nmax + 1, device=self.device, dtype=torch.float32).pow(-mu)
        self._zeta_cdf = torch.cumsum(probs / probs.sum(), dim=0)
        self._zeta_cdf[-1] = 1.0
        self._noise = torch.zeros_like(out_units)
        self._repeat_count = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        self._repeat_target = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        self._zero_i32 = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._graph = self._capture()

    def _body(self) -> None:
        actor_in = self.learner.obs_normalizer(self.obs, update=False)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            mean, std = self.learner.actor.get_mean_and_std(actor_in, training=False)
        mean, std = mean.float(), std.float()
        reinit = (
            (self.dones.reshape(-1) > 0.5)
            | (self._repeat_count <= 0)
            | (self._repeat_count >= self._repeat_target)
        )
        new_noise = torch.randn_like(mean)
        new_target = (
            torch.searchsorted(self._zeta_cdf, torch.rand(self.n, device=self.device)).to(
                torch.int32
            )
            + 1
        )
        torch.where(reinit.unsqueeze(-1), new_noise, self._noise, out=self._noise)
        torch.where(reinit, new_target, self._repeat_target, out=self._repeat_target)
        torch.where(reinit, self._zero_i32, self._repeat_count, out=self._repeat_count)
        torch.tanh(mean + std * self._noise, out=self.out_units)
        self._repeat_count.add_(1)

    def _capture(self) -> torch.cuda.CUDAGraph:
        self._compiled_body = torch.compile(
            self._body, dynamic=False, options={"triton.cudagraphs": False}
        )
        rng = torch.cuda.get_rng_state(self.device)
        stream, cur = torch.cuda.Stream(device=self.device), torch.cuda.current_stream(self.device)
        stream.wait_stream(cur)
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                self._compiled_body()
        cur.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._noise.zero_()
        self._repeat_count.zero_()
        self._repeat_target.zero_()
        torch.cuda.set_rng_state(rng, self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._compiled_body()
            finally:
                graph.capture_end()
        cur.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        return graph

    @torch.no_grad()
    def step(self) -> None:
        self._graph.replay()
