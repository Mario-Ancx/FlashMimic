"""CUDA-only 1-pass wide-row (>4096 cols) fused Triton replay gather kernels.

Supports arbitrary row widths (including WBSCAPS 7,616 columns > 4,096 where
single-block kernels cannot cover a row) by loading per-row indices and
authoritative FP32 scalars once into registers per program and sweeping columns
in a single static-tiled pass with FP16->FP32 upcast and scalar overlay.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def pack_three(
    storage, scalars, indices, packed, out, frontier, initialized,
    CAP: tl.constexpr, ENVS: tl.constexpr, SW: tl.constexpr, OW: tl.constexpr,
    OBS: tl.constexpr, CRITIC: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
    T: tl.constexpr, OBS_START: tl.constexpr, NEXT_OBS: tl.constexpr, NEXT_CRITIC: tl.constexpr,
    HAS_SCALARS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # With best's full replay ring, row * SW exceeds the int32 range.
    # Single program per row: load indices + authoritative FP32 scalars once into
    # registers, then stream across arbitrarily wide rows (e.g. 7,616 cols) in 1 pass.
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(indices + row).to(tl.int64)
    s1 = (start + ENVS) % CAP
    s2 = (start + 2 * ENVS) % CAP
    row0 = storage + start * SW
    row1 = storage + s1 * SW
    row2 = storage + s2 * SW
    distance = (frontier.to(tl.int64) - start + CAP) % CAP
    if HAS_SCALARS:
        done0 = tl.load(scalars + start * 3 + 1)
        active1 = initialized & (distance >= ENVS) & ~(done0 > 0.5)
        done1 = tl.load(scalars + s1 * 3 + 1, active1, other=0.0)
    else:
        done0 = tl.load(row0 + D)
        active1 = initialized & (distance >= ENVS) & ~(done0 > 0.5)
        done1 = tl.load(row1 + D, active1, other=0.0)
    active2 = active1 & (distance >= 2 * ENVS) & ~(done1 > 0.5)
    tail_idx = tl.where(active2, s2, tl.where(active1, s1, start))
    tail = storage + tail_idx * SW

    if HAS_SCALARS:
        rew0_s = tl.load(scalars + start * 3 + 0)
        trunc0_s = tl.load(scalars + start * 3 + 2)
        reward1 = tl.load(scalars + s1 * 3 + 0, active1, other=0.0)
        reward2 = tl.load(scalars + s2 * 3 + 0, active2, other=0.0)
        tail_done = tl.load(scalars + tail_idx * 3 + 1)
        tail_trunc = tl.load(scalars + tail_idx * 3 + 2)
    else:
        rew0_s = tl.load(row0 + R)
        trunc0_s = tl.load(row0 + T)
        reward1 = tl.load(row1 + R, active1, other=0.0)
        reward2 = tl.load(row2 + R, active2, other=0.0)
        tail_done = tl.load(tail + D)
        tail_trunc = tl.load(tail + T)

    MAX_W: tl.constexpr = SW if SW > OW else OW
    offs = tl.arange(0, BLOCK)
    for base in tl.static_range(0, MAX_W, BLOCK):
        col = base + offs
        if base < SW:
            first = tl.load(row0 + col, col < SW, other=0.0).to(tl.float32)
            if HAS_SCALARS:
                if (R >= base) and (R < base + BLOCK):
                    first = tl.where(col == R, rew0_s, first)
                if (D >= base) and (D < base + BLOCK):
                    first = tl.where(col == D, done0, first)
                if (T >= base) and (T < base + BLOCK):
                    first = tl.where(col == T, trunc0_s, first)
            tl.store(packed + row * SW + col, first, col < SW)

        if base < OW:
            next_obs = (col >= 8) & (col < 8 + OBS)
            next_critic = (col >= 8 + OBS) & (col < 8 + OBS + CRITIC)
            mid_offset = col - (8 + OBS + CRITIC)
            middle1 = (mid_offset >= 0) & (mid_offset < OBS)
            middle2 = (mid_offset >= OBS) & (mid_offset < 2 * OBS)
            obs_address = tl.where(
                middle2, row2 + OBS_START + mid_offset - OBS, row1 + OBS_START + mid_offset
            )
            tail_address = tail + tl.where(
                next_obs, NEXT_OBS + col - 8, NEXT_CRITIC + col - 8 - OBS
            )
            address = tl.where(next_obs | next_critic, tail_address, obs_address)
            active = next_obs | next_critic | (middle1 & active1) | (middle2 & active2)
            value = tl.load(address, active, other=0.0).to(tl.float32)
            if base == 0:
                value = tl.where(col == 0, rew0_s, value)
                value = tl.where(col == 1, reward1, value)
                value = tl.where(col == 2, reward2, value)
                value = tl.where(col == 3, 1.0, value)
                value = tl.where(col == 4, active1.to(tl.float32), value)
                value = tl.where(col == 5, active2.to(tl.float32), value)
                value = tl.where(col == 6, tail_done, value)
                value = tl.where(col == 7, tail_trunc, value)
            tl.store(out + row * OW + col, value, col < OW)


def gather_three_step_triton(storage, indices, packed, out, *, pointer, envs, rb, scalars=None):
    """Gather one-step and three-step replay fields in 1 pass on the current CUDA stream."""
    cap, sw = storage.shape
    if storage.dtype != torch.float32 and scalars is None:
        raise ValueError(
            f"gather_three_step_triton with storage dtype {storage.dtype} requires authoritative float32 scalars"
        )
    if packed.dtype != torch.float32 or out.dtype != torch.float32:
        raise ValueError(
            f"gather_three_step_triton requires float32 outputs; got packed={packed.dtype}, out={out.dtype}"
        )
    has_scalars = scalars is not None
    if has_scalars:
        if scalars.dtype != torch.float32 or scalars.shape != (cap, 3):
            raise ValueError(
                f"gather_three_step_triton scalars must have shape ({cap}, 3) and dtype float32; "
                f"got {tuple(scalars.shape)} {scalars.dtype}"
            )
    if indices.numel() == 0:
        return
    scalars_ptr = scalars if has_scalars else storage
    block = 4096
    ow = out.shape[1]
    pack_three[(indices.numel(),)](
        storage, scalars_ptr, indices, packed, out, (pointer - 1) % cap, pointer > 0,
        cap, envs, sw, ow, rb._obs_dim, rb._critic_dim, rb._rew_col,
        rb._done_col, rb._trunc_col, rb._obs_sl.start, rb._nobs_sl.start,
        rb._ncritic_sl.start if rb._critic_dim else 0,
        has_scalars,
        block, num_warps=8,
    )


@triton.jit
def pack_three_mirror_direct(
    storage, scalars, indices, mirror_mask,
    actor_perm, actor_sign, critic_perm, critic_sign, action_perm, action_sign,
    out_obs, out_nobs, out_critic, out_ncritic, out_act,
    out_rew, out_done, out_trunc,
    out_nstep_rew, out_nstep_act, out_nstep_done, out_nstep_trunc,
    out_nstep_nobs, out_nstep_ncritic, out_nstep_mid,
    frontier, initialized,
    CAP: tl.constexpr, ENVS: tl.constexpr, SW: tl.constexpr,
    OBS: tl.constexpr, CRITIC: tl.constexpr, ACT: tl.constexpr,
    OBS_OFF: tl.constexpr, CRITIC_OFF: tl.constexpr, ACT_OFF: tl.constexpr,
    R: tl.constexpr, D: tl.constexpr, T: tl.constexpr,
    NOBS_OFF: tl.constexpr, NCRITIC_OFF: tl.constexpr,
    HAS_SCALARS: tl.constexpr, BLOCK: tl.constexpr,
):
    """1-pass fused n_step=3 FP16->FP32 gather + MirrorFuse directly into static_batch."""
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(indices + row).to(tl.int64)
    mirrored = tl.load(mirror_mask + row).to(tl.int1)
    s1, s2 = (start + ENVS) % CAP, (start + 2 * ENVS) % CAP
    row0, row1, row2 = storage + start * SW, storage + s1 * SW, storage + s2 * SW
    distance = (frontier.to(tl.int64) - start + CAP) % CAP
    if HAS_SCALARS:
        done0 = tl.load(scalars + start * 3 + 1)
        active1 = initialized & (distance >= ENVS) & ~(done0 > 0.5)
        done1 = tl.load(scalars + s1 * 3 + 1, active1, other=0.0)
        active2 = active1 & (distance >= 2 * ENVS) & ~(done1 > 0.5)
        tail_idx = tl.where(active2, s2, tl.where(active1, s1, start))
        rew0_s, trunc0_s = tl.load(scalars + start * 3 + 0), tl.load(scalars + start * 3 + 2)
        reward1 = tl.load(scalars + s1 * 3 + 0, active1, other=0.0)
        reward2 = tl.load(scalars + s2 * 3 + 0, active2, other=0.0)
        tail_done, tail_trunc = tl.load(scalars + tail_idx * 3 + 1), tl.load(scalars + tail_idx * 3 + 2)
    else:
        done0 = tl.load(row0 + D).to(tl.float32)
        active1 = initialized & (distance >= ENVS) & ~(done0 > 0.5)
        done1 = tl.load(row1 + D, active1, other=0.0).to(tl.float32)
        active2 = active1 & (distance >= 2 * ENVS) & ~(done1 > 0.5)
        tail_idx = tl.where(active2, s2, tl.where(active1, s1, start))
        rew0_s, trunc0_s = tl.load(row0 + R).to(tl.float32), tl.load(row0 + T).to(tl.float32)
        reward1 = tl.load(row1 + R, active1, other=0.0).to(tl.float32)
        reward2 = tl.load(row2 + R, active2, other=0.0).to(tl.float32)
        tail_done = tl.load(storage + tail_idx * SW + D).to(tl.float32)
        tail_trunc = tl.load(storage + tail_idx * SW + T).to(tl.float32)
    tail = storage + tail_idx * SW
    tl.store(out_rew + row, rew0_s)
    tl.store(out_done + row, done0)
    tl.store(out_trunc + row, trunc0_s)
    tl.store(out_nstep_rew + row * 3 + 0, rew0_s)
    tl.store(out_nstep_rew + row * 3 + 1, reward1)
    tl.store(out_nstep_rew + row * 3 + 2, reward2)
    tl.store(out_nstep_act + row * 3 + 0, 1.0)
    tl.store(out_nstep_act + row * 3 + 1, active1.to(tl.float32))
    tl.store(out_nstep_act + row * 3 + 2, active2.to(tl.float32))
    tl.store(out_nstep_done + row, tail_done)
    tl.store(out_nstep_trunc + row, tail_trunc)
    offs_a = tl.arange(0, 64)
    am = offs_a < ACT
    ap = tl.where(mirrored, tl.load(action_perm + offs_a, am & mirrored, other=0).to(tl.int64), offs_a.to(tl.int64))
    asgn = tl.load(action_sign + offs_a, am & mirrored, other=1.0)
    aval = tl.load(row0 + ACT_OFF + ap, am, other=0.0).to(tl.float32)
    tl.store(out_act + row * ACT + offs_a, tl.where(mirrored, aval * asgn, aval), am)
    offs = tl.arange(0, BLOCK)
    for base in tl.static_range(0, OBS, BLOCK):
        col = base + offs
        m = col < OBS
        src = tl.where(mirrored, tl.load(actor_perm + col, m & mirrored, other=0).to(tl.int64), col.to(tl.int64))
        sgn = tl.load(actor_sign + col, m & mirrored, other=1.0)
        v0 = tl.load(row0 + OBS_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_obs + row * OBS + col, tl.where(mirrored, v0 * sgn, v0), m)
        vn = tl.load(row0 + NOBS_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_nobs + row * OBS + col, tl.where(mirrored, vn * sgn, vn), m)
        vtn = tl.load(tail + NOBS_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_nstep_nobs + row * OBS + col, tl.where(mirrored, vtn * sgn, vtn), m)
        vm1 = tl.load(row1 + OBS_OFF + src, m & active1, other=0.0).to(tl.float32)
        tl.store(out_nstep_mid + row * (2 * OBS) + col, tl.where(mirrored, vm1 * sgn, vm1), m)
        vm2 = tl.load(row2 + OBS_OFF + src, m & active2, other=0.0).to(tl.float32)
        tl.store(out_nstep_mid + row * (2 * OBS) + OBS + col, tl.where(mirrored, vm2 * sgn, vm2), m)
    for base in tl.static_range(0, CRITIC, BLOCK):
        col = base + offs
        m = col < CRITIC
        src = tl.where(mirrored, tl.load(critic_perm + col, m & mirrored, other=0).to(tl.int64), col.to(tl.int64))
        sgn = tl.load(critic_sign + col, m & mirrored, other=1.0)
        vc = tl.load(row0 + CRITIC_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_critic + row * CRITIC + col, tl.where(mirrored, vc * sgn, vc), m)
        vnc = tl.load(row0 + NCRITIC_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_ncritic + row * CRITIC + col, tl.where(mirrored, vnc * sgn, vnc), m)
        vtnc = tl.load(tail + NCRITIC_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_nstep_ncritic + row * CRITIC + col, tl.where(mirrored, vtnc * sgn, vtnc), m)


def gather_three_step_mirror_direct(
    storage, indices, mirror_mask, tables, target, *, pointer, envs, rb, scalars=None,
):
    """Fused 1-pass gather + MirrorFuse directly into contiguous static_batch tensors."""
    cap, sw = storage.shape
    if indices.numel() == 0:
        return
    has_scalars = scalars is not None
    scalars_ptr = scalars if has_scalars else storage
    ap, asgn = tables["actor"]
    cp, csgn = tables["critic"]
    actp, actsgn = tables["action"]
    if (
        int(ap.numel()) != rb._obs_dim
        or int(cp.numel()) != rb._critic_dim
        or int(actp.numel()) != rb._action_dim
    ):
        raise ValueError(
            f"Fused mirror table size mismatch: actor={ap.numel()}/{rb._obs_dim}, "
            f"critic={cp.numel()}/{rb._critic_dim}, action={actp.numel()}/{rb._action_dim}"
        )
    if rb.compact_replay:
        return gather_three_step_compact(rb, indices, target, pointer, mirror_mask, tables)
    pack_three_mirror_direct[(indices.numel(),)](
        storage, scalars_ptr, indices, mirror_mask,
        ap, asgn, cp, csgn, actp, actsgn,
        target["obs"], target["next_obs"], target["critic"], target["next_critic"], target["actions"],
        target["rewards"], target["dones"], target["truncated"],
        target["nstep_rewards"], target["nstep_active"], target["nstep_dones"], target["nstep_truncated"],
        target["nstep_next_obs"], target["nstep_next_critic"], target["nstep_mid_obs"],
        (pointer - 1) % cap, pointer > 0,
        cap, envs, sw, rb._obs_dim, rb._critic_dim, rb._action_dim,
        rb._obs_sl.start, rb._critic_sl.start, rb._act_sl.start,
        rb._rew_col, rb._done_col, rb._trunc_col, rb._nobs_sl.start, rb._ncritic_sl.start,
        has_scalars, 512, num_warps=8,
    )


@triton.jit
def _store_terminal_columns(
    dst, slots, src, DST_ROW: tl.constexpr, SRC_ROW: tl.constexpr, SRC_COL: tl.constexpr,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + row).to(tl.int64)
    if slot >= 0:
        for base in tl.static_range(0, WIDTH, BLOCK):
            col = base + tl.arange(0, BLOCK)
            values = tl.load(src + row * SRC_ROW + col * SRC_COL, col < WIDTH, other=0.0)
            tl.store(dst + slot * DST_ROW + col, values, col < WIDTH)


def store_terminal_columns(dst, slots, src):
    """Sparse scatter for collectors using add_step instead of the fused writer."""
    _store_terminal_columns[(slots.numel(),)](
        dst, slots, src, dst.stride(0), src.stride(0), src.stride(1), src.shape[1], 512,
        num_warps=4,
    )


@triton.jit
def _compact_successor(storage, terminal, slots, idx, CAP: tl.constexpr, ENVS: tl.constexpr,
                       SW: tl.constexpr, ACT: tl.constexpr):
    slot = tl.load(slots + idx).to(tl.int64)
    return tl.where(slot >= 0, terminal + slot * (SW - ACT), storage + ((idx + ENVS) % CAP) * SW)


@triton.jit
def pack_three_mirror_direct_compact(
    storage, terminal, slots, critic_cols, scalars, indices, mirror_mask,
    actor_perm, actor_sign, critic_perm, critic_sign, action_perm, action_sign,
    out_obs, out_nobs, out_critic, out_ncritic, out_act,
    out_rew, out_done, out_trunc,
    out_nstep_rew, out_nstep_act, out_nstep_done, out_nstep_trunc,
    out_nstep_nobs, out_nstep_ncritic, out_nstep_mid, frontier,
    CAP: tl.constexpr, ENVS: tl.constexpr, SW: tl.constexpr,
    OBS: tl.constexpr, CRITIC: tl.constexpr, ACT: tl.constexpr,
    DIRECT: tl.constexpr, PW: tl.constexpr, NW: tl.constexpr, BLOCK: tl.constexpr,
):
    """Compact ring -> contiguous mirrored learner fields or strided raw batch views."""
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(indices + row).to(tl.int64)
    s1, s2 = (start + ENVS) % CAP, (start + 2 * ENVS) % CAP
    distance = (frontier.to(tl.int64) - start + CAP) % CAP
    done0 = tl.load(scalars + start * 3 + 1)
    active1 = (distance >= 2 * ENVS) & (done0 <= 0.5)
    done1 = tl.load(scalars + s1 * 3 + 1, active1, other=0.0)
    active2 = active1 & (distance >= 3 * ENVS) & (done1 <= 0.5)
    tail = tl.where(active2, s2, tl.where(active1, s1, start))
    first = storage + start * SW
    following = _compact_successor(storage, terminal, slots, start, CAP, ENVS, SW, ACT)
    last = _compact_successor(storage, terminal, slots, tail, CAP, ENVS, SW, ACT)

    p = row * (1 if DIRECT else PW)
    n = row * (1 if DIRECT else NW)
    step = row * (3 if DIRECT else NW)
    rew = tl.load(scalars + start * 3)
    tl.store(out_rew + p, rew)
    tl.store(out_done + p, done0)
    tl.store(out_trunc + p, tl.load(scalars + start * 3 + 2))
    tl.store(out_nstep_rew + step, rew)
    tl.store(out_nstep_rew + step + 1, tl.load(scalars + s1 * 3, active1, other=0.0))
    tl.store(out_nstep_rew + step + 2, tl.load(scalars + s2 * 3, active2, other=0.0))
    tl.store(out_nstep_act + step, 1.0)
    tl.store(out_nstep_act + step + 1, active1.to(tl.float32))
    tl.store(out_nstep_act + step + 2, active2.to(tl.float32))
    tl.store(out_nstep_done + n, tl.load(scalars + tail * 3 + 1))
    tl.store(out_nstep_trunc + n, tl.load(scalars + tail * 3 + 2))

    if DIRECT:
        mirrored = tl.load(mirror_mask + row).to(tl.int1)
    a = tl.arange(0, 64)
    if DIRECT:
        ap = tl.where(mirrored, tl.load(action_perm + a, a < ACT, other=0), a)
        sign_a = tl.load(action_sign + a, (a < ACT) & mirrored, other=1.0)
    else:
        ap = a
        sign_a = 1.0
    action = tl.load(first + (SW - ACT) + ap, a < ACT, other=0.0).to(tl.float32)
    tl.store(out_act + row * (ACT if DIRECT else PW) + a, action * sign_a, a < ACT)
    offs = tl.arange(0, BLOCK)
    for base in tl.static_range(0, OBS, BLOCK):
        col = base + offs
        m = col < OBS
        if DIRECT:
            src = tl.where(mirrored, tl.load(actor_perm + col, m, other=0), col)
            sign = tl.load(actor_sign + col, m & mirrored, other=1.0)
        else:
            src = col
            sign = 1.0
        o = row * (OBS if DIRECT else PW) + col
        no = row * (OBS if DIRECT else NW) + col
        mid = row * (2 * OBS if DIRECT else NW) + col
        tl.store(out_obs + o, tl.load(first + src, m, other=0.0).to(tl.float32) * sign, m)
        tl.store(out_nobs + o, tl.load(following + src, m, other=0.0).to(tl.float32) * sign, m)
        tl.store(out_nstep_nobs + no, tl.load(last + src, m, other=0.0).to(tl.float32) * sign, m)
        v1 = tl.load(storage + s1 * SW + src, m & active1, other=0.0).to(tl.float32)
        v2 = tl.load(storage + s2 * SW + src, m & active2, other=0.0).to(tl.float32)
        tl.store(out_nstep_mid + mid, v1 * sign, m)
        tl.store(out_nstep_mid + mid + OBS, v2 * sign, m)
    for base in tl.static_range(0, CRITIC, BLOCK):
        col = base + offs
        m = col < CRITIC
        if DIRECT:
            perm = tl.where(mirrored, tl.load(critic_perm + col, m, other=0), col)
            csign = tl.load(critic_sign + col, m & mirrored, other=1.0)
        else:
            perm = col
            csign = 1.0
        # Map the original critic coordinate *after* applying its own permutation.
        csrc = tl.load(critic_cols + perm, m, other=0)
        c = row * (CRITIC if DIRECT else PW) + col
        nc = row * (CRITIC if DIRECT else NW) + col
        tl.store(out_critic + c, tl.load(first + csrc, m, other=0.0).to(tl.float32) * csign, m)
        tl.store(out_nstep_ncritic + nc, tl.load(last + csrc, m, other=0.0).to(tl.float32) * csign, m)
        if not DIRECT:
            # The public raw batch exposes this field. The direct n-step
            # learner replaces it with nstep_next_critic before use.
            tl.store(out_ncritic + c, tl.load(following + csrc, m, other=0.0).to(tl.float32), m)


def gather_three_step_compact(rb, indices, target, pointer, mirror_mask=None, tables=None):
    direct = mirror_mask is not None
    if direct:
        ap, asgn = tables["actor"]
        cp, csgn = tables["critic"]
        actp, actsgn = tables["action"]
    else:
        ap = asgn = cp = csgn = actp = actsgn = None
    pack_three_mirror_direct_compact[(indices.numel(),)](
        rb._gpu_storage, rb._term_storage, rb._term_slot, rb._critic_cols, rb._gpu_scalars,
        indices, mirror_mask, ap, asgn, cp, csgn, actp, actsgn,
        target["obs"], target["next_obs"], target["critic"], target["next_critic"], target["actions"],
        target["rewards"], target["dones"], target["truncated"],
        target["nstep_rewards"], target["nstep_active"], target["nstep_dones"], target["nstep_truncated"],
        target["nstep_next_obs"], target.get("nstep_next_critic"), target["nstep_mid_obs"],
        (pointer - 1) % rb.capacity, rb.capacity, rb.num_envs, rb._storage_width,
        rb._obs_dim, rb._critic_dim, rb._action_dim, direct, rb._packed_width,
        rb._nstep_cols["_width"].stop, 512, num_warps=8,
    )
