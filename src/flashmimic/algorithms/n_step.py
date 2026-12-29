"""Multi-step n-step return gathering and critic batch unpacking for the GPU replay ring.

Layout invariants:
- Each env step writes one contiguous ``num_envs`` block in environment order, so
  absolute row ``a`` belongs to env ``a % num_envs`` and its successor is ``a + num_envs``.
- ``capacity`` is a multiple of ``num_envs`` (``replay_buffer_n * num_envs``), so the
  successor's physical row wraps cleanly as ``(p + num_envs) % capacity``.
- ``dones`` = terminated | truncated and ``truncated`` = pure timeout-bootstrap mask;
  terminal rows store the pre-autoreset next observation and critic state.
"""

from __future__ import annotations

from typing import Any

import torch

N_STEP_KEYS = (
    "nstep_rewards",
    "nstep_active",
    "nstep_dones",
    "nstep_truncated",
    "nstep_next_obs",
    "nstep_next_critic",
    "nstep_mid_obs",
)


def n_step_columns(*, n_step: int, obs_dim: int, critic_dim: int) -> dict[str, slice]:
    """Column layout of the per-slot n-step tensor."""
    n, o, c = int(n_step), int(obs_dim), int(critic_dim)
    fields: list[tuple[str, int]] = [
        ("nstep_rewards", n),
        ("nstep_active", n),
        ("nstep_dones", 1),
        ("nstep_truncated", 1),
        ("nstep_next_obs", o),
        ("nstep_next_critic", c),
        ("nstep_mid_obs", (n - 1) * o),
    ]
    cols: dict[str, slice] = {}
    at = 0
    for name, width in fields:
        cols[name] = slice(at, at + width)
        at += width
    cols["_width"] = slice(0, at)
    return cols


@torch.no_grad()
def gather_n_step(
    storage: torch.Tensor,
    indices: torch.Tensor,
    first: torch.Tensor,
    out: torch.Tensor,
    scratch: torch.Tensor,
    *,
    visible_ptr: int,
    num_envs: int,
    n_step: int,
    layout: Any,
    scalars: torch.Tensor | None = None,
    scalar_scratch: torch.Tensor | None = None,
) -> None:
    """Fill ``out`` (rows x n_step_columns width) for physical start ``indices``.

    ``first`` is the already gathered FP32 one-step row block for ``indices``;
    ``scratch`` is a (rows x storage width) buffer of ``storage.dtype``. When
    ``storage`` is FP16, ``scalars`` supplies the authoritative FP32 ``(capacity, 3)``
    ``[rewards, dones, truncated]`` table. Runs on the current stream with zero host sync.
    """
    rb = layout
    n, N = int(n_step), int(num_envs)
    capacity = int(storage.shape[0])
    if storage.dtype != torch.float32 and scalars is None:
        raise ValueError(
            f"gather_n_step with storage dtype {storage.dtype} requires authoritative float32 scalars"
        )
    if scratch.dtype != storage.dtype:
        raise ValueError(
            f"gather_n_step scratch dtype {scratch.dtype} must match storage dtype {storage.dtype}"
        )
    if first.dtype != out.dtype:
        raise ValueError(
            f"gather_n_step first dtype {first.dtype} must match out dtype {out.dtype}"
        )
    if scalars is not None:
        if scalars.dtype != out.dtype or scalars.shape != (capacity, 3):
            raise ValueError(
                f"gather_n_step scalars must have shape ({capacity}, 3) and dtype {out.dtype}; "
                f"got {tuple(scalars.shape)} {scalars.dtype}"
            )
        if scalar_scratch is None or scalar_scratch.shape != (indices.numel(), 3):
            scalar_scratch = torch.empty(
                (indices.numel(), 3), dtype=scalars.dtype, device=scalars.device
            )
    o = rb._obs_dim
    c = rb._critic_dim
    cols = n_step_columns(n_step=n, obs_dim=o, critic_dim=c)
    rew = out[:, cols["nstep_rewards"]]
    act = out[:, cols["nstep_active"]]
    done_last = out[:, cols["nstep_dones"].start]
    trunc_last = out[:, cols["nstep_truncated"].start]
    nobs_last = out[:, cols["nstep_next_obs"]]
    ncrit_last = out[:, cols["nstep_next_critic"]]
    mid = out[:, cols["nstep_mid_obs"]]
    vp = int(visible_ptr)
    if vp > 0:
        dist = torch.remainder(vp - 1 - indices, capacity)
    else:
        dist = torch.full_like(indices, -1)
    rew[:, 0].copy_(first[:, rb._rew_col])
    act[:, 0].fill_(1.0)
    done_last.copy_(first[:, rb._done_col])
    trunc_last.copy_(first[:, rb._trunc_col])
    nobs_last.copy_(first[:, rb._nobs_sl])
    if c > 0:
        ncrit_last.copy_(first[:, rb._ncritic_sl])
    alive = torch.ones_like(indices, dtype=torch.bool)
    prev_done = first[:, rb._done_col] > 0.5
    zero_out = out.new_zeros(())
    zero_store = scratch.new_zeros(())
    same_dtype = storage.dtype == out.dtype
    for k in range(1, n):
        alive = alive & ~prev_done & (dist >= k * N)
        next_idx = torch.remainder(indices + k * N, capacity)
        torch.index_select(storage, 0, next_idx, out=scratch)
        if scalars is not None:
            assert scalar_scratch is not None
            torch.index_select(scalars, 0, next_idx, out=scalar_scratch)
            step_rew = scalar_scratch[:, 0]
            step_done = scalar_scratch[:, 1]
            step_trunc = scalar_scratch[:, 2]
        else:
            step_rew = scratch[:, rb._rew_col]
            step_done = scratch[:, rb._done_col]
            step_trunc = scratch[:, rb._trunc_col]
        a1 = alive.unsqueeze(1)
        rew[:, k].copy_(torch.where(alive, step_rew, zero_out))
        act[:, k].copy_(alive.to(out.dtype))
        if same_dtype:
            mid[:, (k - 1) * o : k * o].copy_(torch.where(a1, scratch[:, rb._obs_sl], zero_out))
            nobs_last.copy_(torch.where(a1, scratch[:, rb._nobs_sl], nobs_last))
            if c > 0:
                ncrit_last.copy_(torch.where(a1, scratch[:, rb._ncritic_sl], ncrit_last))
        else:
            mid[:, (k - 1) * o : k * o].copy_(torch.where(a1, scratch[:, rb._obs_sl], zero_store))
            nobs_last.copy_(torch.where(a1, scratch[:, rb._nobs_sl].to(out.dtype), nobs_last))
            if c > 0:
                ncrit_last.copy_(torch.where(a1, scratch[:, rb._ncritic_sl].to(out.dtype), ncrit_last))
        done_last.copy_(torch.where(alive, step_done, done_last))
        trunc_last.copy_(torch.where(alive, step_trunc, trunc_last))
        prev_done = step_done > 0.5


@torch.no_grad()
def n_step_critic_inputs(
    batch: dict[str, torch.Tensor],
    *,
    gamma: Any,
    n_step: int,
    device: torch.device,
    discount_powers: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """One-step-shaped critic batch plus ``(bootstrap_discount, mid_obs, mid_weight)``."""
    n = int(n_step)
    missing = [k for k in N_STEP_KEYS if k != "nstep_next_critic" and k not in batch]
    if missing:
        raise KeyError(f"n_step={n} critic update needs n-step replay fields {missing}")
    r = batch["nstep_rewards"].to(device)
    active = batch["nstep_active"].to(device)
    if r.shape[1] != n or active.shape[1] != n:
        raise ValueError(f"n-step replay fields have {r.shape[1]} steps, learner n_step={n}")
    lengths = active.sum(dim=1)
    if discount_powers is None:
        g = torch.as_tensor(gamma, device=device, dtype=torch.float32)
        powers = torch.pow(g, torch.arange(n, device=device, dtype=torch.float32))
        discount = torch.pow(g, lengths)
    else:
        powers = discount_powers[:-1]
        discount = discount_powers.index_select(0, lengths.long())
    weights = active * powers
    out = dict(batch)
    out["rewards"] = (r * weights).sum(dim=1)
    out["next_obs"] = batch["nstep_next_obs"]
    out["dones"] = batch["nstep_dones"]
    out["truncated"] = batch["nstep_truncated"]
    if "nstep_next_critic" in batch:
        out["next_critic"] = batch["nstep_next_critic"]
    return out, (discount, batch["nstep_mid_obs"].to(device), weights[:, 1:])


__all__ = [
    "N_STEP_KEYS",
    "gather_n_step",
    "n_step_columns",
    "n_step_critic_inputs",
]
