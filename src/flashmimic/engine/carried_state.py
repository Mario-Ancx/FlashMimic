"""GPU-resident Carried-State Resets and Pre-Failure Branch-State Pool (CUDA-graph safe).

Implements the two complementary mid-clip state-reuse mechanisms from MimicNow
(arXiv:2612.39768, Sec. IV-A) and MimicDuo (arXiv:2612.45358, Sec. 4.4), adapted
natively to FlashMimic's static-shape MJWarp CUDA Graph training loop:

1. **Carried-State Boundary Cache (``C``)**:
   Fixed-size power-of-two GPU hash table keyed by ``(clip_id, segment_idx)`` at
   fixed segment boundaries (default 50 frames = 1.0 s at 50 Hz). Whenever a training
   rollout with valid carried lineage (started from frame 0, from a cached state, or
   from a screened pre-failure state) crosses a segment boundary alive, it caches
   ``(qpos, qvel, act, residual_history, frame, clip)``. On subsequent mid-clip
   resets, cache hits restore the exact reached physical state with zero reset noise
   so accumulated closed-loop drift is preserved instead of erased by reference resets.

2. **Pre-Failure Branch-State Pool (``B``)**:
   Fixed-capacity GPU buffer populated by periodic deterministic forward physics
   screening with real closed-loop states reached ``lookback`` frames before actual
   falls. Resetting environments draw from ``B`` with probability ``branch_prob`` to
   practice recovering directly from the exact physical states that precede falls.

Strictly opt-in (default OFF = bit-for-bit identical baseline behavior).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import torch

try:
    import warp as wp
except ImportError:  # pragma: no cover - CPU-only environments
    wp = None  # type: ignore[assignment]


ALLOWED_CARRIED_STATE_KEYS = frozenset({
    "enabled",
    "segment_frames",
    "cache_slots",
    "carried_prob",
    "branch_pool_size",
    "branch_prob",
    "branch_prob_min",
    "adaptive_branch_scale",
    "frame0_prob",
    "restore_prev_action",
    "start_frac",
})


def _req_float(name: str, val: Any, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"carried_state.{name} must be finite float, got {val!r}")
    v = float(val)
    if not (lo <= v <= hi):
        raise ValueError(f"carried_state.{name} must be in [{lo}, {hi}], got {v!r}")
    return v


def _req_int(name: str, val: Any, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"carried_state.{name} must be int in [{lo}, {hi}], got {val!r}")
    return int(val)


@dataclass(frozen=True)
class CarriedStateConfig:
    """Validated configuration for GPU Carried-State Cache & Pre-Failure Branch Pool."""

    enabled: bool = False
    segment_frames: int = 50
    cache_slots: int = 32768
    carried_prob: float = 0.75
    branch_pool_size: int = 4096
    branch_prob: float = 0.20
    branch_prob_min: float = 0.02
    adaptive_branch_scale: float = 0.0  # 0.0 = fixed branch_prob; >0 = clamp(scale * fail_rate, min, branch_prob)
    frame0_prob: float = 0.10
    restore_prev_action: bool = True
    start_frac: float = 0.45

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"carried_state.enabled must be strict bool, got {self.enabled!r}")
        if not isinstance(self.restore_prev_action, bool):
            raise ValueError(
                f"carried_state.restore_prev_action must be strict bool, got {self.restore_prev_action!r}"
            )
        object.__setattr__(self, "segment_frames", _req_int("segment_frames", self.segment_frames, 5, 500))
        slots = _req_int("cache_slots", self.cache_slots, 64, 1 << 20)
        if slots & (slots - 1) != 0:
            raise ValueError(f"carried_state.cache_slots must be a power of 2, got {slots}")
        object.__setattr__(self, "cache_slots", slots)
        object.__setattr__(self, "carried_prob", _req_float("carried_prob", self.carried_prob, 0.0, 1.0))
        object.__setattr__(
            self, "branch_pool_size", _req_int("branch_pool_size", self.branch_pool_size, 64, 1 << 18)
        )
        object.__setattr__(self, "branch_prob", _req_float("branch_prob", self.branch_prob, 0.0, 1.0))
        object.__setattr__(
            self, "branch_prob_min", _req_float("branch_prob_min", self.branch_prob_min, 0.0, 1.0)
        )
        object.__setattr__(
            self,
            "adaptive_branch_scale",
            _req_float("adaptive_branch_scale", self.adaptive_branch_scale, 0.0, 50.0),
        )
        object.__setattr__(self, "frame0_prob", _req_float("frame0_prob", self.frame0_prob, 0.0, 1.0))
        object.__setattr__(self, "start_frac", _req_float("start_frac", self.start_frac, 0.0, 1.0))
        if self.adaptive_branch_scale > 0.0 and self.branch_prob_min > self.branch_prob + 1e-9:
            raise ValueError("carried_state.branch_prob_min must be <= branch_prob when adaptive_branch_scale > 0")
        if self.branch_prob + self.frame0_prob > 1.0 + 1e-9:
            raise ValueError("carried_state.branch_prob + frame0_prob must be <= 1.0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_carried_state_config(raw: Any) -> CarriedStateConfig | None:
    if raw is None or raw is False:
        return None
    if isinstance(raw, CarriedStateConfig):
        return raw if raw.enabled else None
    if not isinstance(raw, Mapping):
        raise ValueError(f"carried_state must be a mapping, False, or None, got {type(raw).__name__}")
    unknown = sorted(set(raw.keys()) - ALLOWED_CARRIED_STATE_KEYS)
    if unknown:
        raise ValueError(f"Unknown carried_state field(s): {unknown}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"carried_state.enabled must be strict bool, got {enabled!r}")
    cfg = CarriedStateConfig(
        enabled=enabled,
        segment_frames=raw.get("segment_frames", 50),
        cache_slots=raw.get("cache_slots", 32768),
        carried_prob=raw.get("carried_prob", 0.75),
        branch_pool_size=raw.get("branch_pool_size", 4096),
        branch_prob=raw.get("branch_prob", 0.20),
        branch_prob_min=raw.get("branch_prob_min", 0.02),
        adaptive_branch_scale=raw.get("adaptive_branch_scale", 0.0),
        frame0_prob=raw.get("frame0_prob", 0.10),
        restore_prev_action=raw.get("restore_prev_action", True),
        start_frac=raw.get("start_frac", 0.45),
    )
    return cfg if cfg.enabled else None


def _hash_clip_seg_np(clip: np.ndarray, seg: np.ndarray, mask: int) -> np.ndarray:
    h = (clip.astype(np.uint64) * np.uint64(2654435761)) ^ (seg.astype(np.uint64) * np.uint64(2246822519))
    h ^= h >> np.uint64(13)
    return (h & np.uint64(mask)).astype(np.int64)


if wp is not None:
    F = wp.array2d(dtype=wp.float32)
    I32 = wp.array(dtype=wp.int32)
    U8 = wp.array(dtype=wp.uint8)

    @wp.func
    def _hash_slot(clip: int, seg: int, mask: int) -> int:
        # 32-bit multiplicative hash matching host ingest helper via unsigned wrap.
        h = (clip * 1664525 + 1013904223) ^ (seg * 22695477 + 1)
        h = h ^ (h >> 13)
        return h & mask

    @wp.kernel
    def record_carried_boundaries_kernel(
        clip: I32,
        frame: I32,
        clip_starts: I32,
        done: U8,
        lineage: U8,
        q: F,
        v: F,
        act: F,
        prev: F,
        c_valid: U8,
        c_clip: I32,
        c_seg: I32,
        c_frame: I32,
        c_q: F,
        c_v: F,
        c_act: F,
        c_prev: F,
        stats: I32,
        seg_frames: int,
        slot_mask: int,
        nq: int,
        nv: int,
        dof: int,
    ):
        i = wp.tid()
        if done[i] != wp.uint8(0) or lineage[i] == wp.uint8(0):
            return
        c = clip[i]
        f = frame[i]
        local_f = f - clip_starts[c]
        if local_f <= 0 or (local_f % seg_frames) != 0:
            return
        seg = local_f // seg_frames
        slot = _hash_slot(c, seg, slot_mask)
        # Write state first, then publish metadata/valid tag.
        for j in range(nq):
            c_q[slot, j] = q[i, j]
        for j in range(nv):
            c_v[slot, j] = v[i, j]
        for j in range(dof):
            c_act[slot, j] = act[i, j]
        for j in range(2 * dof):
            c_prev[slot, j] = prev[i, j]
        c_clip[slot] = c
        c_seg[slot] = seg
        c_frame[slot] = f
        c_valid[slot] = wp.uint8(1)
        wp.atomic_add(stats, 0, 1)

    @wp.kernel
    def apply_carried_resets_kernel(
        ref: F,
        clip: I32,
        frame: I32,
        clip_starts: I32,
        done: U8,
        lineage: U8,
        q: F,
        v: F,
        warm: F,
        act: F,
        prev: F,
        env_stats: F,
        c_valid: U8,
        c_clip: I32,
        c_seg: I32,
        c_frame: I32,
        c_q: F,
        c_v: F,
        c_act: F,
        c_prev: F,
        b_count: I32,
        b_clip: I32,
        b_frame: I32,
        b_q: F,
        b_v: F,
        b_act: F,
        b_prev: F,
        cache_stats: I32,
        obs_rng: I32,
        active_flag: wp.array(dtype=float),
        eff_branch_prob_buf: wp.array(dtype=float),
        seed: int,
        seg_frames: int,
        slot_mask: int,
        carried_prob: float,
        frame0_prob: float,
        restore_prev: int,
        nq: int,
        nv: int,
        dof: int,
    ):
        i = wp.tid()
        if done[i] == wp.uint8(0):
            return
        scale = active_flag[0]
        if scale <= 0.0:
            c_cur0 = clip[i]
            local0 = frame[i] - clip_starts[c_cur0]
            lineage[i] = wp.uint8(1) if local0 == 0 else wp.uint8(0)
            return
        eff_branch = eff_branch_prob_buf[0] * scale
        eff_carried = carried_prob * scale
        eff_frame0 = frame0_prob * scale
        rng = wp.rand_init(seed ^ 0x71C0DE, obs_rng[i] * 7 + i)
        u0 = wp.randf(rng, 0.0, 1.0)
        u1 = wp.randf(rng, 0.0, 1.0)
        bc = b_count[0]

        # Priority 1: Pre-failure branch-state pool B populated by deterministic screening.
        if bc > 0 and u0 < eff_branch:
            idx = wp.randi(rng, 0, bc)
            c_new = b_clip[idx]
            f_new = b_frame[idx]
            clip[i] = c_new
            frame[i] = f_new
            for j in range(nq):
                q[i, j] = b_q[idx, j]
            for j in range(nv):
                v[i, j] = b_v[idx, j]
            for j in range(nv):
                warm[i, j] = 0.0
            if restore_prev != 0:
                for j in range(dof):
                    act[i, j] = b_act[idx, j]
                for j in range(2 * dof):
                    prev[i, j] = b_prev[idx, j]
            env_stats[i, 0] = ref[f_new, 2]
            lineage[i] = wp.uint8(1)
            wp.atomic_add(cache_stats, 2, 1)
            return

        # Priority 2: Frame-0 clean lineage refresh so long clips keep populating C.
        c_cur = clip[i]
        c_start = clip_starts[c_cur]
        f_cur = frame[i]
        local_f = f_cur - c_start
        if u0 >= eff_branch and u0 < (eff_branch + eff_frame0) and local_f > 0:
            f0 = c_start
            frame[i] = f0
            for j in range(7):
                q[i, j] = ref[f0, j]
            rq = wp.quat(q[i, 4], q[i, 5], q[i, 6], q[i, 3])
            ang = wp.quat_rotate_inv(rq, wp.vec3(ref[f0, 10], ref[f0, 11], ref[f0, 12]))
            for j in range(3):
                v[i, j] = ref[f0, 7 + j]
                v[i, 3 + j] = ang[j]
            for j in range(dof):
                q[i, 7 + j] = ref[f0, 182 + j]
                v[i, 6 + j] = ref[f0, 182 + dof + j]
                act[i, j] = 0.0
                prev[i, j] = 0.0
                prev[i, j + dof] = 0.0
            for j in range(nv):
                warm[i, j] = 0.0
            env_stats[i, 0] = ref[f0, 2]
            lineage[i] = wp.uint8(1)
            wp.atomic_add(cache_stats, 3, 1)
            return

        # Priority 3: Carried-state boundary cache C lookup on mid-clip resets.
        if local_f >= seg_frames and u1 < eff_carried:
            seg = local_f // seg_frames
            slot = _hash_slot(c_cur, seg, slot_mask)
            if c_valid[slot] != wp.uint8(0) and c_clip[slot] == c_cur and c_seg[slot] == seg:
                f_hit = c_frame[slot]
                frame[i] = f_hit
                for j in range(nq):
                    q[i, j] = c_q[slot, j]
                for j in range(nv):
                    v[i, j] = c_v[slot, j]
                for j in range(nv):
                    warm[i, j] = 0.0
                if restore_prev != 0:
                    for j in range(dof):
                        act[i, j] = c_act[slot, j]
                    for j in range(2 * dof):
                        prev[i, j] = c_prev[slot, j]
                env_stats[i, 0] = ref[f_hit, 2]
                lineage[i] = wp.uint8(1)
                wp.atomic_add(cache_stats, 1, 1)
                return

        # Fallback: standard noisy reference reset already written by transition(2).
        lineage[i] = wp.uint8(1) if local_f == 0 else wp.uint8(0)


class CarriedStateCache:
    """Static-shape GPU Carried-State Cache + Pre-Failure Branch Pool for ``TrainingEngine``."""

    def __init__(
        self,
        *,
        num_envs: int,
        ends: torch.Tensor,
        nq: int,
        nv: int,
        dof: int,
        cfg: CarriedStateConfig,
        device: torch.device | str,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.nq = int(nq)
        self.nv = int(nv)
        self.dof = int(dof)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.slot_mask = int(cfg.cache_slots) - 1

        ends_i32 = ends.to(device=self.device, dtype=torch.int32)
        self.clip_starts = torch.cat((ends_i32.new_zeros(1), ends_i32[:-1])).contiguous()
        self.lineage = torch.zeros(self.num_envs, dtype=torch.uint8, device=self.device)

        m = int(cfg.cache_slots)
        self.c_valid = torch.zeros(m, dtype=torch.uint8, device=self.device)
        self.c_clip = torch.full((m,), -1, dtype=torch.int32, device=self.device)
        self.c_seg = torch.full((m,), -1, dtype=torch.int32, device=self.device)
        self.c_frame = torch.zeros(m, dtype=torch.int32, device=self.device)
        self.c_q = torch.zeros((m, self.nq), dtype=torch.float32, device=self.device)
        self.c_v = torch.zeros((m, self.nv), dtype=torch.float32, device=self.device)
        self.c_act = torch.zeros((m, self.dof), dtype=torch.float32, device=self.device)
        self.c_prev = torch.zeros((m, 2 * self.dof), dtype=torch.float32, device=self.device)

        b = int(cfg.branch_pool_size)
        self.b_count = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.b_clip = torch.zeros(b, dtype=torch.int32, device=self.device)
        self.b_frame = torch.zeros(b, dtype=torch.int32, device=self.device)
        self.b_q = torch.zeros((b, self.nq), dtype=torch.float32, device=self.device)
        self.b_v = torch.zeros((b, self.nv), dtype=torch.float32, device=self.device)
        self.b_act = torch.zeros((b, self.dof), dtype=torch.float32, device=self.device)
        self.b_prev = torch.zeros((b, 2 * self.dof), dtype=torch.float32, device=self.device)
        self._branch_write_ptr = 0

        # [0]=boundary_writes, [1]=boundary_hits, [2]=branch_hits, [3]=frame0_refreshes
        self.stats = torch.zeros(4, dtype=torch.int32, device=self.device)
        self.active_flag = torch.tensor(
            [1.0 if float(cfg.start_frac) <= 0.0 else 0.0], dtype=torch.float32, device=self.device
        )
        self.eff_branch_prob = torch.tensor(
            [float(cfg.branch_prob)], dtype=torch.float32, device=self.device
        )
        self._use_warp = wp is not None and self.device.type == "cuda"
        self._rec_args: list[Any] | None = None
        self._rst_args: list[Any] | None = None

    def set_progress(self, progress: float) -> None:
        """CUDA-graph-safe schedule update enabling carried/branch resets after start_frac."""
        sf = float(self.cfg.start_frac)
        if sf <= 0.0 or float(progress) >= sf:
            self.active_flag.fill_(1.0)
        else:
            self.active_flag.fill_(0.0)

    def update_adaptive_branch_prob(self, fail_rate: float) -> float:
        """CUDA-graph-safe in-place update scaling branch_prob proportionally to live failure rate."""
        scale = float(self.cfg.adaptive_branch_scale)
        if scale <= 0.0:
            p = float(self.cfg.branch_prob)
        elif fail_rate <= 0.0:
            p = 0.0
        else:
            p = min(float(self.cfg.branch_prob), max(float(self.cfg.branch_prob_min), scale * float(fail_rate)))
        self.eff_branch_prob.fill_(p)
        return p

    def clear_boundary_cache(self) -> None:
        """Invalidate stale early-training boundary entries without breaking CUDA graph pointers."""
        self.c_valid.zero_()
        self.c_clip.fill_(-1)
        self.c_seg.fill_(-1)

    def reset(self) -> None:
        self.lineage.zero_()
        self.c_valid.zero_()
        self.c_clip.fill_(-1)
        self.c_seg.fill_(-1)
        self.c_frame.zero_()
        self.b_count.zero_()
        self._branch_write_ptr = 0
        self.stats.zero_()
        self.active_flag.fill_(1.0 if float(self.cfg.start_frac) <= 0.0 else 0.0)
        self.eff_branch_prob.fill_(float(self.cfg.branch_prob))

    def init_lineage_from_frames(self, clip: torch.Tensor, frame: torch.Tensor) -> None:
        starts = self.clip_starts.index_select(0, clip.long())
        self.lineage.copy_((frame == starts).to(torch.uint8))

    def bind_engine(self, engine: Any) -> None:
        if not self._use_warp:
            return
        warm = wp.to_torch(engine.d.qacc_warmstart)
        self._rec_args = [
            wp.from_torch(engine.clip),
            wp.from_torch(engine.frame),
            wp.from_torch(self.clip_starts),
            wp.from_torch(engine.done.view(torch.uint8)),
            wp.from_torch(self.lineage),
            wp.from_torch(engine.q),
            wp.from_torch(engine.v),
            wp.from_torch(engine.act),
            wp.from_torch(engine.residual_history),
            wp.from_torch(self.c_valid),
            wp.from_torch(self.c_clip),
            wp.from_torch(self.c_seg),
            wp.from_torch(self.c_frame),
            wp.from_torch(self.c_q),
            wp.from_torch(self.c_v),
            wp.from_torch(self.c_act),
            wp.from_torch(self.c_prev),
            wp.from_torch(self.stats),
            int(self.cfg.segment_frames),
            int(self.slot_mask),
            self.nq,
            self.nv,
            self.dof,
        ]
        self._rst_args = [
            engine._wp_ref,
            wp.from_torch(engine.clip),
            wp.from_torch(engine.frame),
            wp.from_torch(self.clip_starts),
            wp.from_torch(engine.done.view(torch.uint8)),
            wp.from_torch(self.lineage),
            wp.from_torch(engine.q),
            wp.from_torch(engine.v),
            wp.from_torch(warm),
            wp.from_torch(engine.act),
            wp.from_torch(engine.residual_history),
            wp.from_torch(engine.stats),
            wp.from_torch(self.c_valid),
            wp.from_torch(self.c_clip),
            wp.from_torch(self.c_seg),
            wp.from_torch(self.c_frame),
            wp.from_torch(self.c_q),
            wp.from_torch(self.c_v),
            wp.from_torch(self.c_act),
            wp.from_torch(self.c_prev),
            wp.from_torch(self.b_count),
            wp.from_torch(self.b_clip),
            wp.from_torch(self.b_frame),
            wp.from_torch(self.b_q),
            wp.from_torch(self.b_v),
            wp.from_torch(self.b_act),
            wp.from_torch(self.b_prev),
            wp.from_torch(self.stats),
            wp.from_torch(engine.obs_rng),
            wp.from_torch(self.active_flag),
            wp.from_torch(self.eff_branch_prob),
            self.seed,
            int(self.cfg.segment_frames),
            int(self.slot_mask),
            float(self.cfg.carried_prob),
            float(self.cfg.frame0_prob),
            1 if self.cfg.restore_prev_action else 0,
            self.nq,
            self.nv,
            self.dof,
        ]

    def record_boundaries(self, engine: Any) -> None:
        """Record valid 1s boundary states for alive envs (CUDA-graph safe)."""
        if self._use_warp and self._rec_args is not None:
            wp.launch(record_carried_boundaries_kernel, self.num_envs, inputs=self._rec_args)
            return
        # Pure-PyTorch fallback (CPU / tests).
        alive = (~engine.done) & (self.lineage != 0)
        if not alive.any():
            return
        idx = torch.nonzero(alive, as_tuple=False).reshape(-1)
        c = engine.clip.index_select(0, idx)
        f = engine.frame.index_select(0, idx)
        local_f = f - self.clip_starts.index_select(0, c.long())
        hit = (local_f > 0) & ((local_f % self.cfg.segment_frames) == 0)
        if not hit.any():
            return
        idx = idx[hit]
        c = c[hit]
        f = f[hit]
        seg = (local_f[hit] // self.cfg.segment_frames).to(torch.int32)
        h = ((c * 1664525 + 1013904223) ^ (seg * 22695477 + 1))
        h = h ^ (h >> 13)
        slot = (h & self.slot_mask).long()
        self.c_q[slot] = engine.q.index_select(0, idx)
        self.c_v[slot] = engine.v.index_select(0, idx)
        self.c_act[slot] = engine.act.index_select(0, idx)
        self.c_prev[slot] = engine.residual_history.index_select(0, idx)
        self.c_clip[slot] = c
        self.c_seg[slot] = seg
        self.c_frame[slot] = f
        self.c_valid[slot] = 1
        self.stats[0] += int(idx.numel())

    def apply_resets(self, engine: Any) -> None:
        """Apply branch-pool, frame-0, or boundary-cache resets to done envs (CUDA-graph safe)."""
        if self._use_warp and self._rst_args is not None:
            wp.launch(apply_carried_resets_kernel, self.num_envs, inputs=self._rst_args)
            return
        # Pure-PyTorch fallback (CPU / tests).
        done_idx = torch.nonzero(engine.done, as_tuple=False).reshape(-1)
        if done_idx.numel() == 0:
            return
        scale = float(self.active_flag[0].item())
        if scale <= 0.0:
            starts = self.clip_starts.index_select(0, engine.clip.index_select(0, done_idx).long())
            self.lineage[done_idx] = (engine.frame.index_select(0, done_idx) == starts).to(torch.uint8)
            return
        m = int(done_idx.numel())
        u0 = torch.rand(m, device=self.device)
        u1 = torch.rand(m, device=self.device)
        bc = int(self.b_count[0].item())
        cur_branch_prob = float(self.eff_branch_prob[0].item()) * scale
        for k in range(m):
            i = int(done_idx[k].item())
            if bc > 0 and float(u0[k].item()) < cur_branch_prob:
                b_idx = int(torch.randint(0, bc, (1,), device=self.device).item())
                engine.clip[i] = self.b_clip[b_idx]
                engine.frame[i] = self.b_frame[b_idx]
                engine.q[i] = self.b_q[b_idx]
                engine.v[i] = self.b_v[b_idx]
                if self.cfg.restore_prev_action:
                    engine.act[i] = self.b_act[b_idx]
                    engine.residual_history[i] = self.b_prev[b_idx]
                engine.stats[i, 0] = engine.ref[int(engine.frame[i].item()), 2]
                self.lineage[i] = 1
                self.stats[2] += 1
                continue
            c_cur = int(engine.clip[i].item())
            c_start = int(self.clip_starts[c_cur].item())
            f_cur = int(engine.frame[i].item())
            local_f = f_cur - c_start
            if local_f >= self.cfg.segment_frames and float(u1[k].item()) < self.cfg.carried_prob:
                seg = local_f // self.cfg.segment_frames
                h = ((c_cur * 1664525 + 1013904223) ^ (seg * 22695477 + 1)) & 0xFFFFFFFF
                if h >= 0x80000000:
                    h -= 0x100000000
                h = h ^ (h >> 13)
                slot = h & self.slot_mask
                if (
                    int(self.c_valid[slot].item()) != 0
                    and int(self.c_clip[slot].item()) == c_cur
                    and int(self.c_seg[slot].item()) == seg
                ):
                    engine.frame[i] = self.c_frame[slot]
                    engine.q[i] = self.c_q[slot]
                    engine.v[i] = self.c_v[slot]
                    if self.cfg.restore_prev_action:
                        engine.act[i] = self.c_act[slot]
                        engine.residual_history[i] = self.c_prev[slot]
                    engine.stats[i, 0] = engine.ref[int(engine.frame[i].item()), 2]
                    self.lineage[i] = 1
                    self.stats[1] += 1
                    continue
            self.lineage[i] = 1 if local_f == 0 else 0

    @torch.no_grad()
    def ingest_branch_states(
        self,
        clips: torch.Tensor,
        frames: torch.Tensor,
        q: torch.Tensor,
        v: torch.Tensor,
        act: torch.Tensor,
        prev: torch.Tensor,
        *,
        replace_pool: bool = True,
    ) -> int:
        """Populate pre-failure branch pool ``B`` from deterministic screening (outside CUDA graph)."""
        n_in = int(clips.numel())
        if n_in == 0:
            if replace_pool:
                self.b_count.zero_()
                self._branch_write_ptr = 0
            return 0
        cap = int(self.cfg.branch_pool_size)
        if replace_pool:
            take = min(n_in, cap)
            if n_in > cap:
                perm = torch.randperm(n_in, device=clips.device)[:cap]
                clips = clips.index_select(0, perm)
                frames = frames.index_select(0, perm)
                q = q.index_select(0, perm)
                v = v.index_select(0, perm)
                act = act.index_select(0, perm)
                prev = prev.index_select(0, perm)
            self.b_clip[:take].copy_(clips[:take].to(device=self.device, dtype=torch.int32))
            self.b_frame[:take].copy_(frames[:take].to(device=self.device, dtype=torch.int32))
            self.b_q[:take].copy_(q[:take].to(device=self.device, dtype=torch.float32))
            self.b_v[:take].copy_(v[:take].to(device=self.device, dtype=torch.float32))
            self.b_act[:take].copy_(act[:take].to(device=self.device, dtype=torch.float32))
            self.b_prev[:take].copy_(prev[:take].to(device=self.device, dtype=torch.float32))
            self.b_count.fill_(take)
            self._branch_write_ptr = take % cap
            return take
        # Ring-append mode
        written = 0
        for start in range(0, n_in, cap):
            chunk = min(n_in - start, cap - self._branch_write_ptr)
            dst_end = self._branch_write_ptr + chunk
            self.b_clip[self._branch_write_ptr : dst_end].copy_(
                clips[start : start + chunk].to(device=self.device, dtype=torch.int32)
            )
            self.b_frame[self._branch_write_ptr : dst_end].copy_(
                frames[start : start + chunk].to(device=self.device, dtype=torch.int32)
            )
            self.b_q[self._branch_write_ptr : dst_end].copy_(
                q[start : start + chunk].to(device=self.device, dtype=torch.float32)
            )
            self.b_v[self._branch_write_ptr : dst_end].copy_(
                v[start : start + chunk].to(device=self.device, dtype=torch.float32)
            )
            self.b_act[self._branch_write_ptr : dst_end].copy_(
                act[start : start + chunk].to(device=self.device, dtype=torch.float32)
            )
            self.b_prev[self._branch_write_ptr : dst_end].copy_(
                prev[start : start + chunk].to(device=self.device, dtype=torch.float32)
            )
            self._branch_write_ptr = dst_end % cap
            written += chunk
        cur = min(cap, int(self.b_count[0].item()) + written)
        self.b_count.fill_(cur)
        return cur

    @torch.no_grad()
    def ingest_boundary_states(
        self,
        clips: torch.Tensor,
        frames: torch.Tensor,
        q: torch.Tensor,
        v: torch.Tensor,
        act: torch.Tensor,
        prev: torch.Tensor,
    ) -> int:
        """Seed carried-state boundary table ``C`` from deterministic screening rollouts."""
        n_in = int(clips.numel())
        if n_in == 0:
            return 0
        c = clips.to(device=self.device, dtype=torch.int32)
        f = frames.to(device=self.device, dtype=torch.int32)
        local_f = f - self.clip_starts.index_select(0, c.long())
        seg = (local_f // self.cfg.segment_frames).to(torch.int32)
        valid_mask = seg > 0
        if not valid_mask.any():
            return 0
        c, f, seg = c[valid_mask], f[valid_mask], seg[valid_mask]
        q_v = q[valid_mask].to(device=self.device, dtype=torch.float32)
        v_v = v[valid_mask].to(device=self.device, dtype=torch.float32)
        act_v = act[valid_mask].to(device=self.device, dtype=torch.float32)
        prev_v = prev[valid_mask].to(device=self.device, dtype=torch.float32)
        # Match Warp _hash_slot exactly in int32 arithmetic
        c32 = c.to(torch.int64)
        s32 = seg.to(torch.int64)
        h = ((c32 * 1664525 + 1013904223) & 0xFFFFFFFF) ^ ((s32 * 22695477 + 1) & 0xFFFFFFFF)
        # Sign-extend to int32 for arithmetic right shift matching Warp int
        h_s = torch.where(h >= 0x80000000, h - 0x100000000, h)
        slot = ((h_s ^ (h_s >> 13)) & self.slot_mask).long()
        self.c_q[slot] = q_v
        self.c_v[slot] = v_v
        self.c_act[slot] = act_v
        self.c_prev[slot] = prev_v
        self.c_clip[slot] = c
        self.c_seg[slot] = seg
        self.c_frame[slot] = f
        self.c_valid[slot] = 1
        return int(slot.numel())

    def snapshot_stats(self) -> dict[str, int]:
        s = self.stats.detach().cpu().tolist()
        return {
            "carried_boundary_writes": int(s[0]),
            "carried_boundary_hits": int(s[1]),
            "carried_branch_hits": int(s[2]),
            "carried_frame0_refreshes": int(s[3]),
            "carried_branch_pool_size": int(self.b_count[0].item()),
            "carried_cache_occupied": int(self.c_valid.sum().item()),
        }
