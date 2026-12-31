"""Periodic Sharded / Full-Library Forward Physics Screening in MJWarp.

Adapts MimicDuo's forward physics screening & pre-failure state branching
(arXiv:2612.45358, Sec. 4.4) and MimicNow's full-library failure screening
(arXiv:2612.39768, Sec. IV-A Eq. 2) directly onto FlashMimic's native MJWarp
simulator — with ZERO learned world model and ZERO dynamics mismatch:

- Periodically pauses training (outside CUDA graphs) to roll out either the full
  motion corpus (small/medium corpora) or a rotating shard PLUS all previously
  failing and near-failure clips (large 129k corpora) deterministically from frame 0.
- Identifies exact physics failures (``dz > root_z_err`` or ``tilt > 0.8``) AND
  near-failure risk peaks ``psi_w = min(max_t risk_t, 1) + max_t e_body / 0.25``.
- Harvests exact closed-loop pre-failure states ``(q, v, act, prev, frame, clip)``
  at ``[15, 30, 45]`` frames before each fall into ``CarriedStateCache``'s branch
  pool ``B``, and optionally seeds 1s boundary states into ``C``.
- Injects failing & high-risk segments directly into ``Sampling`` /
  ``PrototypeCriticalSampling`` so Thompson Sampling immediately prioritizes them.

Strictly opt-in (default OFF = zero overhead on baseline runs).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
import time
from typing import Any

import numpy as np
import torch

ALLOWED_FORWARD_SCREENING_KEYS = frozenset({
    "enabled",
    "start_frac",
    "interval_frac",
    "shard_size",
    "batch_size",
    "max_steps_per_clip",
    "risk_threshold",
    "branch_lookback",
    "branch_offsets",
    "fail_boost",
    "risk_boost",
    "seed_boundary_cache",
    "use_ema_actor",
})


def _req_float(name: str, val: Any, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"forward_screening.{name} must be finite float, got {val!r}")
    v = float(val)
    if not (lo <= v <= hi):
        raise ValueError(f"forward_screening.{name} must be in [{lo}, {hi}], got {v!r}")
    return v


def _req_int(name: str, val: Any, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise ValueError(f"forward_screening.{name} must be int in [{lo}, {hi}], got {val!r}")
    return int(val)


@dataclass(frozen=True)
class ForwardScreeningConfig:
    """Validated configuration for periodic deterministic MJWarp forward screening."""

    enabled: bool = False
    start_frac: float = 0.25
    interval_frac: float = 0.15
    shard_size: int = 0               # 0 = full library per round; >0 = shard + persistent fail/risk set
    batch_size: int = 512             # parallel screening lanes
    max_steps_per_clip: int = 1000    # step cap per clip rollout window (handles ultra-long clips cleanly)
    risk_threshold: float = 0.70      # near-failure risk score threshold (MimicNow Eq. 2 style)
    branch_lookback: int = 60         # ring buffer depth for harvesting pre-failure reached states
    branch_offsets: tuple[int, ...] = (15, 30, 45)
    fail_boost: float = 6.0           # Beta alpha boost for true physics failure bins
    risk_boost: float = 2.0           # Beta alpha boost for near-failure bins
    seed_boundary_cache: bool = True  # also seed 1s boundary states into CarriedStateCache.C
    use_ema_actor: bool = False       # False = live actor (MimicNow Table V)

    def __post_init__(self) -> None:
        for bname in ("enabled", "seed_boundary_cache", "use_ema_actor"):
            if not isinstance(getattr(self, bname), bool):
                raise ValueError(f"forward_screening.{bname} must be strict bool")
        object.__setattr__(self, "start_frac", _req_float("start_frac", self.start_frac, 0.01, 0.99))
        object.__setattr__(self, "interval_frac", _req_float("interval_frac", self.interval_frac, 0.02, 0.95))
        object.__setattr__(self, "shard_size", _req_int("shard_size", self.shard_size, 0, 200000))
        object.__setattr__(self, "batch_size", _req_int("batch_size", self.batch_size, 16, 16384))
        object.__setattr__(
            self, "max_steps_per_clip", _req_int("max_steps_per_clip", self.max_steps_per_clip, 50, 20000)
        )
        object.__setattr__(
            self, "risk_threshold", _req_float("risk_threshold", self.risk_threshold, 0.1, 5.0)
        )
        object.__setattr__(
            self, "branch_lookback", _req_int("branch_lookback", self.branch_lookback, 10, 250)
        )
        offs = tuple(int(x) for x in self.branch_offsets)
        if not offs or any(x < 1 or x >= self.branch_lookback for x in offs):
            raise ValueError(
                f"forward_screening.branch_offsets must be non-empty ints in [1, branch_lookback): {offs!r}"
            )
        object.__setattr__(self, "branch_offsets", offs)
        object.__setattr__(self, "fail_boost", _req_float("fail_boost", self.fail_boost, 0.0, 100.0))
        object.__setattr__(self, "risk_boost", _req_float("risk_boost", self.risk_boost, 0.0, 100.0))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["branch_offsets"] = list(d["branch_offsets"])
        return d


def parse_forward_screening_config(raw: Any) -> ForwardScreeningConfig | None:
    if raw is None or raw is False:
        return None
    if isinstance(raw, ForwardScreeningConfig):
        return raw if raw.enabled else None
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"forward_screening must be a mapping, False, or None, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw.keys()) - ALLOWED_FORWARD_SCREENING_KEYS)
    if unknown:
        raise ValueError(f"Unknown forward_screening field(s): {unknown}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"forward_screening.enabled must be strict bool, got {enabled!r}")
    raw_offs = raw.get("branch_offsets", (15, 30, 45))
    cfg = ForwardScreeningConfig(
        enabled=enabled,
        start_frac=raw.get("start_frac", 0.25),
        interval_frac=raw.get("interval_frac", 0.15),
        shard_size=raw.get("shard_size", 0),
        batch_size=raw.get("batch_size", 512),
        max_steps_per_clip=raw.get("max_steps_per_clip", 1000),
        risk_threshold=raw.get("risk_threshold", 0.70),
        branch_lookback=raw.get("branch_lookback", 60),
        branch_offsets=tuple(int(x) for x in raw_offs),
        fail_boost=raw.get("fail_boost", 6.0),
        risk_boost=raw.get("risk_boost", 2.0),
        seed_boundary_cache=raw.get("seed_boundary_cache", True),
        use_ema_actor=raw.get("use_ema_actor", False),
    )
    return cfg if cfg.enabled else None


class ForwardPhysicsScreener:
    """Deterministic MJWarp forward screener reusing the training engine's model & motion store."""

    def __init__(
        self,
        world: Any,
        cfg: ForwardScreeningConfig,
    ) -> None:
        self.cfg = cfg
        self._world = world
        self._screen_engine: Any = None
        self._screen_graph: Any = None
        self._next_frac = float(cfg.start_frac)
        self._shard_cursor = 0
        self._persistent_clips: set[int] = set()
        self.rounds_completed = 0
        self.history: list[dict[str, Any]] = []

        ends_cpu = world.ends.detach().cpu().numpy().astype(np.int64)
        self._ends_np = ends_cpu
        self._starts_np = np.concatenate(([0], ends_cpu[:-1]))
        self._lengths_np = ends_cpu - self._starts_np
        self._num_clips = int(len(ends_cpu))
        excluded = set(getattr(getattr(world, "sampler", None), "excluded_clip_set", ()))
        self._active_clips = np.asarray(
            [c for c in range(self._num_clips) if c not in excluded], dtype=np.int64
        )
        self._batch_n = min(int(cfg.batch_size), max(1, len(self._active_clips)))

    def should_screen(self, progress: float) -> bool:
        return len(self._active_clips) > 0 and float(progress) >= self._next_frac

    def _ensure_engine(self) -> Any:
        if self._screen_engine is not None:
            return self._screen_engine
        import warp as wp
        from .sim import Engine

        w = self._world
        m_cpu = getattr(w, "_mj_model_cpu", None)
        drive = getattr(w, "_drive_cpu", None)
        if m_cpu is None or drive is None:
            raise RuntimeError(
                "ForwardPhysicsScreener requires TrainingEngine._mj_model_cpu and _drive_cpu"
            )
        terr_pack = w.terrain.pack if getattr(w, "terrain", None) is not None else None
        actor_blind = bool(getattr(w, "actor_blind_terrain", False))
        with wp.ScopedDevice(str(w.device)):
            self._screen_engine = Engine(
                m_cpu,
                drive,
                w.ref,
                self._ends_np,
                n=self._batch_n,
                train=False,
                seed=int(w.seed) + 777,
                njmax=int(w.njmax),
                nconmax=int(w.nconmax),
                terrain_pack=terr_pack,
                actor_blind_terrain=actor_blind,
                future_offsets=w.future_offsets.detach().cpu().tolist(),
                spec=w.spec,
                vff=w.vff.detach().cpu().tolist(),
                device=w.device,
                action_gain_max=float(w._gain_g0 + w._gain_outer),
                action_gain_g0=float(w._gain_g0),
            )
            self._screen_graph = self._screen_engine.capture()
        return self._screen_engine

    def close(self) -> None:
        if self._screen_engine is not None:
            self._screen_engine.close()
            self._screen_engine = None
            self._screen_graph = None

    def _select_round_windows(self) -> list[tuple[int, int, int]]:
        """Select (clip_id, start_frame, max_steps) windows for this screening round."""
        active = self._active_clips
        n_act = len(active)
        shard = int(self.cfg.shard_size)
        if shard <= 0 or shard >= n_act:
            chosen = active.tolist()
        else:
            start = self._shard_cursor % n_act
            end = start + shard
            if end <= n_act:
                shard_ids = active[start:end].tolist()
            else:
                shard_ids = active[start:].tolist() + active[: end - n_act].tolist()
            self._shard_cursor = end % n_act
            # Always re-screen persistent failing / near-failure clips (MimicDuo Sec. 4.4).
            chosen_set = list(dict.fromkeys(list(self._persistent_clips) + shard_ids))
            chosen = chosen_set

        cap = int(self.cfg.max_steps_per_clip)
        windows: list[tuple[int, int, int]] = []
        for c in chosen:
            c_start = int(self._starts_np[c])
            c_len = int(self._lengths_np[c])
            if c_len <= cap + 50:
                windows.append((c, c_start, c_len - 1))
            else:
                # Frame-0 prefix + overlapping windows for long clips (MimicNow Appendix A).
                stride = max(cap - 100, 100)
                offset = 0
                while offset < c_len - 2:
                    steps = min(cap, c_len - 1 - offset)
                    windows.append((c, c_start + offset, steps))
                    if offset + cap >= c_len - 1:
                        break
                    offset += stride
        return windows

    @torch.no_grad()
    def _deterministic_policy_actions(self, learner: Any, obs: torch.Tensor) -> torch.Tensor:
        """Compute deterministic tanh(mean) actions matching eval & ONNX deployment."""
        obs_norm = getattr(learner, "obs_normalizer", None)
        x = obs_norm(obs) if obs_norm is not None else obs
        actor = learner.actor
        with torch.amp.autocast(device_type=obs.device.type, enabled=(obs.device.type == "cuda")):
            _, info = actor(x, training=False)
        mean = info.get("mean")
        if mean is None:
            raise RuntimeError("Actor forward(training=False) missing 'mean' in info")
        return torch.tanh(mean).float()

    @torch.no_grad()
    def run_round(self, agent: Any, progress: float) -> dict[str, Any]:
        """Run one deterministic MJWarp forward screening round and feed results to sampler & cache."""
        t0 = time.perf_counter()
        self._next_frac = float(progress) + float(self.cfg.interval_frac)
        eng = self._ensure_engine()
        learner = getattr(agent, "learner", None)
        if learner is None:
            return {"screened_windows": 0, "screen_wall_s": 0.0}

        windows = self._select_round_windows()
        dev = eng.device
        n_lanes = self._batch_n
        nq, nv, dof = eng.q.shape[1], eng.v.shape[1], eng.spec.dof
        lb = int(self.cfg.branch_lookback)
        root_z_err = float(eng.spec.root_z_error)
        seg_frames = (
            int(self._world.carried_state_cache.cfg.segment_frames)
            if getattr(self._world, "carried_state_cache", None) is not None
            else 50
        )

        # Rolling GPU ring buffer + zero-sync per-lane pre-failure harvest buffers.
        ring_q = torch.empty((lb, n_lanes, nq), dtype=torch.float32, device=dev)
        ring_v = torch.empty((lb, n_lanes, nv), dtype=torch.float32, device=dev)
        ring_act = torch.empty((lb, n_lanes, dof), dtype=torch.float32, device=dev)
        ring_prev = torch.empty((lb, n_lanes, 2 * dof), dtype=torch.float32, device=dev)
        ring_frame = torch.empty((lb, n_lanes), dtype=torch.int32, device=dev)

        n_offs = len(self.cfg.branch_offsets)
        harv_valid = torch.zeros((n_offs, n_lanes), dtype=torch.bool, device=dev)
        harv_frame = torch.zeros((n_offs, n_lanes), dtype=torch.int32, device=dev)
        harv_q = torch.zeros((n_offs, n_lanes, nq), dtype=torch.float32, device=dev)
        harv_v = torch.zeros((n_offs, n_lanes, nv), dtype=torch.float32, device=dev)
        harv_act = torch.zeros((n_offs, n_lanes, dof), dtype=torch.float32, device=dev)
        harv_prev = torch.zeros((n_offs, n_lanes, 2 * dof), dtype=torch.float32, device=dev)

        failed_clips: set[int] = set()
        risky_clips: set[int] = set()
        fail_frames_list: list[int] = []
        risk_frames_list: list[int] = []
        risk_scores_list: list[float] = []

        branch_clips_l: list[torch.Tensor] = []
        branch_frames_l: list[torch.Tensor] = []
        branch_q_l: list[torch.Tensor] = []
        branch_v_l: list[torch.Tensor] = []
        branch_act_l: list[torch.Tensor] = []
        branch_prev_l: list[torch.Tensor] = []

        bnd_clips_l: list[torch.Tensor] = []
        bnd_frames_l: list[torch.Tensor] = []
        bnd_q_l: list[torch.Tensor] = []
        bnd_v_l: list[torch.Tensor] = []
        bnd_act_l: list[torch.Tensor] = []
        bnd_prev_l: list[torch.Tensor] = []

        def _rot_down_z(q_wxyz: torch.Tensor) -> torch.Tensor:
            qx, qy = q_wxyz[:, 1], q_wxyz[:, 2]
            return -(1.0 - 2.0 * (qx * qx + qy * qy))

        import mujoco_warp as mw
        import warp as wp

        has_cache = getattr(self._world, "carried_state_cache", None) is not None
        seed_bnd = bool(self.cfg.seed_boundary_cache and has_cache)

        for w0 in range(0, len(windows), n_lanes):
            batch_w = windows[w0 : w0 + n_lanes]
            k_valid = len(batch_w)
            max_steps = max(w[2] for w in batch_w)

            clip_ids = np.zeros(n_lanes, dtype=np.int32)
            start_frames = np.zeros(n_lanes, dtype=np.int32)
            step_limits = np.zeros(n_lanes, dtype=np.int32)
            for j, (cid, sf, st) in enumerate(batch_w):
                clip_ids[j] = cid
                start_frames[j] = sf
                step_limits[j] = st
            if k_valid < n_lanes:
                clip_ids[k_valid:] = batch_w[0][0]
                start_frames[k_valid:] = batch_w[0][1]
                step_limits[k_valid:] = 1

            start_frames_t = torch.as_tensor(start_frames, dtype=torch.int32, device=dev)
            step_lim_t = torch.as_tensor(step_limits, dtype=torch.int32, device=dev)
            with wp.ScopedDevice(str(dev)):
                eng.clip.copy_(torch.as_tensor(clip_ids, dtype=torch.int32, device=dev))
                eng.frame.copy_(start_frames_t)
                eng.stats.zero_()
                eng.flags.zero_()
                eng.health.zero_()
                if eng.terrain is not None:
                    eng.terrain.apply_for_clips(eng.clip, None)
                eng.transition(1)
                eng.ctrl.copy_(eng.q[:, 7:])
                mw.kinematics(eng.m, eng.d)
                if eng.terrain is not None:
                    eng.terrain.update_height_scan(
                        eng.q,
                        eng.obs,
                        eng.obs_rng,
                        seed=int(eng.seed),
                        training=0,
                        initial=1,
                        write_to_actor_obs=not bool(getattr(eng, "actor_blind_terrain", False)),
                    )

            valid_mask = torch.zeros(n_lanes, dtype=torch.bool, device=dev)
            valid_mask[:k_valid] = True
            alive = valid_mask.clone()
            ever_failed = torch.zeros(n_lanes, dtype=torch.bool, device=dev)
            fail_frame_t = torch.full((n_lanes,), -1, dtype=torch.int32, device=dev)
            peak_risk = torch.zeros(n_lanes, dtype=torch.float32, device=dev)
            peak_risk_frame = eng.frame.clone()
            harv_valid.zero_()
            is_frame0_start = (
                start_frames_t == self._world.carried_state_cache.clip_starts.index_select(0, eng.clip.long())
                if seed_bnd
                else None
            )

            for step_idx in range(max_steps):
                # Check early-exit only once every 50 steps to avoid per-step GPU->CPU syncs.
                if step_idx > 0 and (step_idx % 50) == 0 and not alive.any():
                    break
                r_slot = step_idx % lb
                ring_q[r_slot].copy_(eng.q)
                ring_v[r_slot].copy_(eng.v)
                ring_act[r_slot].copy_(eng.act)
                ring_prev[r_slot].copy_(eng.residual_history)
                ring_frame[r_slot].copy_(eng.frame)

                if seed_bnd and step_idx > 0 and (step_idx % seg_frames) == 0:
                    b_mask = alive & is_frame0_start & (eng.frame == (start_frames_t + step_idx))
                    bi = torch.nonzero(b_mask, as_tuple=False).reshape(-1)
                    if bi.numel() > 0:
                        if bi.numel() > 128:
                            bi = bi[:128]
                        bnd_clips_l.append(eng.clip.index_select(0, bi).clone())
                        bnd_frames_l.append(eng.frame.index_select(0, bi).clone())
                        bnd_q_l.append(eng.q.index_select(0, bi).clone())
                        bnd_v_l.append(eng.v.index_select(0, bi).clone())
                        bnd_act_l.append(eng.act.index_select(0, bi).clone())
                        bnd_prev_l.append(eng.residual_history.index_select(0, bi).clone())

                actions = self._deterministic_policy_actions(learner, eng.obs)
                eng.units.copy_(actions)
                self._screen_graph.replay()

                # Zero-sync vectorized failure detection & pre-failure state capture!
                step_failed = alive & (eng.flags[:, 0] != 0)
                ever_failed |= step_failed
                fail_frame_t = torch.where(step_failed, eng.frame, fail_frame_t)

                if has_cache:
                    sf_col = step_failed.unsqueeze(-1)
                    for oi, off in enumerate(self.cfg.branch_offsets):
                        if step_idx >= off:
                            h_slot = (step_idx - off) % lb
                            harv_valid[oi] |= step_failed
                            harv_frame[oi] = torch.where(step_failed, ring_frame[h_slot], harv_frame[oi])
                            harv_q[oi] = torch.where(sf_col, ring_q[h_slot], harv_q[oi])
                            harv_v[oi] = torch.where(sf_col, ring_v[h_slot], harv_v[oi])
                            harv_act[oi] = torch.where(sf_col, ring_act[h_slot], harv_act[oi])
                            harv_prev[oi] = torch.where(sf_col, ring_prev[h_slot], harv_prev[oi])

                # Every 4 steps compute near-failure risk score (including terrain-edge overhang risk).
                if (step_idx & 3) == 0:
                    ref_r = eng._gather_ref(eng.frame)
                    dz_ratio = (ref_r[:, 2] - eng.q[:, 2]).abs() / root_z_err
                    dg_ratio = (_rot_down_z(eng.q[:, 3:7]) - _rot_down_z(ref_r[:, 3:7])).abs() / 0.8
                    term_prox = torch.maximum(dz_ratio, dg_ratio).clamp_max(1.0)
                    body_risk = (1.0 - eng.score[:, 0]).clamp_min(0.0)
                    psi = term_prox + body_risk
                    if eng.terrain is not None:
                        with wp.ScopedDevice(str(dev)):
                            eng.terrain.update_ground_z_5pt(eng._wp_ref, eng.frame, eng.ids, eng.pos)
                        gz = eng.terrain.ground_z_5pt  # [ref_pelvis, ref_lf, ref_rf, rob_lf, rob_rf]
                        ref_lf_z = ref_r[:, 13 * 3 + 2]
                        ref_rf_z = ref_r[:, 13 * 6 + 2]
                        # Detect stance-foot cliff overhang: ref foot expects elevated support, rob foot over drop-off.
                        lf_stance = (ref_lf_z - gz[:, 1]) < 0.14
                        rf_stance = (ref_rf_z - gz[:, 2]) < 0.14
                        lf_drop = torch.where(lf_stance, (gz[:, 1] - gz[:, 3]).clamp_min(0.0), torch.zeros_like(gz[:, 0]))
                        rf_drop = torch.where(rf_stance, (gz[:, 2] - gz[:, 4]).clamp_min(0.0), torch.zeros_like(gz[:, 0]))
                        overhang_risk = (torch.maximum(lf_drop, rf_drop) / 0.15).clamp_max(1.2)
                        psi = torch.maximum(psi, overhang_risk)
                    better = alive & (psi > peak_risk)
                    peak_risk = torch.where(better, psi, peak_risk)
                    peak_risk_frame = torch.where(better, eng.frame, peak_risk_frame)

                step_done = (eng.flags[:, 2] != 0) | ((step_idx + 1) >= step_lim_t)
                alive = alive & (~step_failed) & (~step_done)

            # Extract harvested pre-failure branch states ONCE per batch (zero inner-loop syncs!).
            if has_cache:
                for oi in range(n_offs):
                    hm = harv_valid[oi] & valid_mask
                    if hm.any():
                        hi = torch.nonzero(hm, as_tuple=False).reshape(-1)
                        branch_clips_l.append(eng.clip.index_select(0, hi).clone())
                        branch_frames_l.append(harv_frame[oi].index_select(0, hi).clone())
                        branch_q_l.append(harv_q[oi].index_select(0, hi).clone())
                        branch_v_l.append(harv_v[oi].index_select(0, hi).clone())
                        branch_act_l.append(harv_act[oi].index_select(0, hi).clone())
                        branch_prev_l.append(harv_prev[oi].index_select(0, hi).clone())

            # Collect batch outcomes on CPU (once per batch, outside CUDA graph).
            ef_cpu = ever_failed[:k_valid].cpu().numpy()
            ff_cpu = fail_frame_t[:k_valid].cpu().numpy()
            pr_cpu = peak_risk[:k_valid].cpu().numpy()
            pf_cpu = peak_risk_frame[:k_valid].cpu().numpy()
            for j, (cid, _, _) in enumerate(batch_w):
                if ef_cpu[j]:
                    failed_clips.add(int(cid))
                    fail_frames_list.append(int(ff_cpu[j]))
                elif pr_cpu[j] >= self.cfg.risk_threshold:
                    risky_clips.add(int(cid))
                    risk_frames_list.append(int(pf_cpu[j]))
                    risk_scores_list.append(float(pr_cpu[j]))

        # Update persistent failing/risky set for future sharded rounds.
        self._persistent_clips = set(failed_clips) | set(risky_clips)

        # Feed discovered failures & near-failures into Sampler (Thompson / critical pool).
        sampler = getattr(self._world, "sampler", None)
        if sampler is not None and hasattr(sampler, "inject_screening_results"):
            sampler.inject_screening_results(
                fail_frames=fail_frames_list,
                risk_frames=risk_frames_list,
                risk_scores=risk_scores_list,
                fail_boost=self.cfg.fail_boost,
                risk_boost=self.cfg.risk_boost,
            )

        # Feed harvested pre-failure states & boundary states into CarriedStateCache.
        branch_written = 0
        bnd_written = 0
        cache = getattr(self._world, "carried_state_cache", None)
        if cache is not None:
            # Invalidate stale pre-screening boundary cache entries before seeding fresh ones.
            cache.clear_boundary_cache()
            if branch_clips_l:
                branch_written = cache.ingest_branch_states(
                    torch.cat(branch_clips_l, dim=0),
                    torch.cat(branch_frames_l, dim=0),
                    torch.cat(branch_q_l, dim=0),
                    torch.cat(branch_v_l, dim=0),
                    torch.cat(branch_act_l, dim=0),
                    torch.cat(branch_prev_l, dim=0),
                    replace_pool=True,
                )
            else:
                # Zero failures found -> clear stale branch pool so training widens naturally!
                cache.ingest_branch_states(
                    torch.empty(0, dtype=torch.int32, device=dev),
                    torch.empty(0, dtype=torch.int32, device=dev),
                    torch.empty((0, nq), dtype=torch.float32, device=dev),
                    torch.empty((0, nv), dtype=torch.float32, device=dev),
                    torch.empty((0, dof), dtype=torch.float32, device=dev),
                    torch.empty((0, 2 * dof), dtype=torch.float32, device=dev),
                    replace_pool=True,
                )
            if bnd_clips_l:
                bnd_written = cache.ingest_boundary_states(
                    torch.cat(bnd_clips_l, dim=0),
                    torch.cat(bnd_frames_l, dim=0),
                    torch.cat(bnd_q_l, dim=0),
                    torch.cat(bnd_v_l, dim=0),
                    torch.cat(bnd_act_l, dim=0),
                    torch.cat(bnd_prev_l, dim=0),
                )

        wall_s = time.perf_counter() - t0
        self.rounds_completed += 1
        flat_fc = getattr(sampler, "flat_clip_count", None) if sampler is not None else None
        if flat_fc is not None:
            fc_int = int(flat_fc)
            flat_failed = sum(1 for c in failed_clips if c < fc_int)
            terr_failed = sum(1 for c in failed_clips if c >= fc_int)
            terr_total = max(1, sum(1 for cid, _, _ in windows if cid >= fc_int))
            overall_rate = len(failed_clips) / max(1, len({cid for cid, _, _ in windows}))
            terr_rate = terr_failed / terr_total
            eff_rate = max(overall_rate, terr_rate)
        else:
            flat_failed = len(failed_clips)
            terr_failed = 0
            eff_rate = len(failed_clips) / max(1, len({cid for cid, _, _ in windows}))
        eff_branch_p = (
            cache.update_adaptive_branch_prob(eff_rate)
            if cache is not None and hasattr(cache, "update_adaptive_branch_prob")
            else 0.0
        )
        summary = {
            "round": self.rounds_completed,
            "progress": round(float(progress), 4),
            "screened_windows": len(windows),
            "failed_clips": len(failed_clips),
            "flat_failed_clips": int(flat_failed),
            "terrain_failed_clips": int(terr_failed),
            "risky_clips": len(risky_clips),
            "branch_states_harvested": branch_written,
            "boundary_states_seeded": bnd_written,
            "eff_branch_prob": round(float(eff_branch_p), 4),
            "screen_wall_s": round(wall_s, 3),
        }
        self.history.append(summary)
        return summary
