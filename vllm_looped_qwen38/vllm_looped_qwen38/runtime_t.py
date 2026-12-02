"""hy4x: per-step pass count shared between the GPUModelRunner patch and `LoopedQwen3_5Model.forward`.

`STEP` is a plain module global on purpose: the model forward is traced by dynamo (torch.compile), which installs a guard on
module globals it reads. Every distinct value of `STEP` therefore gets its own compiled graph (one recompile per T,
pre-warmed at startup) instead of a single trace with T baked in. Thread-locals are NOT guarded — that was the first
attempt and every step silently ran the T of the profiling run.
"""
from __future__ import annotations

import os
import threading

# T used by the model forward for the current step (clamped to the allocated passes in get_step_passes).
STEP = 1
# diagnostics only: when TRACE is on, count forward calls per resolved T
TRACE = False
COUNT: dict[int, int] = {}
# the LoopedQwen3_5Model instance (set from its __init__ in per-request mode); owns the per-k adapter profiles
INNER_MODEL = None


def apply_profile(k: int) -> None:
    """Swap in the adapter fold of k when the step's T changed (in place, CUDA-graph safe)."""
    m = INNER_MODEL
    if m is None or getattr(m, "_hy4x_profiles", None) is None:
        return
    if getattr(m, "_hy4x_loaded_k", None) != int(k):
        m._hy4x_apply_profile(int(k))

_local = threading.local()


def _st():
    if not hasattr(_local, "pending"):
        # pending = (runner, scheduler_output) of the step being executed, or None for dummy runs / capture
        _local.pending = None
        _local.force = None      # set by the warm-up to exercise a given T
    return _local


def env_int(name: str, default):
    v = os.environ.get(name, "").strip()
    return int(v) if v else default


def alloc_passes() -> int:
    """Passes allocated at startup (KV cache + per-pass layers) = VLLM_LOOPED_NUM_PASSES."""
    return max(1, env_int("VLLM_LOOPED_NUM_PASSES", 1))


def default_passes() -> int:
    """T used for requests that do not send `vllm_xargs.looped_passes`."""
    return max(1, env_int("VLLM_LOOPED_DEFAULT_PASSES", alloc_passes()))


def request_passes(sampling_params) -> int | None:
    """T requested by a request, or None if it did not ask (then the default applies)."""
    ea = getattr(sampling_params, "extra_args", None)
    if not ea:
        return None
    v = ea.get("looped_passes")
    if v is None:
        return None
    return max(1, int(v))


def set_pending(runner, scheduler_output) -> None:
    _st().pending = (runner, scheduler_output) if scheduler_output is not None else None


def clear_pending() -> None:
    _st().pending = None


def set_force(k) -> None:
    _st().force = k


def decide_step_passes() -> int:
    """T for the step about to be dispatched: max over the scheduled requests (clamped to the allocated T).
    Dummy runs / graph capture (no pending scheduler output) use T=1 so the FULL decode graphs are the plain model."""
    s = _st()
    if s.force is not None:
        return max(1, min(int(s.force), alloc_passes()))
    if s.pending is None:
        return 1
    runner, so = s.pending
    tbl = getattr(runner, "_hy4x_req_passes", {})
    t = default_passes()
    for rid in getattr(so, "num_scheduled_tokens", {}):
        idx = runner.req_states.req_id_to_index.get(rid)
        r = tbl.get(idx) if idx is not None else None
        if r is not None:
            t = max(t, r)
    return max(1, min(t, alloc_passes()))


def set_step_passes(k: int) -> None:
    global STEP
    STEP = int(k)


def per_request_enabled() -> bool:
    return os.environ.get("VLLM_LOOPED_PER_REQUEST", "").strip() not in ("", "0")


def get_step_passes(alloc: int) -> int:
    """Called from the model forward. Without the per-request feature the configured T is used unchanged;
    with it, STEP is set by the runner patch for every step (dummy runs included)."""
    if not per_request_enabled():
        return int(alloc)
    t = max(1, min(int(STEP), int(alloc)))
    if TRACE:
        COUNT[t] = COUNT.get(t, 0) + 1
    return t
