"""hy4x: per-request loop count for the Looped plugin (`vllm_xargs: {"looped_passes": T}` in the request).

Why this is needed
------------------
T is baked into the engine at startup in three places: per-pass KV / GDN-state allocation, the captured CUDA graphs
(the pass loop is unrolled at capture time), and the dynamo-compiled model (vLLM traces each compiled unit once and drops
all guards, so a Python-level T becomes a constant).

Design
------
* Start the engine with the *allocated* T (``VLLM_LOOPED_NUM_PASSES=T_max``) so KV exists for every pass.
* Each request may ask for ``1 <= T <= T_max`` via ``vllm_xargs.looped_passes`` -> ``SamplingParams.extra_args``.
* Every step runs ``T_step = max(T of the scheduled requests)`` (a request never gets *fewer* passes than it asked for;
  a T=1 request batched with a T=3 request also gets 3 for that step).
* One compiled forward unit per T (``_LoopedForwardT`` in the modeling file); the outer model is a plain-Python dispatcher.
* FULL CUDA graphs are keyed by ``BatchExecutionDescriptor``; T is encoded in its ``num_active_loras`` field (inert for a
  non-LoRA model): T=1 uses the ordinary graphs (num_active_loras=0), and at startup one extra set of FULL graphs is captured
  per T=2..T_max with ``num_active_loras=T-1``. Decode steps of a T>1 request replay them; anything without a graph
  (prefill, unusual shapes) runs eagerly through the compiled unit of that T.
* Every T unit is constructed under its own ``set_model_tag("pert_Tk")`` -> its own vLLM compile-cache directory. Without that,
  structurally identical pieces of different units share cache keys but differ in runtime arity (IndexError inside the AOT
  runtime wrapper). With it, the compile cache stays enabled; a restart still pays Dynamo tracing (~20–40 s per unit) and
  the per-T CUDA graph capture (~35–45 s per extra T), which the cache does not cover.

Installed lazily from ``LoopedQwen3_5Model.__init__`` (worker process only) when ``VLLM_LOOPED_PER_REQUEST=1``.
Debug trace: set ``HY4X_PERT_LOG=/dev/shm/pert.log`` to record every dispatch decision and the per-T capture results.
"""
from __future__ import annotations

import dataclasses
import logging
import os
import time

from . import runtime_t

_INSTALLED = False
_FULL = None
_LOG = os.environ.get("HY4X_PERT_LOG", "")
_logf = None


def _trace(msg: str) -> None:
    global _logf
    if not _LOG:
        return
    try:
        if _logf is None:
            _logf = open(_LOG, "a", buffering=1)
        _logf.write(msg + "\n")
    except Exception:
        pass


def _key_for(t: int) -> int:
    return t - 1


def install() -> bool:
    global _INSTALLED, _FULL
    if _INSTALLED or os.environ.get("VLLM_LOOPED_PER_REQUEST", "").strip() in ("", "0"):
        return False
    from vllm.v1.worker.gpu import model_runner as mr

    R = mr.GPUModelRunner
    try:
        from vllm.config.compilation import CUDAGraphMode
    except ImportError:  # older layout
        from vllm.config.compilation import CudagraphMode as CUDAGraphMode  # type: ignore
    _FULL = CUDAGraphMode.FULL

    orig_add = R.add_requests

    def add_requests(self, scheduler_output):
        orig_add(self, scheduler_output)
        tbl = getattr(self, "_hy4x_req_passes", None)
        if tbl is None:
            tbl = self._hy4x_req_passes = {}
        for nr in getattr(scheduler_output, "scheduled_new_reqs", ()):
            idx = self.req_states.req_id_to_index.get(nr.req_id)
            if idx is not None:
                tbl[idx] = runtime_t.request_passes(nr.sampling_params)
    R.add_requests = add_requests

    orig_exec = R.execute_model

    def execute_model(self, scheduler_output, *args, **kwargs):
        runtime_t.set_pending(self, scheduler_output)
        try:
            return orig_exec(self, scheduler_output, *args, **kwargs)
        finally:
            runtime_t.clear_pending()
    R.execute_model = execute_model

    orig_dispatch = mr.dispatch_cg_and_sync_dp
    _last_ts = [None]
    _acc: dict[int, list] = {}

    def dispatch_cg_and_sync_dp(*args, **kwargs):
        t_step = runtime_t.decide_step_passes()
        if kwargs.get("need_eager"):
            # memory profiling run: size the activations for the full allocated T (also compiles the T=T_alloc unit)
            t_step = runtime_t.alloc_passes()
        runtime_t.set_step_passes(t_step)
        # the adapter fold depends on how many passes the step runs (rem_idx); swap it in place if k changed.
        # Enqueued on the current stream, i.e. ordered after the previous step's kernels.
        runtime_t.apply_profile(t_step)
        desc, dp = orig_dispatch(*args, **kwargs)
        mode = desc.cg_mode
        if t_step > 1:
            if mode == _FULL:
                # replay the FULL graph captured for this T (keyed by num_active_loras = T-1)
                desc = dataclasses.replace(desc, num_active_loras=_key_for(t_step))
            else:
                # no FULL graph for this shape: eager run of the compiled unit for this T (prefill etc.)
                desc = dataclasses.replace(desc, cg_mode=CUDAGraphMode.NONE, num_reqs=None)
        if _LOG:
            now = time.perf_counter()
            if _last_ts[0] is not None and mode != CUDAGraphMode.NONE:
                a = _acc.setdefault(t_step, [0.0, 0])
                a[0] += now - _last_ts[0]
                a[1] += 1
                if a[1] % 100 == 0:
                    _trace("step-time t=%d %s: avg %.1f ms over %d steps" % (t_step, mode.name, 1000.0 * a[0] / a[1], a[1]))
                    a[0] = 0.0
            _last_ts[0] = now
        _trace("dispatch t=%d mode=%s->%s toks=%d reqs=%s uniform=%s" % (
            t_step, mode.name, desc.cg_mode.name, desc.num_tokens, desc.num_reqs, desc.uniform_token_count))
        return desc, dp
    mr.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp

    # remember the arguments of the engine's own capture call so we can repeat it once per T
    from vllm.v1.worker.gpu import cudagraph_utils as cu

    orig_mgr_capture = cu.ModelCudaGraphManager.capture

    def mgr_capture(self, *args, **kwargs):
        self._hy4x_capture_args = (args, kwargs)
        return orig_mgr_capture(self, *args, **kwargs)
    cu.ModelCudaGraphManager.capture = mgr_capture

    orig_capture = R.capture_model

    def capture_model(self, *args, **kwargs):
        out = orig_capture(self, *args, **kwargs)
        try:
            _capture_per_t(self)
        except Exception as e:  # never block startup; T>1 decode then runs eagerly
            logging.getLogger(__name__).warning(
                "hy4x: per-T graph capture failed (%s: %s); T>1 steps will run eagerly", type(e).__name__, e)
        return out
    R.capture_model = capture_model

    _INSTALLED = True
    return True


def _capture_per_t(runner) -> None:
    """Capture one more set of FULL graphs per T = 2..T_alloc, keyed by num_active_loras = T-1."""
    mgr = getattr(runner, "cudagraph_manager", None)
    if mgr is None or runtime_t.alloc_passes() < 2:
        return
    recorded = getattr(mgr, "_hy4x_capture_args", None)
    if recorded is None:
        _trace("capture_per_t: manager capture call not observed")
        return
    args, kwargs = recorded
    saved_full = list(mgr._capture_descs.get(_FULL, []))
    saved_pw = list(mgr._capture_descs.get(CUDAGraphMode_PIECEWISE(), []))
    try:
        # only FULL graphs per T: PIECEWISE (prefill) steps of T>1 run eagerly, see module docstring
        mgr._capture_descs[CUDAGraphMode_PIECEWISE()] = []
        for t in range(2, runtime_t.alloc_passes() + 1):
            mgr._capture_descs[_FULL] = [dataclasses.replace(d, num_active_loras=_key_for(t)) for d in saved_full]
            before = len(mgr.graphs)
            runtime_t.set_force(t)
            # the capture's dummy runs do not go through dispatch_cg_and_sync_dp, so set the step T here too
            runtime_t.set_step_passes(t)
            runtime_t.apply_profile(t)
            runtime_t.COUNT.clear()
            runtime_t.TRACE = True
            t0 = time.time()
            mgr.capture(*args, **kwargs)
            runtime_t.TRACE = False
            new = [d for d in mgr.graphs if d.num_active_loras == _key_for(t)]
            _trace("capture_per_t T=%d: %d new FULL graphs in %.1fs, forward calls by T: %s: %s" % (
                t, len(mgr.graphs) - before, time.time() - t0, dict(runtime_t.COUNT),
                sorted((d.num_reqs, d.num_tokens, d.uniform_token_count) for d in new)))
    finally:
        mgr._capture_descs[_FULL] = saved_full
        mgr._capture_descs[CUDAGraphMode_PIECEWISE()] = saved_pw
        runtime_t.set_force(None)
        runtime_t.set_step_passes(1)


def CUDAGraphMode_PIECEWISE():
    from vllm.config.compilation import CUDAGraphMode
    return CUDAGraphMode.PIECEWISE
