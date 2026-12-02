# hy4x — VM105 deployment patches (Looped Qwen3.8-27B on vLLM 0.34)

Local optimizations for serving the Looped Qwen3.8-27B plugin on VM105
(2x RTX 3090, vLLM 0.34, TP2, INT6-Flat base, MTP speculative decoding).
The plugin-side edits are already part of this repo's sources; the scripts
here are the record of how those edits were made, plus the two vLLM-side
edits that live outside this repo.

## `patchers/` — idempotent source patches

Exact-string patches with asserts; each supports `--check` and refuses to
run on a tree it does not recognize. Apply in this order on a fresh
deployment (plugin installed editable at `~/loopedqwen-src`):

| # | script | target | what it does |
|---|--------|--------|--------------|
| 1 | `patch_looped_tp.py` | plugin (`layers.py`, `modeling`) | TP>1: per-rank LoRA slice sharding, row-parallel delta all-reduced before being added; removes the TP=1 restriction |
| 2 | `patch_looped_pert.py` | plugin (`modeling`) + new modules `runtime_t.py`, `per_request_t.py` | per-request pass count: step T = min(request T, allocated T); GPUModelRunner patch |
| 3 | `patch_looped_pert2.py` | plugin (`modeling`) | uncompiled dispatcher + one `_LoopedForwardT` unit per T (vLLM 0.34 drops all dynamo guards, so T must be constant per compiled unit) |
| 4 | `patch_looped_pert3.py` | plugin (`modeling`) | per-unit code objects (a shared code object would serve the first unit's graph to all units) |
| 5 | `patch_looped_pert4.py` | plugin (`modeling`) | per-unit owner attribute names -> distinct vLLM compile-cache keys |
| 6 | `patch_looped_pert5.py` | plugin (`modeling`) | folded adapter profile per k (adapters depend on remaining passes), swapped in place — CUDA-graph safe; LoopCD omega mirrors the fixed-T rule |
| 7 | `patch_looped_pert6.py` | plugin (`modeling`) | per-T compile-cache namespace (`set_model_tag("pert_T{k}")`) |
| 8 | `patch_looped_int6.py` | vLLM `qwen3_5.py` + plugin (`modeling`) | INT6-Flat base: quant_config for `VocabParallelEmbedding`; `weight_scale` fallback in `load_loop_adapters` |
| 9 | `patch_vllm_mtp.py` | vLLM `qwen3_5/nvidia/mtp.py` | MTP draft model: quantized `embed_tokens` |
| 10 | `patch_looped_alias.py` | plugin (`__init__.py`) | `<served-name>-tK` aliases -> `vllm_xargs.looped_passes`, for gateways that drop `vllm_xargs` (already applied to this repo) |

## `deploy/` — production service files

Repo copies are sanitized: `$HOME` / `%h` placeholders instead of the real user home; set `User=`
in the unit (or hardcode paths) when deploying.

* `qwen38-27b.service` — systemd unit (sanitized with `%h` = home of `User=`)
* `launch_looped.sh` — launcher (serves with MTP + per-request T; runs with
  `VLLM_USE_AOT_COMPILE=0` because the AOT compile cache is keyed without T;
  adds the `-tK` aliases as served names).
* `10-strata-conflict.conf`, `20-no-flashinfer-sampler.conf`,
  `30-fp8-kv.conf` — systemd drop-ins for `qwen38-27b.service`
  (mutual exclusion with the standby model; FlashInfer sampler off — its JIT
  needs nvcc, which must not run inside the service; fp8_e4m3 KV +
  FLASHINFER attention backend + `qwen3_xml` tool parsing at CTX 229376).

Production on VM105 as of 2026-12-02: `qwen3.8-27b` (T=1, ~113 tok/s
single-stream incl. prefill) with aliases `qwen3.8-27b-t2/-t3/-t4`
(~80/70/57 tok/s), MTP `num_speculative_tokens=3`, KV cache 236,544 tokens,
211K-token prompt passes needle retrieval 2/2.

## Environment (tested combination)

| component | version / notes |
|---|---|
| GPU / OS | 2× RTX 3090 (sm_86, TP=2), Ubuntu 24.04, CUDA 13 runtime |
| Python venv | `~/vllm-lp` (Python 3.12) |
| vLLM | **0.34.0** (the per-T compile-unit design is 0.34-specific) |
| torch | 2.10-era cu13 build pulled in by vLLM |
| `flashinfer-cubin` | 0.7.3 — public on **PyPI** (`pip install flashinfer-cubin==0.7.3`) |
| `flashinfer-jit-cache-sm80` | 0.7.3+cu130 ("sm80" covers all sm8x) — public on the **flashinfer.ai cu130 wheel index** (`--extra-index-url https://flashinfer.ai/whl/cu130`) |
| `flashinfer-jit-cache` (shim) | 0.7.3+cu130 — **required**: without it `import flashinfer` fails with `module 'flashinfer_jit_cache' has no attribute '__version__'`; same flashinfer.ai index |
| weights | **downloaded, not self-quantized**: INT6-Flat (AutoRound, 6.6 bpw) 27B base from [`Minachist/Qwen3.8-27B-INT6-Flat-6.6bpw-AutoRound`](https://huggingface.co/Minachist/Qwen3.8-27B-INT6-Flat-6.6bpw-AutoRound) (ships its own `vllm-patch/` for the packed embeddings, which `patch_looped_int6.py` mirrors) + the adapter/MTP sidecar from [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) |
| KV cache | `fp8_e4m3` needs the FLASHINFER attention backend on sm86 (`30-fp8-kv.conf`); FlashInfer sampler must stay OFF (`20-no-flashinfer-sampler.conf`, its JIT would need nvcc inside the service) |


**Offline fallback wheels** (kept on the deployment box at `/mnt/aimodels/models/_wheels/`,
in case flashinfer.ai is unreachable; verify with SHA256 before installing):

- `flashinfer_cubin-0.7.3-py3-none-any.whl` (1.76 GB) — `115b96065fa2dcc1674c74fcb0544ec2890a6fa4a8519b2251d1f6ab3d780093`
- `flashinfer_jit_cache_sm80-0.7.3+cu130-cp39-abi3-manylinux_2_28_x86_64.whl` (160.7 MB) — `c04c3fd68343045ba9bcab52e6839c104577c7539cff6712df146b1ef639438b`

Everything else in the stack (vLLM 0.34.0, torch cu13, NVIDIA CUDA runtime libs) is ordinary PyPI
content. The per-request-T adapter checkpoint is `ckpt_200.safetensors` (+ `ckpt_200.json`, 251 MB)
from the sliderforthewin v3.1 release; the MTP draft tensors (`model-mtp.safetensors`) and the
model's own `vllm-patch/` ship **inside** the Minachist INT6 checkpoint download. vLLM's AOT compile
cache (~10 GB in `~/.cache/vllm/`) is **not** needed — it is rebuilt on the first cold start
(~5–11 min), after which warm starts are ~100 s.
## Reproducing from scratch

1. Create the venv and install vLLM 0.34.0 + the three flashinfer packages above.
2. Clone this repo and install the plugin editable: `pip install -e ./vllm_looped_qwen38`.
3. Patchers: everything under `patchers/` that targets the **plugin** is already applied to the
   sources in this repo (re-running them is a no-op and `--check` passes). The two **vLLM-side**
   patchers must be run against the fresh venv: `patch_looped_int6.py` (step 8) and
   `patch_vllm_mtp.py` (step 9) — without them a quantized INT6 checkpoint / MTP draft cannot load
   its packed `embed_tokens`.
4. Download the base + adapter/MTP sidecar weights. The adapter is selected by the
   `VLLM_LOOPED_CKPT` env var: unset = auto-downloaded from sliderforthewin (see the
   env-var table in [`vllm_looped_qwen38/README.md`](../vllm_looped_qwen38/README.md));
   the production launcher pins it to a local `ckpt_200.safetensors` copy instead.
   Then launch either via the systemd unit
   (`deploy/qwen38-27b.service` + the two drop-ins; `20-no-flashinfer-sampler.conf` must not be
   removed) or directly with `deploy/launch_looped.sh serve <T> <omega> <TP> <base>`.
5. Check `~/vllm-lp` has no `CUDA_HOME`/nvcc exported for the service; the NVRTC/Humming kernels
   use the loader path the launcher sets, not a toolkit.
