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
