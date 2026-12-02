# Looped Qwen3.8-27B

**A smarter, 2× more concise local coding & reasoning AI — upgrading `Qwen 3.8 27B` to loop internally before speaking so it solves harder problems in half the `<think>` tokens (`~2–3.5×` faster time-to-answer).**

- **New to local AI? Read the plain-English [Everyday AI User Guide](docs/USER_GUIDE.md)** *(Browser Chat, Mac App, Claude Code, Cursor, Cline)*
- **Download Mac `.dmg` & Installers:** [**GitHub Releases (`v3.1.2` Latest)**](https://github.com/jasontitus/loopedqwen/releases/latest) · [**Changelog & Resolved Issues**](CHANGELOG.md)
- **Weights & MTP Sidecar:** [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)
- **Developer Plugins:** [`plugins/looped_qwen38/`](plugins/looped_qwen38/README.md) (`mlx-serve` `v0.3.5`) · [`vllm_looped_qwen38/`](vllm_looped_qwen38/README.md) (`vLLM` `v0.3.1`)

> [!IMPORTANT]
> **Updated in [`v3.1.2`](https://github.com/jasontitus/loopedqwen/releases/tag/v3.1.2) (`liblooped_qwen38` `v0.3.5`):**
> - **Fixed Bonsai `1.76-bit` MTP speculative decoding (`0%` → `71.8%–79.3%` acceptance, `+41%` faster `<think>` decode, `~1.3 GB` less RAM):** Synced with the official `CommunityServe/plugins` catalog (`v0.3.5`, PR #3), letting the host rotate Bonsai's MTP head directly and fixing error-path memory safety. Fits comfortably on `16 GB` & `24 GB` Macs (`12.1–12.6 GB` peak Unified Memory at `16k–32k` context with full MTP ON or `6×` concurrent streams!).
> - **Safe pack re-exports (PR #2):** `export_mlx_serve_pack.py` now never overwrites base model `generation_config.json` through stale symlinks, refuses overlapping `--out` paths, and cleans stale base links (`8/8` regression tests).
> - **`vLLM`, MLX, & CUDA reliability fixes (PR #1):** Atomic two-phase `reload_loop_adapters()`, `TP=1` validation, `T_max` pass-slot clamping, packed 1D `thinking_mask` isolation for `LoopCD-Hidden`, opt-in `loop_guards.py`, plus MIT `LICENSE`.
> - *Installed an earlier release? Re-run the one-line Mac installer below to upgrade in ~5 seconds (`0 GB` re-downloaded).*

![Official 80k Benchmark Scorecard](assets/charts/01_hero_benchmark_comparison.png)

---

## This Fork — hy4x: Production Serving on 2× RTX 3090

> Upstream ships the vLLM plugin with `TP=1` only. This fork carries the serving-layer changes we run
> in production on a dual-RTX-3090 box. The model's weights and quality-affecting logic are untouched
> (beyond the adapter math needed for TP) — everything here is about *how* it is served.
> Patchers and deployment files: [`hy4x/`](hy4x/README.md).

### 1. Tensor parallelism — dual RTX 3090 (TP=2)

The plugin hard-raised on `tensor_parallel_size != 1`: the per-pass LoRA adapter slices were computed
in **full-dimension** coordinates, and row-parallel targets never all-reduced the adapter delta.
This fork:

- maps output slices onto each rank's shard (`SlicedLoRALinear.shard_slices_for_tp`: column-parallel
  targets cut B, row-parallel targets cut A, positions mapped through the stacked section layout);
- all-reduces the row-parallel delta *before* it is added (the base layer's own all-reduce happens first);
- removes the `TP=1` restriction.

Verified numerically: greedy decode TP=1 vs TP=2 differs by mean |Δlogprob| **0.0044**, the same
order as a no-adapter control (0.0042) — i.e. the sharding itself is neutral.

### 2. Per-request loop count (T) — "easy jobs cheap, hard jobs deep"

T (passes over the core block, layers 24–39) used to be a server-wide constant. Now **each request
picks its own T** via `SamplingParams.extra_args["looped_passes"]` (`vllm_xargs` in the chat API),
clamped to the allocated maximum; gateways that rebuild requests and drop `vllm_xargs` (e.g. new-api)
can use the `<model>-tK` model aliases instead (`qwen3.8-27b-t3` → 3 passes). T=1 is the plain 27B
(adapters zeroed). Making this work on vLLM 0.34 required, among other things:

- one compiled forward unit per T with its own code object, owner attributes and compile-cache
  namespace (vLLM drops *all* dynamo guards, so T must be constant per compiled unit), each with its
  own captured CUDA-graph set;
- adapters are conditioned on (pass index, **remaining** passes), so one fold per k is prepared at
  startup and swapped in place when a step's T changes (same buffer addresses → captured graphs stay
  valid).

Verified numerically: a per-request T=3 run matches the fixed-T=3 server (76.9% identical greedy
tokens, mean |Δlogprob| 0.0028 — same-compiler noise).

### 3. MTP speculative decoding on the quantized base

`num_speculative_tokens=3` works on the Looped architecture once the Qwen3.5 MTP draft's
`VocabParallelEmbedding` accepts `quant_config` (the INT6 checkpoint packs embeddings INT8) — patched
in vLLM and mirrored in the plugin's `load_loop_adapters`. Acceptance ~2.3/4 at every T.

### 4. Deployment (scripts, not plugin code)

INT6-Flat base (fits 2×24 GB with room for KV), fp8_e4m3 KV cache + FlashInfer attention backend,
AOT compile cache for ~100 s warm starts (keys separated per adapter topology), systemd unit +
launcher — see [`hy4x/deploy/`](hy4x/deploy/) and [`hy4x/README.md`](hy4x/README.md).

### Measured results (2× RTX 3090 24 GB, TP=2, INT6-Flat, MTP k=3, vLLM 0.34, 2026-12-02)

| Metric | Result |
|---|---|
| Decode, T=1 (= plain 27B) | **~113 tok/s** single stream incl. prefill |
| Decode, T=2 / T=3 / T=4 (`-tK` aliases) | **~80 / ~70 / ~57 tok/s** incl. prefill |
| Prefill | ~2.9k tok/s |
| Throughput @ 4 / 8 / 16 concurrent streams (T=1) | 382 / 366 / 361 tok/s |
| Context | CTX 229,376; KV cache 236,544 tokens (fp8_e4m3); **211K-token prompt passes 2/2 needle retrieval** |
| Warm start (AOT compile cache) | ~101 s (226 s without AOT) |

Quality spot-check (same base model, 4 coding tasks, temp 0.2, 2026-12-01 — what the loops buy):

| Task | Flat 27B INT6 (110–130 tok/s) | Flat Flash-Next (73 tok/s) | **Looped T=3** |
|---|---|---|---|
| T1 — write & pass an AVX2 kernel | pass | pass | pass |
| T2 — find 2 injected bugs | fail | fail | **2/2** (TP2 run: 1/2, temp-0.2 variance) |
| T3 — register a new ggml op | incomplete enumeration | incomplete enumeration | **complete** |
| T4 — 24-fact write-up | 19/24 | 19/24 | **24/24** |

In short: at T=1 you pay nothing and keep the flat model's speed; when a task is hard, one alias
(or one `vllm_xargs` field) buys the extra depth.

---

## Start Here — For Everyday AI Users (No Coding Needed)

### 1. Run on an Apple Silicon Mac (`24 GB+` RAM)

*(Already use **[MLX-Serve](https://mlxserve.com/)** or Homebrew `mlx-serve` and already downloaded `Qwen 3.8`? Our installer reuses your existing model automatically with **`0 GB` re-downloaded**!)*

- **Fastest (1 line in Terminal — zero macOS security popups):**
  Open **Terminal** (`Cmd + Space` → type `Terminal`) and paste:
  ```bash
  curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash
  ```
- **Or use the Mac Disk Image (`.dmg`):**
  Download **[`Looped-Qwen3.8-Mac-Installer.dmg`](https://github.com/jasontitus/loopedqwen/releases/latest/download/Looped-Qwen3.8-Mac-Installer.dmg)**, open it, and right-click → **Open** on **`Install Looped Qwen3.8.command`**.

As soon as setup finishes, **your browser automatically opens `http://127.0.0.1:11234` to a local ChatGPT-style chat window!** It also appears automatically inside **[MLX-Serve.app](https://github.com/ddalcu/mlx-serve/releases/latest/download/MLX-Serve.dmg)** as `Looped-Qwen3.8-27B`.

### 2. Connect Claude Code, Cursor, Cline, or Any Chat App

Once running (`http://127.0.0.1:11234` on Mac, or `http://<gpu-ip>:8000` on NVIDIA GPUs):

- **Claude Code / Codex / OpenCode / Aider (1 command on Mac):**
  ```bash
  mlx-serve launch claude     # or: codex, opencode, aider
  ```
- **Cursor / Cline / Roo Code / Continue / ChatBox / OpenWebUI (OpenAI-compatible settings):**
  - **Base URL:** `http://127.0.0.1:11234/v1` *(Mac)* or `http://<gpu-ip>:8000/v1` *(CUDA)*
  - **API Key:** `local`
  - **Model:** `Looped-Qwen3.8-27B` *(Mac)* or `Qwen/Qwen3.8-27B` *(CUDA)*

### 3. Run on a PC or Cloud GPU (`RunPod` / `Vast.ai` / `Lambda` — `48 GB+` NVIDIA GPU)

Open a terminal on your Linux GPU machine or cloud pod and paste **one line** (automatically picks `FP8` on `48 GB` GPUs or `BF16` on `80 GB+` GPUs, `TP=1`):

```bash
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_cuda.sh | bash
```

See **[`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)** for full hardware sizing (`24 GB / 36 GB / 48 GB+`), step-by-step cloud GPU rental instructions, and troubleshooting.

---

## For AI Developers & ML Engineers

### Option A: Pure Python on Apple Silicon (`mlx-lm`, No `mlx-serve` Binary)

```bash
# One-line isolated venv installer:
curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash -s -- --python

# Or from a local clone (reuses "$HOME/.mlx-serve/models" or HF cache automatically):
pip install -r requirements.txt
python3 scripts/run_mlx.py --prompt "Find all positive integers n such that n^2 + 19n + 89 is a perfect square."
```

### Option B: Existing `vLLM` Environment (2 Commands) or Docker

`vllm-looped-qwen38` (`v0.3.1`) registers via `vllm.general_plugins` and **auto-downloads the `240 MB` `v3.1` adapter** from HuggingFace on first launch (`T=3 + LoopCD-Hidden ω=0.15` by default):

```bash
pip install "git+https://github.com/jasontitus/loopedqwen.git#subdirectory=vllm_looped_qwen38"

# 80 GB+ GPU (BF16) — swap to Qwen/Qwen3.8-27B-FP8 on 48 GB GPUs (currently requires TP=1):
vllm serve Qwen/Qwen3.8-27B \
  --hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}' \
  --dtype bfloat16 \
  --max-model-len 81920
```

Docker:

```bash
docker build -f docker/vllm_looped/Dockerfile -t looped-qwen38-vllm .
docker run --gpus all --ipc=host -p 8000:8000 \
  -v "$HOME/.cache/huggingface:/workspace/.cache/huggingface" \
  looped-qwen38-vllm
```

### Option C: Build From Source & Run Architectural Tests (No 27B Download Required)

```bash
# Build liblooped_qwen38.dylib from Zig source (auto-fetches mlx-serve-plugin-kit-26.11.4 + Zig 0.17.0)
./plugins/looped_qwen38/build_from_source.sh

# Miniature MLX & PyTorch/vLLM invariant suites (< 50 MB RAM, offline)
python3 tests/test_flash_loop_invariants.py
HF_HUB_OFFLINE=1 python3 tests/test_vllm_flash_plugin.py
```

---

## Official `80k` Uncapped Public Benchmark Scorecard (`v3` / `v3.1` + `LoopCD`)

Evaluated under official `Qwen3.8` sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `max_tokens=80,000`) on EvalScope (`LiveCodeBench v6`, `AIME 2024`, `AIME 2025`, `GPQA Diamond`, `MMLU-Pro`) and greedy `pass@1` on EvalPlus (`HumanEval+`, `MBPP+`, `HumanEvalFix`), alongside unmodified **Base `Inkling-2-Mini` (`3p`)** on `mlx-serve v26.11.4`:

| Public Benchmark | `Qwen3.8-27B` (`T=1`) | Looped Unguided (`T=2` / `T=3`, `ω=0`) | **Looped + `LoopCD-Hidden` / `v3.1` Best** | Base `Inkling-2-Mini` (`3p`) | Token Delta (`T=1 → Looped`) |
|---|---:|---:|---:|---:|---:|
| **LiveCodeBench v6** (`175`, `80k`) | `72.6%` (`31,566` tok) | `73.1%` (`T=2`) / **`78.9%` (`15,117` tok, `T=3`)** | `73.3% →` **`85.0%`** *(`v3.1 T=2`, `n=60` @ `64k`)*;<br>`56.7% →` **`80.0%`** *(`T=3 + LoopCD`, `n=60` @ `24k`)* | **`82.3%`** (`23,205` tok) | **`-52%` to `-58%` tok** (`-35%` vs Ink) |
| **AIME 2024** (`30`, `80k`) | `93.3%` (`20,184` tok) | **`96.7%` (`9,526` tok `T=2` / `11,477` tok `T=3`, `0` caps)** | `83.3% →` **`93.3%` @ `24k`** *(`v3.1 T=2 + LoopCD`, `9,009` tok)* | — | **`-53%` tok** |
| **AIME 2025** (`30`, `80k`) | **`90.0%`** (`19,567` tok)<br>*(`73.3%` @ `24k`)* | `86.7%` (`12,255` tok `v3 T=3`; `9,137` tok `v3.1 T=3`) | `73.3% →` **`90.0%` @ `24k`** *(`v3.1 T=3 + LoopCD`, `9,957` tok)*;<br>`90.0% →` **`93.3%` @ `64k`** *(`v3.1 ckpt_300 T=2`)* | **`96.7%`** (`17,158` tok) | **`-49%` tok** |
| **MMLU-Pro** (`500`, `80k`) | `82.2%` (`4,968` tok) | `80.0%` (`T=2`) / **`83.2%` (`1,580` tok, `T=3`)** | `86.0% →` **`89.3%`** *(`v3 T=3 + LoopCD`, `n=150` @ `24k`, `1,432` tok)* | — | **`-68%` to `-69%` tok** |
| **HumanEvalFix** (`164`, `<think>`) | **`98.8%`** (`2,289` tok) | `93.3%` (`T=2`) / `95.1%` (`254` tok, `T=3`) | **`97.0%` (`159/164`)** *(`v3 T=3 + LoopCD`, `223` tok)*;<br>**`96.3%`** *(`v3 T=2 + LoopCD` & `v3.1 T=4`)* | — | **`-90%` tok** |
| **HumanEval+ (`<think>`)** (`164`, greedy) | `81.7%` (`1,878` tok) | `82.3%` (`T=2`) / **`82.9%` (`640` tok, `T=3`)** | **`82.9%`** (`640` tok) | **`90.2%`** *(med. effort)* | **`-66%` tok** |
| **MBPP+ Direct** (`378`, no-think) | `77.5%` (`108` tok) | **`79.6%` (`93` tok, `T=2`, `+2.1 pp`)** | **`79.6%`** *(`ω=0` on Direct)* | `77.8%` (`395` tok) | **`-14%` vs Base** (`-76%` vs Ink) |
| **HumanEval+ Direct** (`164`, no-think) | `79.9%` (`255` tok) | **`81.7%` (`254` tok, `T=2`, `+1.8 pp`, `0` caps)** | **`81.7%`** *(`ω=0` on Direct)* | **`82.9%`** (`562` tok) | `-0.6%` vs Base (`-55%` vs Ink) |
| **MBPP+ (`<think>`)** (`378`, greedy) | **`83.6%`** (`2,254` tok) | `83.1%` (`810` tok `T=2` / `707` tok `T=3`) | `83.1%` *(ties `24k` Base `83.1%`)* | `81.2%` (`499` tok) | **`-64%` to `-69%` tok** |
| **GPQA Diamond** (`198`, `80k`) | **`86.9%`** (`18,655` tok)<br>*(`80.8%` @ `24k`)* | `80.8%` (`4,740` tok `T=2`) / `82.3%` (`4,940` tok `T=3`) | **Ties `24k` Base `80.8%`** in `3.6×` fewer tok;<br>`Gate-50`: `68% →` **`80%`** *(`T=3 + LoopCD`)* & **`82%`** *(`T=4`)* | `86.6%` *(pub)* (`87.5%` @ `63/72`, `10,409` tok) | **`-73%` tok** |

> **Update (`LoopCD-Hidden` + `v3.1`):** Thanks to [`@beamivalice`](https://github.com/beamivalice) (author of [`sushi`](https://github.com/beamivalice/sushi)) for highlighting Apple's **LoopCD** paper ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)) and adding `LoopCD` support to `mlx-serve` ([`ddalcu/mlx-serve#1348`](https://github.com/ddalcu/mlx-serve/pull/1348)). Adding `LoopCD-Hidden` (`0` extra FLOPs, `0` extra cache) at `T=3` (`ω=0.15, ref="prev"`) lifts `v3.1` **`+3.2 pp` across `314` thinking items (`+15 / -5`)** and is built into both `liblooped_qwen38.dylib` (`mlx-serve`) and `vllm_looped_qwen38` (`vLLM`). See [`docs/V31_AND_LOOPCD_REVIEW.md`](docs/V31_AND_LOOPCD_REVIEW.md).

---

## High-Quality, Low-Memory Apple Silicon: `8-Bit`, `4-Bit`, & `1.76-Bit` Ternary Bonsai

Our `240 MB` `v3.1` recurrent adapter (trained on `BF16`) plugs **zero-shot** into `8-bit`, `4-bit`, and even **Prism's `1.76-bit` Ternary Bonsai 2.5 27B** (`Had.1024`, `9.0 GB` disk) via native `mlx-serve` plugin `v0.3.5` — **cutting KL divergence vs. `8-bit` by `-26%` (`0.217 → 0.160`) instead of compounding quantization drift**.

![Low-Bit Depth Scaling Across 8-Bit, 4-Bit, and 1.76-Bit Bonsai](assets/charts/06_lowbit_depth_scaling_lines.png)

### Complete `18`-Cell Depth × `LoopCD` Scoreboard (Identical M2 Max, `Hard-18` `<think>` Set)

`Hard-18` = `6` Medium/Hard `LiveCodeBench v6` + `6` Hard `HumanEval+` (`<think>`) + `4` Boundary `GPQA Diamond` + `2` `AIME 2025` (calibrated at `44.4%` for `54 GB` `BF16` Non-Looped `T=1`, `55.6%` for `54 GB` `BF16` Looped `T=3+CD`). Peak RAM measured via macOS `ri_lifetime_max_phys_footprint` (captures Metal GPU wired buffers):

| Quant & Mode (`Hard-18` on M2 Max) | Peak Unified RAM | **Score** | `LCB` / `HE+` / `GPQA` / `AIME` | **Mean Tokens** | `1`-Stream `tok/s` | **Time / Q (`1`-Stream)** | **3-Worker Wall** |
|---|---:|---:|---|---:|---:|---:|---:|
| **`8-bit` Non-Looped (`T=1`)** | `32.9 GB` | `44.4%` (`8/18`) | `2/6` · `3/6` · `1/4` · `2/2` | `3,543` | `12.73` | `278.3s` | `40.7m` |
| **`8-bit` Looped `T=2` (`ω=0`)** | `34.0 GB` | `61.1%` (`11/18`) | `4/6` · `4/6` · `1/4` · `2/2` | `2,036` | `10.96` | `185.8s` | `31.6m` |
| **`8-bit` Looped `T=2 + LoopCD` (`ω=0.25`)** | `34.4 GB` | **`61.1%` (`11/18`)** | `4/6` · `4/6` · `1/4` · `2/2` | **`1,911`** *(-46%)* | **`12.86`** | **`148.6s`** *(-47% faster!)* | **`29.5m`** |
| **`8-bit` Looped `T=3 + LoopCD` (`ω=0.15`)** | `35.7 GB` | `55.6%` (`10/18`) | `3/6` · `4/6` · `1/4` · `2/2` | `2,164` *(-39%)* | `12.48` | `173.4s` *(-38%)* | `36.6m` |
| **`8-bit` Looped `T=4` (`ω=0`)** | `35.8 GB` | `61.1%` (`11/18`) | `3/6` · `5/6` · `1/4` · `2/2` | `2,058` | `9.34` | `220.3s` | `43.2m` |
| **`8-bit` Looped `T=4 + LoopCD` (`ω=0.15`)** | `37.0 GB` | **`66.7%` (`12/18`)** | **`4/6` · `5/6` · `1/4` · `2/2`** | `2,175` *(-39%)* | `9.81` | `221.7s` *(-20%)* | `46.0m` |
| **`4-bit` Non-Looped (`T=1`)** | `22.9 GB` *(18.6G no-MTP)* | `38.9%` (`7/18`) | `1/6` · `4/6` · `1/4` · `1/2` | `3,314` | `16.68` | `198.7s` | `47.4m` |
| **`4-bit` Looped `T=2` (`ω=0`)** | `24.1 GB` | `38.9%` (`7/18`) | `2/6` · `3/6` · `0/4` · `2/2` | `2,534` | `15.12` | `167.6s` | `33.7m` |
| **`4-bit` Looped `T=2 + LoopCD` (`ω=0.25`)** | `23.7 GB` | **`50.0%` (`9/18`)** | `2/6` · `4/6` · `1/4` · `2/2` | `2,478` *(-25%)* | `14.89` | `166.4s` *(-16%)* | **`34.1m`** *(-28%)* |
| **`4-bit` Looped `T=3 + LoopCD` (`ω=0.15`)** | **`22.0 GB`** *(20.0G no-MTP)* | **`50.0%` (`9/18`)** | **`3/6` · `3/6` · `1/4` · `2/2`** | **`2,322`** *(-30%)* | **`15.12`** | **`153.6s`** *(-23%)* | `38.4m` *(-19%)* |
| **`4-bit` Looped `T=4` (`ω=0`)** | `25.7 GB` | `38.9%` (`7/18`) | `1/6` · `4/6` · `0/4` · `2/2` | `2,678` | `9.40` | `284.9s` | `51.7m` |
| **`4-bit` Looped `T=4 + LoopCD` (`ω=0.15`)** | `23.8 GB` | **`50.0%` (`9/18`)** | `2/6` · `3/6` · **`2/4`** · `2/2` | `2,808` | `9.75` | `288.0s` | `62.8m` |
| **`Bonsai 1.76-bit` Non-Looped (`T=1`)** | `12.1 GB` *(10.6G no-MTP)* | `44.4%` (`8/18`) | `2/6` · `4/6` · `0/4` · `2/2` | `3,716` | `20.36` | `182.5s` | `50.2m` |
| **`Bonsai 1.76-bit` Looped `T=2` (`ω=0`)** | `12.3 GB` *(11.5G no-MTP)* | `44.4%` (`8/18`) | `3/6` · `3/6` · `0/4` · `2/2` | `3,261` | `11.82` | `275.9s` | `57.4m` |
| **`Bonsai 1.76-bit` Looped `T=2 + LoopCD` (`ω=0.25`)** | **`12.3–17.1 GB`** *(11.5G no-MTP)* | **`50.0%` (`9/18`)** | **`3/6` · `3/6` · `1/4` · `2/2`** | `3,356` | `10.42` | `322.1s` | `61.8m` |
| **`Bonsai 1.76-bit` Looped `T=3 + LoopCD` (`ω=0.15`)** | **`13.7 GB`** *(**11.8G** no-MTP)* | `44.4%` (`8/18`) | **`3/6`** · `2/6` · **`1/4`** · `2/2` | **`2,974`** *(-20%)* | `11.21` | `265.3s` | `68.8m` |
| **`Bonsai 1.76-bit` Looped `T=4` (`ω=0`)** | `18.4 GB` | `27.8%` (`5/18`) | `1/6` · `2/6` · `0/4` · `2/2` | `3,690` | `7.41` | `498.0s` | `101.0m` |
| **`Bonsai 1.76-bit` Looped `T=4 + LoopCD` (`ω=0.15`)** | `17.0 GB` | `38.9%` (`7/18`) | `2/6` · `3/6` · `0/4` · `2/2` | `3,400` | `6.78` | `501.5s` | `100.8m` |

### Key Low-Memory Findings & `24 GB` M4 Pro Mac Mini Validation (`v0.3.5`)
- **Minimal memory beating higher-memory baselines:** **`1.76-bit` Looped Bonsai (`T=2 + LoopCD`, `9/18 = 50.0%`) beats `32.9 GB` `8-bit` Non-Looped (`8/18`), `54 GB` `BF16` Non-Looped (`8/18`), and `22.9 GB` `4-bit` Non-Looped (`7/18`)** while tying `22 GB` `4-bit` Looped!
- **`4-bit` Looped is strictly smarter *and* faster at the same RAM:** **`4-bit` `T=3+CD` / `T=2+CD` jumps `+11.1 pp` (`38.9% → 50.0%`)**, cuts tokens `-25%` to `-30%`, and finishes **`16%–23%` faster per question** (`34.1–38.4m` vs `47.4m`) — beating `32.9 GB` `8-bit` Non-Looped in `11 GB` less RAM and `1.8×` faster single-stream time!
- **`LoopCD-Hidden` is the low-bit multiplier:** On `4-bit`, unguided looping stayed at `38.9%` (`7/18`) across `T=1/2/4`, while `LoopCD` added **`+11.1 pp` (`50.0%`) at every single depth**. Optimal depth scales with precision: **`T=2+CD`** peaks on `1.76-bit` Bonsai (`50.0%`), **`T=2+CD` / `T=3+CD`** win `4-bit` (`50.0%`), and **`T=4+CD`** reaches **`66.7%` (`12/18`, `+22.2 pp`)** on `8-bit` (while `T=2+CD` hits `61.1%` in just `148.6s/q` / `29.5m`).
- **Real `24 GB` M4 Pro Mac mini (`v3.1.2` / plugin `0.3.5`):** With Chrome and desktop apps open (`17.6 GB` free), `4-bit` Looped failed preflight (`18.0 GB` needed), whereas **Looped Bonsai `0.3.5` loaded at `12.5 GB` Peak RAM (`11.5 GB` free!) with `32k` context + `71.8%–79.3%` MTP acceptance (`1.06` tok/round, `+41%` faster decode)**, ran **`6` simultaneous `16k` streams at `18.35 tok/s` aggregate in `12.1 GB` RAM (`--no-mtp --kv-quant 8`)**, and scored **`63.3%` (`19/30`) on official `AIME 2025`** (`19/19 = 100%` on every problem under the `14.3k` cap!).

![1.76-Bit Looped Bonsai Beats 8-Bit and BF16 Non-Looped](assets/charts/twitter/x_07_bonsai_low_memory_hero.png)

---

## Twice the Core Depth — Half the Surface Tokens

![Token Compression and MTP Speed Parity](assets/charts/02_speed_and_latency_breakthrough.png)

1. **52%–71% Reasoning Token Compression:** Looping middle layers `24..39` (`16` hybrid GatedDeltaNet + Gated Attention blocks) via a `240 MB` (`0.23%` / `62.85M`-parameter) gated workspace adapter shifts iterative refinement into 5120-d latent representations, cutting visible Chain-of-Thought tokens by more than half.
2. **Calibrated BF16 MTP Speculative Decoding:** Calibrating Qwen3.8's native 1-layer BF16 Multi-Token Prediction (`MTP`) head (`model-mtp.safetensors`) achieves **`3.57` accepted draft tokens/round (`4.57` tok/step)** — delivering **`36.7 tok/s`** single-stream at `T=2` vs. **`37.1 tok/s`** at `T=1` on Apple M5 Max (`99%` per-token throughput parity).

![Selective T=3 Depth Scaling & v3.1 Recovery](assets/charts/03_depth_scaling_and_efficiency.png)

![Architecture and Zero-Fork Serving Plugins](assets/charts/04_architecture_and_training_card.png)

---

## To Explore Next (Open Optimizations & Research Directions)

Full implementation recipes and architectural notes live in **[`docs/TO_EXPLORE.md`](docs/TO_EXPLORE.md)** — PRs and benchmarks welcome:

1. **Loop-Aware Mixed-Precision (`4/6/8-bit` Cliff & Core Protection) + Offline `G1–G3` Gauge Folding (`24–32 GB` Macs):** In `LoopedQwen38`, core layers `L24..39` run `3×` per token so 4-bit PTQ error compounds across passes, while `L0`, `L23` (anchor seam), and `L63` (MTP seam) sit on high-sensitivity boundaries. Both `liblooped_qwen38.dylib` and `mlx-lm` *already* resolve `bits`/`group_size` per tensor dynamically — so an offline script keeping `L0/L23/L63/lm_head` in `8-bit`, core `L24..39` in `6-bit`, and remaining layers in `4-bit` (`~17.2 GB` / `~4.65 bpw`), paired with offline `RMSNorm ↔ Linear` (`G1–G2`) and `RoPE q ↔ k` (`G3`) gauge folding + LoRA conjugation, can be tested in ~15 minutes with zero engine or plugin changes.
2. **CUDA-Graph `LoopedQwen3_5MTP` Speculator in `vllm_looped_qwen38`:** Wiring our calibrated `model-mtp.safetensors` (`pre_norm` `L63` hidden state) into `vLLM`'s `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` (with `num_speculative_tokens_per_batch_size` auto-disabling above `BS=8`) for **`2×+` faster single-user (`BS=1..4`) CUDA `tok/s`**.
3. **Adaptive Per-Token / Per-Chunk Depth (`T=2` vs. `T=3 + LoopCD`):** Using latent step norms (`||m_1 - m_0|| / ||m_1||`) to exit boilerplate tokens early while keeping `T=3 + LoopCD` on hard reasoning steps.
4. **Training `Looped Qwen3.8-Flash-Next` (`qwen4_exp` 125B-A6B MoE):** Full MLX + `vLLM` loop infrastructure is already merged and unit-tested ([`docs/QWEN38_FLASH_LOOP_DESIGN.md`](docs/QWEN38_FLASH_LOOP_DESIGN.md)) and ready for Stage 1/2 training runs.

---

## Repository Map

- [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md), [`docs/TO_EXPLORE.md`](docs/TO_EXPLORE.md), & [`CHANGELOG.md`](CHANGELOG.md) — Plain-English AI User Guide, open optimization roadmap, and release changelog
- [`install_mac.sh`](install_mac.sh) & [`scripts/build_mac_dmg.sh`](scripts/build_mac_dmg.sh) — One-command Apple Silicon installer (`mlx-serve` & `--python` modes) and `.dmg` builder
- [`install_cuda.sh`](install_cuda.sh) & [`docker/vllm_looped/Dockerfile`](docker/vllm_looped/Dockerfile) — One-command NVIDIA CUDA (`vLLM`) installer and Docker image
- [`plugins/looped_qwen38/`](plugins/looped_qwen38/README.md) — Standalone zero-fork `mlx-serve v26.11.4+` Zig plugin (`liblooped_qwen38.dylib` `v0.3.5` with `LoopCD-Hidden`, `BF16 MTP`, and native `1.76-bit` Bonsai Hadamard support)
- [`vllm_looped_qwen38/`](vllm_looped_qwen38/README.md) — Standalone zero-fork `vLLM` Python plugin (`vllm.general_plugins`) for `Qwen3.8-27B` and `Qwen3.8-Flash-Next`
- [`scripts/export_mlx_serve_pack.py`](scripts/export_mlx_serve_pack.py) & [`scripts/run_mlx.py`](scripts/run_mlx.py) — Zero-copy `mlx-serve` pack exporter and pure-Python `mlx-lm` runner
- [`looped_qwen38.py`](looped_qwen38.py), [`looped_qwen38_flash.py`](looped_qwen38_flash.py), & [`speculative.py`](speculative.py) — MLX `gated_workspace` wrappers (`Qwen3.8-27B` & `Qwen3.8-Flash-Next`), log-space WY GatedDeltaNet chunk scan, and MTP/DFlash2 speculative decoding
- [`train_loop.py`](train_loop.py), [`scripts/train_flash_loop.py`](scripts/train_flash_loop.py), & [`train_drafter.py`](train_drafter.py) — Stage 1 SFT, Stage 2 RLVR, and BF16 MTP drafter training
- [`runs/v3_bugopt/V3_SCORECARD.md`](runs/v3_bugopt/V3_SCORECARD.md) & [`docs/V31_AND_LOOPCD_REVIEW.md`](docs/V31_AND_LOOPCD_REVIEW.md) — Complete `80k` benchmark scorecard and `v3.1 + LoopCD` ablations
