# Open Directions & Optimizations to Explore

This document captures concrete, high-ROI engineering and research experiments ready to test on top of **Looped Qwen3.8-27B** (`v3.1 + LoopCD`) — along with exact implementation notes and architectural gotchas so contributors can prototype them quickly.

---

## 1. Loop-Aware Mixed-Precision ("Cliff + Core Protection") & Offline Gauge Folding (`24–32 GB` Macs)

**Goal:** Close nearly all of the `4-bit → 8-bit` coding/math accuracy gap on `24–32 GB` Apple Silicon Macs for only **`+1.5–2.0 GB`** (`~4.6 bpw` total vs. `15.2 GB` uniform 4-bit), with **zero engine forks, zero Zig plugin recompilation, and zero adapter retraining**.

### Part A — Loop-Aware `4 / 6 / 8-bit` Allocation (~30-line script, ~10 min to build)
In a looped model, PTQ quantization noise is **not** uniform across layers:
- **Recurrent core (`L24..39`, 16 layers):** Executed **`T = 3` times per token**, so 4-bit rounding errors compound across passes (`1 + ρ + ρ²`).
- **Boundary / seam cliffs (`L0`, `L23`, `L63`, `lm_head`):** `L0` absorbs the embedding residual cliff, `L23` produces the frozen `WorkspaceEntry` anchor `a` reused on every pass, and `L63` feeds both `lm_head` and the pre-norm BF16 MTP drafter.

**Drop-in compatibility:** `Reader.solveQuant` in [`plugins/looped_qwen38/plugin.zig`](../plugins/looped_qwen38/plugin.zig) and `mlx-lm` **already** infer `bits` (`4`, `6`, or `8`) and `group_size` dynamically per tensor from `(weight.shape[-1] * 32) / in_dim` and `in_dim / scales.shape[-1]`. Keeping whole layers uniform (`4-bit`, `6-bit`, or `8-bit` at `group_size=64`) also preserves `joinRows` fused `qkv` and `gate_up` kernels in `mlx-serve`:

| Layer Group | Count | Executed per Token | Precision (`gs=64`) | Approx. Footprint |
|---|---:|---:|---|---:|
| Entry/Anchor/Exit Cliffs (`L0`, `L23`, `L63`, `lm_head`) | `3` layers + head | `1×` | **`8-bit` affine** | `~2.1 GB` |
| Recurrent Core (`L24..39`) | `16` layers | **`3×`** | **`6-bit` affine** | `~5.3 GB` |
| Remaining Prelude & Coda (`L1..22`, `L40..62`) | `45` layers | `1×` | **`4-bit` affine** | `~9.8 GB` |
| **Total Trunk Pack** | `64` layers | — | **`~4.65 bpw` mixed** | **`~17.2 GB`** *(fits 24–32 GB Macs)* |

### Part B — Offline Diagonal Gauge Equilibration (`G1–G3`) + Adapter Conjugation
Inspired by [`Moissanite-Labs/siliqwen`](https://github.com/Moissanite-Labs/siliqwen) (`gauges.py`): before quantizing `BF16 → 4/6-bit`, exact diagonal similarity transforms can balance outlier channels across `RMSNorm ↔ Linear` boundaries with **zero runtime ops**:
- **`G1` (`input_layernorm ↔ in_proj_qkv/a/b/z` or `q/k/v`):** Scale `input_layernorm.weight` by $s^{-1}$ and column-scale downstream projection inputs by $s$. Works across all `48` GatedDeltaNet and `16` Gated Attention layers.
- **`G2` (`post_attention_layernorm ↔ gate_proj, up_proj`):** Scale `post_attention_layernorm.weight` by $s^{-1}$ and column-scale `gate_proj` / `up_proj` by $s$.
- **`G3` (`RoPE q_norm ↔ k_norm` 2D rotation-pair balancing):** Apply matching scalar factors `(c_p, c_p)` across each 2D RoPE frequency pair `(k, k + d_rot/2)` on `q` and inverse `(1/c_p, 1/c_p)` on `k` (`16` Full Attention layers).
- **LoRA Adapter Conjugation (Zero Retraining):** Whenever a projection wrapped by our `v3.1` LoRA (`L24..39` core + `L40..51` coda) has its input columns scaled by $S = \mathrm{diag}(s)$, multiply the corresponding `lora_a` columns in `ckpt_200.safetensors` by $S$ (`lora_a' = lora_a @ S`) so $(W S + \frac{\alpha}{r} B (A S))(S^{-1} x) \equiv (W + \frac{\alpha}{r} B A) x$ holds identically.
- **Architectural Gotcha — Skip `G4` (`v ↔ o` Walsh-Hadamard) on `Qwen3.8`:** Unlike `Qwen2.5`, `Qwen3.8-27B` uses **Gated Attention**: `o_proj(SDPA(q, k, v) ⊙ sigmoid(gate))`. Because elementwise `⊙ sigmoid(gate)` sits between `SDPA` and `o_proj`, an orthogonal Hadamard matrix $H$ applied to `v_proj` does **not** commute past the sigmoid gate (`(u H) ⊙ σ(g) ≠ (u ⊙ σ(g)) H`). Stick to `G1–G3`!

**Fastest A/B Test Protocol:**
1. Run an offline conversion script over `Qwen/Qwen3.8-27B` (BF16) producing `Looped-Qwen3.8-27B-Mixed468` (with and without `G1–G3` gauge folding).
2. Benchmark on `LiveCodeBench v6` (`n=60` stratified @ `64k`) and `AIME 2025` (`n=30` @ `24k`) against uniform `4-bit` (`ddalcu/Qwen3.8-27B-MLX-Serve-4bit`) and uniform `8-bit`.

---

## 2. CUDA-Graph `LoopedQwen3_5MTP` Speculator for Single-User `vLLM` (`2×+` Low-Batch `tok/s`)

**Goal:** Bring Mac's **`3.57` accepted drafts/round** speculative speedup to single-user (`BS = 1..4`) CUDA deployments (e.g. Cursor / Claude Code pointed at a single L40S or H100).

- Today [`modeling_looped_qwen3_5.py`](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py) strips stock uncalibrated `mtp.*` weights (`"mtp.": None`) and relies on `vLLM` continuous batching (`BS = 32..64`).
- Adding a registered `LoopedQwen3_5MTP` proposer in `vllm_looped_qwen38` that auto-downloads our calibrated `model-mtp.safetensors`, feeds `LoopedQwen3_5Model`'s **pre-norm** `L63` hidden state, and uses `num_speculative_tokens_per_batch_size` (`K=3` for `BS=1..4`, `K=0` for `BS >= 8`) stays 100% inside `vLLM` V1 CUDA Graphs with zero CPU sync overhead.

---

## 3. Per-Token Adaptive Halting (`T=2` on Boilerplate, `T=3 + LoopCD` on Hard Steps)

**Goal:** Save ~`20%–30%` core FLOPs and cache bandwidth during decode without losing `T=3 + LoopCD` reasoning accuracy.

- During generation, syntax/boilerplate tokens (`import`, indentation, closing braces) already converge after Pass 1 (`m_1`), whereas algorithmic branching tokens exhibit large late-pass updates `||m_1 - m_0|| / ||m_1||`.
- Gating Pass 2 (`p = 2`) on the per-token relative step ratio (or learning a lightweight scalar halting head on `m_1`) lets trivial tokens exit early while preserving `T=3 + LoopCD` where extra latent depth flips answers.
- *(Note for hybrid GatedDeltaNet + KV caches:* When skipping Pass 2 on token $t$, Pass-2 KV/GDN state either needs a cheap state-carry/no-op update or token-routing mask so future `T=3` tokens see consistent sequence positions — making sequence-level or chunk-level adaptive depth an especially clean first step.)*

---

## 4. Stage 1 & Stage 2 Training on `Qwen3.8-Flash-Next` (`qwen4_exp` 125B-A6B MoE)

**Goal:** Validate whether looping middle MoE + QSA + 4-stream Hyper-Connection blocks yields the same `-50%+` `<think>` compression on a `6B`-active sparse model (`140+ tok/s` on M5 Max).

- Complete MLX training + MTP/DFlash2 code ([`qwen4_exp_mlx.py`](../qwen4_exp_mlx.py), [`looped_qwen38_flash.py`](../looped_qwen38_flash.py), [`scripts/train_flash_loop.py`](../scripts/train_flash_loop.py)) and zero-fork `vLLM` serving ([`modeling_looped_qwen4_exp.py`](../vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py)) are already implemented and invariant-tested (`tests/test_flash_loop_invariants.py`, `tests/test_vllm_flash_plugin.py`) — see [`docs/QWEN38_FLASH_LOOP_DESIGN.md`](QWEN38_FLASH_LOOP_DESIGN.md).
