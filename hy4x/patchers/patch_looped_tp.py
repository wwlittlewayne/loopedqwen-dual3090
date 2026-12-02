"""hy4x: tensor-parallel support for the vllm-looped-qwen38 plugin.

Applies exact-string edits (with asserts) to the plugin sources given on the command line:
    python patch_looped_tp.py <plugin_pkg_dir>
Changes:
  layers.py
    * SlicedLoRALinear.shard_slices_for_tp(): full-dimension LoRA slice ranges -> this rank's shard
      (column-parallel targets: cut b_t to the local output rows; row-parallel targets: cut a_t to the
      local input rows), positions are mapped through the stacked section layout (base.output_sizes).
    * SlicedLoRALinear.forward(): for row-parallel targets under TP the per-rank partial delta is
      all-reduced before being added (the base layer's own all-reduce happens before the delta).
  modeling_looped_qwen3_5.py
    * the tensor_parallel_size == 1 restriction is removed (pipeline parallel is still unsupported)
    * _plan_layer_loras._stage() maps the slices onto the local shard before attaching / updating.
Idempotent: re-running on a patched tree is a no-op.
"""
import io
import sys

d = sys.argv[1].rstrip("/\\") + "/"

SHARD_FN = '''
    @staticmethod
    def shard_slices_for_tp(
        base: nn.Module,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
    ) -> List[Tuple[int, int, torch.Tensor, torch.Tensor]]:
        """hy4x: map full-dimension slice ranges onto this rank's shard of a tensor-parallel vLLM linear.

        Column-parallel targets (``QKVParallelLinear`` / ``MergedColumnParallelLinear``) split every
        output section evenly over TP and concatenate the rank's sections, so a full-dim position p
        inside section k maps to local ``sum_{i<k} size_i/tp + (p - offset_k)/tp``; only ``b_t``
        (``[rank, width]``) is cut. Row-parallel targets (``RowParallelLinear``) split the contraction
        dim: rank r sees ``x[..., r*per:(r+1)*per]``, so ``a_t`` (``[in, rank]``) is cut to the local
        input rows and the per-rank partial deltas add up in the all-reduce ``forward`` applies.
        """
        tp = int(getattr(base, "tp_size", 1) or 1)
        if tp <= 1:
            return list(slices)
        tp_rank = int(getattr(base, "tp_rank", 0))
        from vllm.model_executor.layers.linear import RowParallelLinear

        if isinstance(base, RowParallelLinear):
            per = int(base.input_size_per_partition)
            a0 = tp_rank * per
            return [(int(s), int(e), a_t[a0:a0 + per, :], b_t) for s, e, a_t, b_t in slices]

        sizes = [int(x) for x in getattr(base, "output_sizes", [])]
        if not sizes:
            raise ValueError(f"Cannot map LoRA slices onto {type(base).__name__}: no output_sizes")

        out = []
        for s, e, a_t, b_t in slices:
            s, e = int(s), int(e)
            # Per section: overlap of [s, e) with the section, intersected with this rank's shard of it.
            # A slice spanning several sections yields several pieces that are NOT contiguous in the full
            # tensor (other ranks' shards lie in between), so cut each piece and concatenate.
            pieces: List[torch.Tensor] = []
            lstart = None
            off_full = off_local = 0
            for sz in sizes:
                if sz % tp:
                    raise ValueError(f"Section size {sz} not divisible by tp={tp}")
                loc = sz // tp
                o_s, o_e = max(s, off_full), min(e, off_full + sz)
                if o_e > o_s:
                    g_s = max(o_s, off_full + tp_rank * loc)
                    g_e = min(o_e, off_full + (tp_rank + 1) * loc)
                    for pos in (o_s, o_e, g_s, g_e):
                        if (pos - off_full) % tp:
                            raise ValueError(
                                f"LoRA slice bound {pos} is not TP-aligned (section {off_full}+{sz}, tp={tp})"
                            )
                    if lstart is None:
                        lstart = off_local + (o_s - off_full) // tp
                    if g_e > g_s:
                        pieces.append(b_t[:, g_s - s:g_e - s])
                off_full += sz
                off_local += loc
            if lstart is None or not pieces:
                raise ValueError(f"LoRA slice ({s}, {e}) has no overlap with rank {tp_rank}'s shard")
            out.append((lstart, lstart + sum(p.shape[1] for p in pieces), a_t, torch.cat(pieces, dim=1)))
        return out

    def _maybe_all_reduce(self, delta: torch.Tensor) -> torch.Tensor:
        """hy4x: sum the per-rank partial LoRA deltas of a row-parallel target (TP only)."""
        if not getattr(self, "_needs_reduce", False):
            return delta
        from vllm.distributed import get_tp_group

        return get_tp_group().all_reduce(delta)

    @torch.no_grad()
    def zero_slices_(self) -> None:
'''


def patch_layers(p):
    s = io.open(p, encoding="utf-8").read()
    if "shard_slices_for_tp" in s:
        print("layers.py: already patched"); return
    anchor = "    @torch.no_grad()\n    def zero_slices_(self) -> None:\n"
    assert s.count(anchor) == 1, "zero_slices_ anchor"
    s = s.replace(anchor, SHARD_FN.lstrip("\n"), 1)

    # remember the TP / row-parallel state in __init__
    old = "        self.base = base\n        self.fp32_eval = fp32_eval\n"
    assert s.count(old) == 1, "__init__ anchor"
    new = old + (
        "        # hy4x: row-parallel targets under TP add a per-rank partial delta that must be summed\n"
        "        from vllm.model_executor.layers.linear import RowParallelLinear\n"
        "\n"
        "        self._needs_reduce = bool(\n"
        "            isinstance(base, RowParallelLinear)\n"
        "            and int(getattr(base, \"tp_size\", 1) or 1) > 1\n"
        "            and getattr(base, \"reduce_results\", True)\n"
        "        )\n"
    )
    s = s.replace(old, new, 1)

    old1 = "                delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)\n            out = out + delta\n"
    assert s.count(old1) == 1, "fast-path anchor"
    s = s.replace(old1, "                delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)\n            delta = self._maybe_all_reduce(delta)\n            out = out + delta\n", 1)
    old2 = "                delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)\n            out[..., start:end] = out[..., start:end] + delta\n"
    assert s.count(old2) == 1, "sliced-path anchor"
    s = s.replace(old2, "                delta = (x @ a_t.to(x.dtype)) @ b_t.to(x.dtype)\n            delta = self._maybe_all_reduce(delta)\n            out[..., start:end] = out[..., start:end] + delta\n", 1)
    io.open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("layers.py: patched")


def patch_modeling(p):
    s = io.open(p, encoding="utf-8").read()
    if "hy4x: tensor parallel" in s:
        print("modeling: already patched"); return
    old = (
        "        if get_tensor_model_parallel_world_size() != 1:\n"
        "            raise ValueError(\"LoopedQwen3_5Model currently requires tensor_parallel_size == 1\")\n"
    )
    assert s.count(old) == 1, "TP check anchor"
    s = s.replace(old, "        # hy4x: tensor parallel is supported (LoRA slices are mapped onto the local shard in _stage)\n", 1)
    old = (
        "    def _stage(owner: nn.Module, attr: str, slices) -> None:\n"
        "        mod = getattr(owner, attr)\n"
    )
    assert s.count(old) == 1, "_stage anchor"
    s = s.replace(old, old + "        slices = SlicedLoRALinear.shard_slices_for_tp(mod, slices)\n", 1)
    io.open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("modeling_looped_qwen3_5.py: patched")


patch_layers(d + "layers.py")
patch_modeling(d + "modeling_looped_qwen3_5.py")
