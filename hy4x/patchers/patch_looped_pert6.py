"""hy4x (per-request T, part 6): separate compile-cache namespace per T unit.
vLLM resolves the backend cache-dir tag as `prefix or model_tag` when the compiled unit is CONSTRUCTED, so building
`_LoopedForwardT(k)` under `set_model_tag(f"pert_T{k}")` gives every T unit its own cache directory. Without this the
structurally identical first pieces of the units share cache keys but differ in runtime arity (IndexError), which forced
`VLLM_DISABLE_COMPILE_CACHE=1` (full recompile on every start).
Idempotent; run after patch_looped_pert5.py.  usage: python3 patch_looped_pert6.py [--check]"""
import io, os, sys

MODEL = os.path.expanduser("~/loopedqwen-src/loopedqwen-main/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py")
check_only = "--check" in sys.argv
s = io.open(MODEL, encoding="utf-8").read()

OLD = ("            self._pert_fwd = nn.ModuleList([_LoopedForwardT(owner=self, k=k) for k in range(1, T + 1)])\n"
       "            _rt0.INNER_MODEL = self\n")
NEW = ("            # each T unit gets its own compile-cache namespace (same-shaped pieces of different units must not share keys)\n"
       "            from vllm.compilation.backends import set_model_tag\n"
       "            self._pert_fwd = nn.ModuleList()\n"
       "            for k in range(1, T + 1):\n"
       "                with set_model_tag(\"pert_T%d\" % k):\n"
       "                    self._pert_fwd.append(_LoopedForwardT(owner=self, k=k))\n"
       "            _rt0.INNER_MODEL = self\n")
if NEW in s:
    print("already patched"); sys.exit(0)
if s.count(OLD) != 1:
    print("ABORT: anchor count", s.count(OLD)); sys.exit(1)
if check_only:
    print("check OK (not applied)"); sys.exit(0)
io.open(MODEL, "w", encoding="utf-8", newline="\n").write(s.replace(OLD, NEW, 1))
print("patched")
