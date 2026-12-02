"""hy4x: per-request pass count for the Looped plugin — idempotent source patch (run on VM105 against the editable install).
  1) LoopedQwen3_5Model.forward: T = min(step T, allocated T)  (runtime_t.get_step_passes)
  2) LoopedQwen3_5Model.__init__: install the GPUModelRunner patch when VLLM_LOOPED_PER_REQUEST=1 (per_request_t.install)
Also copies/needs the new modules runtime_t.py and per_request_t.py next to the modeling file.
usage: python3 patch_looped_pert.py [--check]"""
import io, os, sys

PLUG = os.path.expanduser("~/loopedqwen-src/loopedqwen-main/vllm_looped_qwen38/vllm_looped_qwen38")
MODEL = os.path.join(PLUG, "modeling_looped_qwen3_5.py")
check_only = "--check" in sys.argv

def rd(p): return io.open(p, encoding="utf-8").read()
def wr(p, s): io.open(p, "w", encoding="utf-8", newline="\n").write(s)

ok = True
for m in ("runtime_t.py", "per_request_t.py"):
    if not os.path.exists(os.path.join(PLUG, m)):
        print("MISSING", os.path.join(PLUG, m)); ok = False

s = rd(MODEL)

# 1) forward: per-step T
old_fwd = ("        T = self.loop_cfg.num_passes\n"
           "        if T <= 1:\n"
           "            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)\n")
new_fwd = ("        # hy4x: per-request pass count — T of this step (<= allocated passes); equals the configured T when the feature is off\n"
           "        from . import runtime_t as _rt\n"
           "        T = _rt.get_step_passes(self.loop_cfg.num_passes)\n"
           "        if T <= 1:\n"
           "            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)\n")
if new_fwd in s:
    print("[forward] already patched")
elif s.count(old_fwd) == 1:
    if not check_only: s = s.replace(old_fwd, new_fwd, 1); print("[forward] patched")
else:
    ok = False; print("[forward] ABORT: anchor count", s.count(old_fwd))

# 2) __init__: install hook
old_init = ("        self._loop_adapters_loaded = False\n"
            "        self._loras_topology_frozen = False\n")
new_init = ("        # hy4x: per-request pass count (opt-in: VLLM_LOOPED_PER_REQUEST=1) — patches GPUModelRunner in the worker process\n"
            "        from . import per_request_t as _prt\n"
            "        _prt.install()\n"
            "\n") + old_init
if new_init in s:
    print("[init] already patched")
elif s.count(old_init) == 1:
    if not check_only: s = s.replace(old_init, new_init, 1); print("[init] patched")
else:
    ok = False; print("[init] ABORT: anchor count", s.count(old_init))

if not check_only and ok:
    wr(MODEL, s)
print("RESULT:", "OK" if ok else "FAILED", "(check only)" if check_only else "")
sys.exit(0 if ok else 1)
