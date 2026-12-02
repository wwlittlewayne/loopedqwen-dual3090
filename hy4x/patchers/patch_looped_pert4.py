"""hy4x (per-request T, part 4): per-unit owner attribute names so that the compiled pieces of different T units never share
a vLLM compile-cache key (identical structure + identical parameter paths, but different runtime arity -> IndexError).
Idempotent; run after patch_looped_pert3.py.  usage: python3 patch_looped_pert4.py [--check]"""
import io, os, re, sys

MODEL = os.path.expanduser("~/loopedqwen-src/loopedqwen-main/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py")
check_only = "--check" in sys.argv
s = io.open(MODEL, encoding="utf-8").read()

pat = re.compile(r'return self\._owner\._forward_T\((\d+), input_ids, positions, intermediate_tensors, inputs_embeds\)')
n_methods = len(pat.findall(s))
if n_methods == 0 and 'getattr(self, "_owner%d" % int(k))' in s:
    print("already patched"); sys.exit(0)
if n_methods != 8:
    print("ABORT: expected 8 per-k methods, found", n_methods); sys.exit(1)

OLD_INIT = '        object.__setattr__(self, "_owner", owner)\n'
NEW_INIT = ('        object.__setattr__(self, "_owner", owner)\n'
            '        # hy4x: per-T attribute name -> distinct parameter paths -> distinct compile-cache keys per T\n'
            '        object.__setattr__(self, "_owner%d" % int(k), owner)\n')
if OLD_INIT not in s:
    print("ABORT: init anchor missing"); sys.exit(1)
if check_only:
    print("check OK (not applied)"); sys.exit(0)
s = pat.sub(lambda m: 'return getattr(self, "_owner%s")._forward_T(%s, input_ids, positions, intermediate_tensors, inputs_embeds)' % (m.group(1), m.group(1)), s)
s = s.replace(OLD_INIT, NEW_INIT, 1)
io.open(MODEL, "w", encoding="utf-8", newline="\n").write(s)
print("patched: %d methods + init" % n_methods)
