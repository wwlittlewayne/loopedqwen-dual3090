"""hy4x (per-request T, part 3): give every _LoopedForwardT unit its OWN code object.
vLLM drops all dynamo guards (including the guard on `self`), so dynamo's per-code-object cache would serve the first unit's
compiled graph to every other unit -> IndexError inside the AOT runtime wrapper. One method per T fixes it.
Idempotent; run after patch_looped_pert2.py.  usage: python3 patch_looped_pert3.py [--check]"""
import io, os, sys

MODEL = os.path.expanduser("~/loopedqwen-src/loopedqwen-main/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py")
check_only = "--check" in sys.argv
s = io.open(MODEL, encoding="utf-8").read()

OLD = ('    def forward(\n'
       '        self,\n'
       '        input_ids: torch.Tensor | None,\n'
       '        positions: torch.Tensor,\n'
       '        intermediate_tensors: IntermediateTensors | None = None,\n'
       '        inputs_embeds: torch.Tensor | None = None,\n'
       '    ) -> torch.Tensor | IntermediateTensors:\n'
       '        return self._owner._forward_T(self._k, input_ids, positions, intermediate_tensors, inputs_embeds)\n')
SIG = ('        self,\n'
       '        input_ids: torch.Tensor | None,\n'
       '        positions: torch.Tensor,\n'
       '        intermediate_tensors: IntermediateTensors | None = None,\n'
       '        inputs_embeds: torch.Tensor | None = None,\n'
       '    ) -> torch.Tensor | IntermediateTensors:\n')
if "def _fwd_k(" in s:
    print("already patched"); sys.exit(0)
if s.count(OLD) != 1:
    print("ABORT: anchor count", s.count(OLD)); sys.exit(1)
if check_only:
    print("check OK (not applied)"); sys.exit(0)
methods = "".join(
    "    def _fwd_%d(\n%s        return self._owner._forward_T(%d, input_ids, positions, intermediate_tensors, inputs_embeds)\n" % (k, SIG, k)
    for k in range(1, 9))
NEW = ('    # hy4x: one method per T = one code object per T (see module docstring of per_request_t.py)\n'
       + methods +
       '\n'
       '    def forward(\n'
       '        self,\n'
       '        input_ids: torch.Tensor | None,\n'
       '        positions: torch.Tensor,\n'
       '        intermediate_tensors: IntermediateTensors | None = None,\n'
       '        inputs_embeds: torch.Tensor | None = None,\n'
       '    ) -> torch.Tensor | IntermediateTensors:\n'
       '        return self._owner._forward_T(self._k, input_ids, positions, intermediate_tensors, inputs_embeds)\n')
s = s.replace(OLD, NEW, 1)

# bind the per-k method as the instance's forward (so the compile wrapper compiles that code object)
OLD_INIT = ('        object.__setattr__(self, "_k", int(k))\n')
NEW_INIT = ('        object.__setattr__(self, "_k", int(k))\n'
            '        import types as _types\n'
            '        self.forward = _types.MethodType(getattr(type(self), "_fwd_%d" % int(k)), self)\n')
assert s.count(OLD_INIT) == 1, s.count(OLD_INIT)
s = s.replace(OLD_INIT, NEW_INIT, 1)
io.open(MODEL, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
