"""hy4x (per-request T, part 2): one compiled forward unit per T.
vLLM traces each `@support_torch_compile` unit exactly once and drops all dynamo guards, so a Python-level T can never vary
inside a compiled unit. This patch turns `LoopedQwen3_5Model` into an UNCOMPILED dispatcher (per-request mode only) over
`_LoopedForwardT` units — thin modules that share the owner's layers and each run the looped forward with a constant T.
Idempotent. Run on VM105 against the editable install after patch_looped_pert.py.  usage: python3 patch_looped_pert2.py [--check]"""
import io, os, sys

MODEL = os.path.expanduser("~/loopedqwen-src/loopedqwen-main/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py")
check_only = "--check" in sys.argv
s = io.open(MODEL, encoding="utf-8").read()
ok = True

def rep(old, new, label):
    global s, ok
    if new in s:
        print("[%s] already patched" % label); return
    n = s.count(old)
    if n != 1:
        print("[%s] ABORT: anchor count %d" % (label, n)); ok = False; return
    s = s.replace(old, new, 1); print("[%s] patched" % label)

# 0) module-level import of the runtime (needed by the decorator's enable_if)
rep("from .loop_guards import (\n",
    "from . import runtime_t as _rt0\nfrom .loop_guards import (\n", "import")

# 1) decorator: outer model is compiled only when the per-request feature is off; + the per-T unit class
OLD_DEC = ('@support_torch_compile(\n'
           '    dynamic_arg_dims={\n'
           '        "input_ids": 0,\n'
           '        "positions": -1,\n'
           '        "intermediate_tensors": 0,\n'
           '        "inputs_embeds": 0,\n'
           '    }\n'
           ')\n'
           'class LoopedQwen3_5Model(Qwen3_5Model):\n')
NEW_DEC = ('@support_torch_compile(\n'
           '    dynamic_arg_dims={\n'
           '        "input_ids": 0,\n'
           '        "positions": -1,\n'
           '        "intermediate_tensors": 0,\n'
           '        "inputs_embeds": 0,\n'
           '    },\n'
           '    # hy4x: with per-request T the outer model is a plain-Python dispatcher over the compiled _LoopedForwardT units\n'
           '    enable_if=lambda vc: not _rt0.per_request_enabled(),\n'
           ')\n'
           'class LoopedQwen3_5Model(Qwen3_5Model):\n')
rep(OLD_DEC, NEW_DEC, "decorator")

UNIT = ('@support_torch_compile(\n'
        '    dynamic_arg_dims={\n'
        '        "input_ids": 0,\n'
        '        "positions": -1,\n'
        '        "intermediate_tensors": 0,\n'
        '        "inputs_embeds": 0,\n'
        '    }\n'
        ')\n'
        'class _LoopedForwardT(nn.Module):\n'
        '    """hy4x: the looped forward with a CONSTANT number of passes, as its own compiled unit. Holds no parameters:\n'
        '    the owner\'s layers are referenced without registering them as submodules (so weight loading is unchanged)."""\n'
        '\n'
        '    def __init__(self, *, owner: "LoopedQwen3_5Model", k: int) -> None:\n'
        '        super().__init__()\n'
        '        object.__setattr__(self, "_owner", owner)\n'
        '        object.__setattr__(self, "_k", int(k))\n'
        '\n'
        '    def forward(\n'
        '        self,\n'
        '        input_ids: torch.Tensor | None,\n'
        '        positions: torch.Tensor,\n'
        '        intermediate_tensors: IntermediateTensors | None = None,\n'
        '        inputs_embeds: torch.Tensor | None = None,\n'
        '    ) -> torch.Tensor | IntermediateTensors:\n'
        '        return self._owner._forward_T(self._k, input_ids, positions, intermediate_tensors, inputs_embeds)\n'
        '\n'
        '\n')
if "class _LoopedForwardT(nn.Module):" in s:
    print("[unit class] already present")
else:
    s = s.replace(NEW_DEC, UNIT + NEW_DEC, 1); print("[unit class] added")

# 2) forward -> dispatcher + _forward_T
OLD_FWD = ('    def forward(\n'
           '        self,\n'
           '        input_ids: torch.Tensor | None,\n'
           '        positions: torch.Tensor,\n'
           '        intermediate_tensors: IntermediateTensors | None = None,\n'
           '        inputs_embeds: torch.Tensor | None = None,\n'
           '        thinking_mask: Optional[torch.Tensor] = None,\n'
           '        cu_seqlens: Optional[torch.Tensor] = None,\n'
           '        query_start_loc: Optional[torch.Tensor] = None,\n'
           '    ) -> torch.Tensor | IntermediateTensors:\n'
           '        # hy4x: per-request pass count — T of this step (<= allocated passes); equals the configured T when the feature is off\n'
           '        from . import runtime_t as _rt\n'
           '        T = _rt.get_step_passes(self.loop_cfg.num_passes)\n'
           '        if T <= 1:\n'
           '            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)\n')
NEW_FWD = ('    def forward(\n'
           '        self,\n'
           '        input_ids: torch.Tensor | None,\n'
           '        positions: torch.Tensor,\n'
           '        intermediate_tensors: IntermediateTensors | None = None,\n'
           '        inputs_embeds: torch.Tensor | None = None,\n'
           '    ) -> torch.Tensor | IntermediateTensors:\n'
           '        # hy4x: per-request pass count. With the feature on, dispatch to the compiled unit of this step\'s T\n'
           '        # (1 <= T <= allocated passes); with it off, T is the configured value and this method is the compiled unit.\n'
           '        T = _rt0.get_step_passes(self.loop_cfg.num_passes)\n'
           '        if _rt0.per_request_enabled():\n'
           '            return self._pert_fwd[T - 1](input_ids, positions, intermediate_tensors, inputs_embeds)\n'
           '        return self._forward_T(T, input_ids, positions, intermediate_tensors, inputs_embeds)\n'
           '\n'
           '    def _forward_T(\n'
           '        self,\n'
           '        T: int,\n'
           '        input_ids: torch.Tensor | None,\n'
           '        positions: torch.Tensor,\n'
           '        intermediate_tensors: IntermediateTensors | None = None,\n'
           '        inputs_embeds: torch.Tensor | None = None,\n'
           '        thinking_mask: Optional[torch.Tensor] = None,\n'
           '        cu_seqlens: Optional[torch.Tensor] = None,\n'
           '        query_start_loc: Optional[torch.Tensor] = None,\n'
           '    ) -> torch.Tensor | IntermediateTensors:\n'
           '        if T <= 1:\n'
           '            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)\n')
rep(OLD_FWD, NEW_FWD, "forward")

# 3) build the units in __init__ (per-request mode only)
OLD_INIT = ('        from . import per_request_t as _prt\n'
            '        _prt.install()\n')
NEW_INIT = ('        from . import per_request_t as _prt\n'
            '        _prt.install()\n'
            '        if _rt0.per_request_enabled():\n'
            '            # one compiled forward unit per T = 1..num_passes (no parameters of their own)\n'
            '            self._pert_fwd = nn.ModuleList([_LoopedForwardT(owner=self, k=k) for k in range(1, T + 1)])\n')
rep(OLD_INIT, NEW_INIT, "init")

if not check_only and ok:
    io.open(MODEL, "w", encoding="utf-8", newline="\n").write(s)
print("RESULT:", "OK" if ok else "FAILED", "(check only)" if check_only else "")
sys.exit(0 if ok else 1)
