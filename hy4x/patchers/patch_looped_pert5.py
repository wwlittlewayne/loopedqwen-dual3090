"""hy4x (per-request T, part 5): folded-adapter profiles per k.
The per-pass adapters are conditioned on (pass index, REMAINING passes): `rem_idx = T - 1 - p`. A 3-pass run therefore needs
its own fold of the adapters (last pass sees rem=0) — running 3 passes out of a 4-pass fold is a different model.
This patch folds the adapters once per k = 1..T_alloc at startup (reusing the plugin's own loader), keeps every folded state,
and swaps them in place (same buffer addresses -> captured CUDA graphs stay valid) whenever the step's T changes.
Also mirrors the fixed-T rule for LoopCD omega (0.15 for T>=3, 0 for T<3).
Idempotent; run after patch_looped_pert4.py.  usage: python3 patch_looped_pert5.py [--check]"""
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

# 1) remember the inner model for the runner patch
rep("            self._pert_fwd = nn.ModuleList([_LoopedForwardT(owner=self, k=k) for k in range(1, T + 1)])\n",
    "            self._pert_fwd = nn.ModuleList([_LoopedForwardT(owner=self, k=k) for k in range(1, T + 1)])\n"
    "            _rt0.INNER_MODEL = self\n", "inner-model-ref")

# 2) profile methods on LoopedQwen3_5Model (inserted before its forward)
METHODS = ('    # ---- hy4x: per-request T — one fold of the adapters per k -------------------------------\n'
           '    _HY4X_BUF_NAMES = ("entry_a_t", "entry_b_t", "gs_eff", "gm_eff", "mix_a_t", "mix_b_t", "g_eff", "dk_eff", "gate")\n'
           '\n'
           '    def _hy4x_adapter_buffers(self) -> dict:\n'
           '        out = {}\n'
           '        for mname, mod in self.named_modules():\n'
           '            for bname, buf in mod.named_buffers(recurse=False):\n'
           '                if bname in self._HY4X_BUF_NAMES or bname.startswith(("a_t_", "b_t_")) or bname == "cd_omega_buf":\n'
           '                    out[mname + "." + bname] = buf\n'
           '        return out\n'
           '\n'
           '    def _hy4x_build_pass_profiles(self) -> None:\n'
           '        """Fold the adapters once per k = 1..T_alloc (the fold depends on the number of REMAINING passes) and keep\n'
           '        every folded state so a step can switch k in place. k = 1 is the plain base model (adapters zeroed)."""\n'
           '        if getattr(self, "_hy4x_profiles", None) is not None:\n'
           '            return\n'
           '        T_alloc = self.loop_cfg.num_passes\n'
           '        ckpt = self.loop_cfg.ckpt_path\n'
           '        omega = float(self.loop_cfg.loop_cd_omega)\n'
           '        prof = {}\n'
           '        for k in range(2, T_alloc + 1):\n'
           '            if k != self.loop_cfg.num_passes:\n'
           '                self.loop_cfg.num_passes = k\n'
           '                self.load_loop_adapters(ckpt_override=ckpt)\n'
           '            # the fixed-T servers use omega only from T >= 3 on\n'
           '            self.cd_omega_buf.fill_(omega if k >= 3 else 0.0)\n'
           '            prof[k] = {n: b.detach().clone() for n, b in self._hy4x_adapter_buffers().items()}\n'
           '        self._zero_all_adapters()\n'
           '        self.cd_omega_buf.zero_()\n'
           '        prof[1] = {n: b.detach().clone() for n, b in self._hy4x_adapter_buffers().items()}\n'
           '        self.loop_cfg.num_passes = T_alloc\n'
           '        self.load_loop_adapters(ckpt_override=ckpt)\n'
           '        self.cd_omega_buf.fill_(omega if T_alloc >= 3 else 0.0)\n'
           '        self._hy4x_profiles = prof\n'
           '        self._hy4x_loaded_k = T_alloc\n'
           '\n'
           '    def _hy4x_apply_profile(self, k: int) -> None:\n'
           '        """Swap the fold of k into the live adapter buffers (in place; CUDA-graph safe)."""\n'
           '        live = self._hy4x_adapter_buffers()\n'
           '        for n, t in self._hy4x_profiles[k].items():\n'
           '            live[n].copy_(t)\n'
           '        self._hy4x_loaded_k = int(k)\n'
           '\n')
rep("    def forward(\n"
    "        self,\n"
    "        input_ids: torch.Tensor | None,\n"
    "        positions: torch.Tensor,\n"
    "        intermediate_tensors: IntermediateTensors | None = None,\n"
    "        inputs_embeds: torch.Tensor | None = None,\n"
    "    ) -> torch.Tensor | IntermediateTensors:\n"
    "        # hy4x: per-request pass count. With the feature on, dispatch to the compiled unit of this step's T\n",
    METHODS +
    "    def forward(\n"
    "        self,\n"
    "        input_ids: torch.Tensor | None,\n"
    "        positions: torch.Tensor,\n"
    "        intermediate_tensors: IntermediateTensors | None = None,\n"
    "        inputs_embeds: torch.Tensor | None = None,\n"
    "    ) -> torch.Tensor | IntermediateTensors:\n"
    "        # hy4x: per-request pass count. With the feature on, dispatch to the compiled unit of this step's T\n", "profile-methods")

# 3) build the profiles right after the initial adapter load
rep("        self.model.load_loop_adapters()\n",
    "        self.model.load_loop_adapters()\n"
    "        if _rt0.per_request_enabled():\n"
    "            self.model._hy4x_build_pass_profiles()\n", "build-profiles-hook")

if not check_only and ok:
    io.open(MODEL, "w", encoding="utf-8", newline="\n").write(s)
print("RESULT:", "OK" if ok else "FAILED", "(check only)" if check_only else "")
sys.exit(0 if ok else 1)
