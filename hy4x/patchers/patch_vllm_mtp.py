"""hy4x: let the Qwen3.5 MTP draft model load a quantized embed_tokens (same fix as the INT6-Flat model's vllm-patch/).
Idempotent; run on VM105 with any python. usage: python3 patch_vllm_mtp.py [--check]"""
import io, os, shutil, sys

P = os.path.expanduser("~/vllm-lp/lib/python3.12/site-packages/vllm/models/qwen3_5/nvidia/mtp.py")
BK = os.path.expanduser("~/backup/looped-pert-20261201/vllm/nvidia/mtp.py")
check_only = "--check" in sys.argv
s = io.open(P, encoding="utf-8").read()
old = ("        self.embed_tokens = VocabParallelEmbedding(\n"
       "            self.vocab_size,\n"
       "            config.hidden_size,\n"
       "        )\n")
new = ("        self.embed_tokens = VocabParallelEmbedding(\n"
       "            self.vocab_size,\n"
       "            config.hidden_size,\n"
       "            quant_config=quant_config,  # hy4x: quantized embed_tokens (INT6-Flat ckpt ships weight_packed)\n"
       "            prefix=maybe_prefix(prefix, \"embed_tokens\"),\n"
       "        )\n")
if new in s:
    print("already patched"); sys.exit(0)
if s.count(old) != 1 or "maybe_prefix" not in s:
    print("ABORT: anchor count", s.count(old), "maybe_prefix imported:", "maybe_prefix" in s); sys.exit(1)
if check_only:
    print("check OK (not applied)"); sys.exit(0)
os.makedirs(os.path.dirname(BK), exist_ok=True)
if not os.path.exists(BK):
    shutil.copy2(P, BK); print("backup ->", BK)
io.open(P, "w", encoding="utf-8", newline="\n").write(s.replace(old, new, 1))
print("patched", P)
