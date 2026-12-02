"""hy4x: switch the Looped plugin to the INT6 base (run on VM105). Idempotent; refuses to guess.
  1) vllm-lp site-packages qwen3_5.py : pass quant_config/prefix to VocabParallelEmbedding
     (the model's own vllm-patch/ — without it a checkpoint with packed embed_tokens cannot load)
  2) plugin modeling_looped_qwen3_5.py : load_loop_adapters() reads embed_tokens.weight.{device,dtype},
     which does not exist for a quantized embedding -> use weight_scale as the fallback
Backups + rollback: ~/backup/looped-int6-20261201/ (bash rollback.sh --check | --yes)
usage: python3 patch_looped_int6.py [--check]"""
import io, os, re, sys

HOME = os.path.expanduser("~")
VLLM_Q = HOME + "/vllm-lp/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_5.py"
MODEL = HOME + "/loopedqwen-src/loopedqwen-main/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen3_5.py"
check_only = "--check" in sys.argv

def rd(p): return io.open(p, encoding="utf-8").read()
def wr(p, s): io.open(p, "w", encoding="utf-8", newline="\n").write(s)

ok = True

# ---- 1) vLLM qwen3_5.py --------------------------------------------------------------------
s = rd(VLLM_Q)
old = ("        self.embed_tokens = VocabParallelEmbedding(\n"
       "            self.vocab_size,\n"
       "            config.hidden_size,\n"
       "        )\n")
new = ("        self.embed_tokens = VocabParallelEmbedding(\n"
       "            self.vocab_size,\n"
       "            config.hidden_size,\n"
       "            quant_config=self.quant_config,  # hy4x: quantized embed_tokens (INT6-Flat ckpt)\n"
       "            prefix=maybe_prefix(prefix, \"embed_tokens\"),\n"
       "        )\n")
if new in s:
    print("[vllm qwen3_5.py] already patched")
else:
    n = s.count(old)
    cls = s.rfind("class Qwen3_5Model(")
    pos = s.find(old)
    has_qc = "self.quant_config" in s[cls:pos] if (cls >= 0 and pos >= 0) else False
    has_mp = "maybe_prefix" in s[:cls]
    print("[vllm qwen3_5.py] anchor count=%d, self.quant_config in Qwen3_5Model.__init__=%s, maybe_prefix imported=%s" % (n, has_qc, has_mp))
    if n == 1 and has_qc and has_mp:
        if not check_only:
            wr(VLLM_Q, s.replace(old, new, 1)); print("[vllm qwen3_5.py] patched")
    else:
        ok = False; print("[vllm qwen3_5.py] ABORT: anchor/context not as expected")

# ---- 2) plugin modeling --------------------------------------------------------------------
s = rd(MODEL)
old = ("        dev = self.embed_tokens.weight.device\n"
       "        dtype = self.embed_tokens.weight.dtype\n")
new = ("        # hy4x: a quantized embedding (compressed-tensors WNA16) has weight_packed/weight_scale instead of weight\n"
       "        emb_param = getattr(self.embed_tokens, \"weight\", None)\n"
       "        if emb_param is None:\n"
       "            emb_param = self.embed_tokens.weight_scale\n"
       "        dev = emb_param.device\n"
       "        dtype = emb_param.dtype\n")
if new in s:
    print("[plugin modeling] already patched")
else:
    n = s.count(old)
    others = [i + 1 for i, l in enumerate(s.replace(old, "").splitlines()) if "embed_tokens.weight" in l]
    print("[plugin modeling] anchor count=%d, other embed_tokens.weight uses at lines %s" % (n, others))
    if n == 1 and others == []:
        if not check_only:
            wr(MODEL, s.replace(old, new, 1)); print("[plugin modeling] patched")
    else:
        ok = False; print("[plugin modeling] ABORT: anchor count or stray uses")

# ---- 3) pre-check: humming kernel for 6-bit WNA16 ------------------------------------------
try:
    import importlib.metadata as m
    print("[humming-kernels] version", m.version("humming-kernels"))
except Exception as e:
    print("[humming-kernels] MISSING (%s) -> 6-bit layers cannot run" % e); ok = False
try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import WNA16_SUPPORTED_TYPES_MAP as M
    print("[WNA16 bits]", sorted(M))
except Exception as e:
    print("[WNA16 bits] import failed:", e); ok = False

print("RESULT:", "OK" if ok else "FAILED", "(check only)" if check_only else "")
sys.exit(0 if ok else 1)
