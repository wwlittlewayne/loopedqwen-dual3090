"""hy4x: model-name aliases for the per-request pass count (`qwen3.8-27b-t3` -> looped_passes=3), for gateways that drop
`vllm_xargs` (new-api rebuilds the upstream request from known fields only). Patches `ChatCompletionRequest.to_sampling_params`
in the API-server process; the server must list the aliases in --served-model-name (the launcher adds them).
Idempotent.  usage: python3 patch_looped_alias.py [--check]"""
import io, os, sys

P = os.path.expanduser("~/loopedqwen-src/loopedqwen-main/vllm_looped_qwen38/vllm_looped_qwen38/__init__.py")
check_only = "--check" in sys.argv
s = io.open(P, encoding="utf-8").read().replace("\r\n", "\n")

ADD = '''

def _install_pass_count_aliases() -> None:
    """hy4x: `<served name>-tK` requests run K passes (`vllm_xargs.looped_passes`), e.g. qwen3.8-27b-t3.

    Gateways such as new-api forward only the standard OpenAI fields, so `vllm_xargs` never reaches us through them;
    the model name always does. Only active with VLLM_LOOPED_PER_REQUEST=1; the alias must also be a served name."""
    import os
    import re

    if os.environ.get("VLLM_LOOPED_PER_REQUEST", "").strip() in ("", "0"):
        return
    try:
        from vllm.entrypoints.openai.chat_completion import protocol as _P
    except Exception:
        return
    if getattr(_P.ChatCompletionRequest.to_sampling_params, "_hy4x_alias", False):
        return
    _orig = _P.ChatCompletionRequest.to_sampling_params
    _pat = re.compile(r"^(?P<base>.+?)-t(?P<k>[1-9])$")

    def to_sampling_params(self, *args, **kwargs):
        sp = _orig(self, *args, **kwargs)
        m = _pat.match(self.model or "")
        if m:
            sp.extra_args = dict(sp.extra_args or {})
            sp.extra_args.setdefault("looped_passes", int(m.group("k")))
        return sp

    to_sampling_params._hy4x_alias = True  # type: ignore[attr-defined]
    _P.ChatCompletionRequest.to_sampling_params = to_sampling_params  # type: ignore[method-assign]
'''
if "_install_pass_count_aliases" in s:
    print("already patched"); sys.exit(0)
# register() is the last function of the module: append the hook call as its final statement
if "def register() -> None:" not in s or not s.rstrip().endswith(")"):
    print("ABORT: unexpected __init__.py layout"); sys.exit(1)
s = s.rstrip("\n") + "\n    _install_pass_count_aliases()\n" + ADD
if not check_only:
    io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("patched" if not check_only else "check OK (not applied)")
