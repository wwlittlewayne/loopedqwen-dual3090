"""vLLM general plugin registering Looped Qwen3.8-27B architectures."""
from __future__ import annotations


def register() -> None:
    """Register Looped Qwen3.8-27B (`qwen3_5`) and Looped Qwen3.8-Flash-Next
    (`qwen4_exp`) architectures using lazy string imports so parent processes
    never initialize CUDA early.
    """
    import importlib.util
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "LoopedQwen3_5ForCausalLM",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForCausalLM",
    )
    ModelRegistry.register_model(
        "LoopedQwen3_5ForConditionalGeneration",
        "vllm_looped_qwen38.modeling_looped_qwen3_5:LoopedQwen3_5ForConditionalGeneration",
    )
    import sys
    try:
        has_qwen4 = (
            "vllm.model_executor.models.qwen4_exp" in sys.modules
            or importlib.util.find_spec("vllm.model_executor.models.qwen4_exp") is not None
        )
    except (ModuleNotFoundError, ValueError):
        has_qwen4 = "vllm.model_executor.models.qwen4_exp" in sys.modules
    if has_qwen4:
        ModelRegistry.register_model(
            "LoopedQwen4ExpForCausalLM",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForCausalLM",
        )
        ModelRegistry.register_model(
            "LoopedQwen4ExpForConditionalGeneration",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4ExpForConditionalGeneration",
        )
    _install_pass_count_aliases()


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
