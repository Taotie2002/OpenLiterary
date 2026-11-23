"""Round 163: local SOCKS dependency errors must not demote a healthy role."""
from __future__ import annotations

import types

import pytest
import requests


def _mk_adapter(api_base: str = "https://token.ai-hf.cn/v1"):
    from src.utils.llm_adapter import OpenAICompatibleAdapter

    adapter = OpenAICompatibleAdapter(
        api_base=api_base,
        api_key="test-key",
        max_retries=3,
        retry_delay=0.01,
    )
    adapter.min_request_interval = 0.0
    OpenAICompatibleAdapter._rate_limiters[adapter._get_limiter_key(api_base)]["interval"] = 0.0
    return adapter


class _StubClient:
    def __init__(self, *, exc=None, out="ok"):
        self.exc = exc
        self.out = out
        self.calls = []

    def generate(self, prompt, model_name, max_tokens=2048, temperature=0.3, **kwargs):
        self.calls.append({"model_name": model_name, "kwargs": dict(kwargs)})
        if self.exc is not None:
            raise self.exc
        return self.out

    def get_cumulative_usage(self):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": len(self.calls)}

    def unload_model(self):
        pass


def test_missing_pysocks_is_not_classified_as_upstream_outage():
    from src.utils.llm_adapter import _is_upstream_unavailable_error

    exc = requests.exceptions.InvalidSchema("Missing dependencies for SOCKS support.")
    assert _is_upstream_unavailable_error(exc) is False


def test_socks_dependency_error_fails_fast_without_retry(monkeypatch):
    from src.utils.llm_adapter import UpstreamUnavailableError

    monkeypatch.setenv("SAGATRANS_USAGE_LEDGER", "0")
    adapter = _mk_adapter()
    calls = {"n": 0}

    def _post(*args, **kwargs):
        calls["n"] += 1
        raise requests.exceptions.InvalidSchema("Missing dependencies for SOCKS support.")

    adapter._requests = types.SimpleNamespace(post=_post)

    with pytest.raises(RuntimeError) as excinfo:
        adapter.generate("prompt", model_name="Qwen3.8-Flash-Next-SS")

    assert not isinstance(excinfo.value, UpstreamUnavailableError)
    assert calls["n"] == 1, "本地依赖错误不应重试三次"
    message = str(excinfo.value)
    assert "PySocks" in message
    assert "非上游故障" in message


def test_fallback_role_not_demoted_for_local_transport_error():
    from src.utils.llm_adapter import FallbackRoleAdapter

    primary = _StubClient(exc=RuntimeError("本地 HTTP 传输配置错误：缺少 PySocks"))
    fallback = _StubClient(out="不应被调用")
    adapter = FallbackRoleAdapter(
        primary=primary,
        fallback=fallback,
        fallback_model_name="Deepseek-V4.1-Flash-1017-SS",
        primary_model_name="Qwen3.8-Flash-Next-SS",
        fallback_role="secondary",
    )

    with pytest.raises(RuntimeError, match="缺少 PySocks"):
        adapter.generate("prompt", model_name="Qwen3.8-Flash-Next-SS")

    assert adapter.degraded is False
    assert fallback.calls == []


def test_preflight_documents_socks_dependency():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    script = (root / "scripts" / "translate_book.sh").read_text(encoding="utf-8")
    core = (root / "requirements-core.txt").read_text(encoding="utf-8")
    assert "import socks" in script
    assert "PySocks>=1.7.1" in core
