"""Round 172: fixes from the standalone translator_agent.py audit."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from src.config import config as _config
from src.usage_ledger import read_usage_ledger, usage_scope


ROOT = Path(__file__).resolve().parent.parent


class _StubLLM:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return json.dumps({"references": [], "entities": []})


def test_recall_over_budget_is_not_truncated_or_confirmed(tmp_path, monkeypatch):
    import src.agents.reference_agent as ra

    monkeypatch.setitem(
        _config.pipeline["reference_two_stage"], "max_recall_chars", 80)
    stub = _StubLLM()
    monkeypatch.setattr(ra, "get_llm_client_for_task", lambda task: stub)
    agent = ra.ReferenceAgent.__new__(ra.ReferenceAgent)
    agent.chapter_id = "ch01"
    agent.role = _config.get_task_role("reference_extraction")
    agent.artifact_root = tmp_path / "output"
    recall = {
        "references": [{
            "source_text": "x" * 200,
            "allusion_target": "test",
            "strategy": "LITERAL_TRANSLATION",
            "translated_term": "测试",
            "reason": "budget test",
        }],
        "entities": [],
    }

    assert agent._run_confirm_stage("ch01_chunk001", "source", recall) is None
    assert stub.calls == []
    payload = json.loads(
        (tmp_path / "output" / "ch01" /
         "ch01_chunk001_reference_confirm.json").read_text(encoding="utf-8"))
    assert payload["status"] == "skipped_recall_over_budget"
    assert payload["data"]["references"][0]["source_text"] == "x" * 200
    assert payload["diagnostics"]["skip_reason"] == "recall_json_exceeds_budget"
    assert payload["diagnostics"]["truncated"] is False


def test_api_host_and_ledger_do_not_leak_url_credentials(tmp_path, monkeypatch):
    from src.judges.typesafe_backend import _api_base_host
    from src.utils.llm_adapter import OpenAICompatibleAdapter

    api_base = "https://user:secret@api.example.com/v1"
    assert _api_base_host(api_base) == "api.example.com"
    adapter = OpenAICompatibleAdapter(
        api_base=api_base, api_key="test", max_retries=1,
        retry_delay=0, request_timeout=5,
    )
    assert adapter._get_limiter_key(api_base) == "api.example.com"

    class Response:
        status_code = 200
        text = "ok"

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{"message": {"content": "译文"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                          "total_tokens": 2},
            }

    ledger = tmp_path / "llm_calls.jsonl"
    monkeypatch.setenv("SAGATRANS_USAGE_LEDGER_PATH", str(ledger))
    adapter._requests = SimpleNamespace(post=lambda *args, **kwargs: Response())
    adapter.min_request_interval = 0
    OpenAICompatibleAdapter._rate_limiters[
        adapter._get_limiter_key(api_base)]["interval"] = 0
    with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk001",
                     stage="AUDITING"):
        assert adapter.generate("prompt", "model") == "译文"
    rows, _stats = read_usage_ledger(ledger)
    assert rows[-1]["api_base_host"] == "api.example.com"
    assert rows[-1]["provider"] == "api.example.com"
    assert "secret" not in json.dumps(rows[-1], ensure_ascii=False)


def test_limiter_key_keeps_nondefault_port_without_credentials():
    from src.utils.llm_adapter import OpenAICompatibleAdapter

    adapter = OpenAICompatibleAdapter(
        api_base="http://127.0.0.1:8000/v1", api_key="test",
        max_retries=1, retry_delay=0, request_timeout=5,
    )
    assert adapter._get_limiter_key(
        "http://127.0.0.1:8000/v1") == "127.0.0.1:8000"
    assert adapter._get_limiter_key(
        "https://user:secret@api.example.com:8443/v1"
    ) == "api.example.com:8443"


def test_monolith_import_raises_config_error_instead_of_system_exit(tmp_path):
    probe = r'''
import importlib.util, sys
spec = importlib.util.spec_from_file_location("sagatrans_probe", sys.argv[1])
module = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(module)
except SystemExit:
    print("SYSTEM_EXIT")
    raise
except BaseException as exc:
    print(type(exc).__name__)
    sys.exit(0)
print("IMPORTED")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = ""
    for key in ("SAGATRANS__CONFIG_MODULE", "SAGATRANS__STRICT",
                "SAGATRANS_ALLOW_BUILTIN"):
        env.pop(key, None)
    proc = subprocess.run(
        [sys.executable, "-c", probe, str(ROOT / "src" / "translator_agent.py")],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "ConfigBootstrapError" in proc.stdout


def test_monolith_cli_without_config_still_exits_2(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = ""
    for key in ("SAGATRANS__CONFIG_MODULE", "SAGATRANS__STRICT",
                "SAGATRANS_ALLOW_BUILTIN"):
        env.pop(key, None)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "src" / "translator_agent.py"), "--help"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2
    assert "拒绝用 builtin-mock" in proc.stderr


def test_integrated_snapshot_has_no_uncovered_lazy_src_imports():
    path = ROOT / "scripts" / "build_integrated.py"
    spec = importlib.util.spec_from_file_location("_round172_builder", path)
    builder = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(builder)
    source = (ROOT / "src" / "translator_agent.py").read_text(encoding="utf-8")
    assert builder.find_uncovered_lazy_src_imports(source) == []
    assert builder.find_uncovered_lazy_src_symbols(source) == []


def test_monolith_standalone_exposes_pairwise_drift_and_decision_shims(tmp_path):
    probe = r'''
import importlib.util, sys
spec = importlib.util.spec_from_file_location("sagatrans_probe", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from src.judges.pairwise import arbitrate_answers
from src.drift_audit import audit_chapter, collect_chunk_texts, jev_window_check, summarize_report
from src.decision_target_authority_repair import (
    apply_decision_target_repairs, audit_decision_target_repairs)
from src.config import EFFORT_LEVELS_BY_PROVIDER, effort_provider_of
assert effort_provider_of("deepseek-chat") == "deepseek"
print("SHIMS_OK")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = ""
    env["SAGATRANS_ALLOW_BUILTIN"] = "1"
    for key in ("SAGATRANS__CONFIG_MODULE", "SAGATRANS__STRICT"):
        env.pop(key, None)
    proc = subprocess.run(
        [sys.executable, "-c", probe, str(ROOT / "src" / "translator_agent.py")],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "SHIMS_OK" in proc.stdout
