"""Round 164: fixes verified against the 2026-11-24 full audit.

The generated monolith intentionally rebinds several classes to their ``src.*``
implementations.  These tests exercise that real production shape rather than
only the scattered modules, which is where the ledger and standalone guard
regressions were observed.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from src.usage_ledger import (
    current_usage_context as src_current_usage_context,
    new_logical_call_id,
    record_llm_call,
    usage_scope as src_usage_scope,
)
from tests._round145_sdk_stub import install as install_sdk_stub
from tests.test_round119_final_gate import _CLEAN, _mk_project


def test_usage_context_is_shared_between_monolith_and_src(monkeypatch):
    import src.translator_agent as monolith

    with monolith.usage_scope(chapter_id="ch01", chunk_id="monolith-scope"):
        assert src_current_usage_context()["chunk_id"] == "monolith-scope"
    with src_usage_scope(chapter_id="ch01", chunk_id="src-scope"):
        assert monolith.current_usage_context()["chunk_id"] == "src-scope"


def test_monolith_system_one_call_reaches_active_ledger(tmp_path, monkeypatch):
    import src.task_logging as task_logging
    import src.translator_agent as monolith

    install_sdk_stub(monkeypatch)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("SAGATRANS_USAGE_LEDGER_PATH", raising=False)
    monkeypatch.delenv("SAGATRANS_USAGE_LEDGER_ALLOW_DETACHED", raising=False)

    logger = monolith.TaskLogger(
        root=tmp_path,
        command="pipeline",
        run_id="round164-ledger-test",
        log_dir=tmp_path / "output" / "logs" / "runs",
    )
    logger.start(chapter="ch01")
    task_logging.set_active_logger(None)
    monolith.set_active_logger(logger)
    try:
        class FakeClient:
            def system_one(self, state, questions, model=None, timeout=None):
                return SimpleNamespace(
                    answers={qid: object() for qid in questions},
                    usage=SimpleNamespace(input_tokens=321, output_tokens=9),
                )

        backend = monolith.JevBackend(
            api_key="test", model="d3-flash", api_base="https://example.invalid"
        )
        monkeypatch.setattr(backend, "_client", FakeClient(), raising=False)
        monkeypatch.setattr(backend, "_convert_answer", lambda answer: answer)
        logical_id = new_logical_call_id("auditing")
        with monolith.usage_scope(
            chapter_id="ch01",
            chunk_id="ch01_chunk000",
            stage="AUDITING",
            task_type="critic_scoring",
            logical_call_id=logical_id,
        ):
            backend.evaluate(
                "state",
                {"q1": {"type": "noul", "instructions": "x", "criteria": None}},
            )
    finally:
        monolith.set_active_logger(None)

    ledger = tmp_path / "output" / "ledger" / "llm_calls.jsonl"
    assert ledger.exists()
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["backend"] == "typesafe_system_one"
    assert rows[0]["chunk_id"] == "ch01_chunk000"
    assert rows[0]["logical_call_id"] == logical_id
    assert rows[0]["input_tokens"] == 321


def test_gate_rejects_critic_diagnostics_without_ledger(tmp_path, monkeypatch):
    import src.pipeline as pipeline

    monkeypatch.delenv("SAGATRANS_USAGE_LEDGER_PATH", raising=False)
    _mk_project(
        tmp_path,
        tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
        finals=[("ch01", "ch01_chunk000", _CLEAN)],
    )
    report_path = tmp_path / "output" / "ch01" / "ch01_chunk000_critic_report.json"
    report_path.write_text(
        json.dumps({
            "_backend_path": "jev",
            "_backend_diagnostics": {
                "logical_call_id": "systemone-round164-missing",
                "input_tokens": 10,
                "output_tokens": 0,
            },
        }, ensure_ascii=False),
        encoding="utf-8",
    )

    result = pipeline.run_final_gate(project_root=str(tmp_path))
    assert result["ok"] is False
    assert any("⑭ LLM 使用账本未闭环" in failure for failure in result["failures"])


def test_gate_accepts_matching_ledger_record(tmp_path, monkeypatch):
    import src.pipeline as pipeline

    _mk_project(
        tmp_path,
        tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
        finals=[("ch01", "ch01_chunk000", _CLEAN)],
    )
    logical_id = "systemone-round164-covered"
    report_path = tmp_path / "output" / "ch01" / "ch01_chunk000_critic_report.json"
    report_path.write_text(
        json.dumps({
            "_backend_path": "jev",
            "_backend_diagnostics": {
                "logical_call_id": logical_id,
                "input_tokens": 10,
                "output_tokens": 0,
            },
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    ledger_path = tmp_path / "output" / "ledger" / "llm_calls.jsonl"
    monkeypatch.setenv("SAGATRANS_USAGE_LEDGER_PATH", str(ledger_path))
    with src_usage_scope(
        chapter_id="ch01",
        chunk_id="ch01_chunk000",
        stage="AUDITING",
        logical_call_id=logical_id,
    ):
        record_llm_call(
            backend="typesafe_system_one",
            provider="moark",
            model="d3-flash",
            input_tokens=10,
            output_tokens=0,
            status="ok",
            logical_call_id=logical_id,
        )

    result = pipeline.run_final_gate(project_root=str(tmp_path))
    assert result["ok"] is True, result["failures"]
    assert result["stats"]["usage_ledger"]["critic_covered"] == 1


def test_monolith_name_guard_falls_back_when_src_import_fails(tmp_path, monkeypatch):
    import src.translator_agent as monolith

    # Simulate a standalone execution where the inlined decision-engine helper
    # exists but the physical ``src.core.decision_engine`` module cannot import.
    broken = ModuleType("src.core.decision_engine")
    monkeypatch.setitem(__import__("sys").modules, "src.core.decision_engine", broken)
    cache = tmp_path / "name_drift_cache.json"
    cache.write_text(
        json.dumps({"寻者先生->厄特森先生": True}, ensure_ascii=False),
        encoding="utf-8",
    )
    approved = monolith._vet_name_drift_candidates(
        {"寻者先生": {"to": "厄特森先生", "count": 1}},
        {"llm_vetting": False},
        cache,
    )
    assert approved == {}


def test_memory_pressure_probe_is_not_collected_by_pytest():
    import src.test_memory_pressure as probe

    assert probe.__test__ is False
