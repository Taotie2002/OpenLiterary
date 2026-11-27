"""Round 165: reasoning exhaustion recovery + reference confirmation repair."""
from __future__ import annotations

import json
import sqlite3
import types
from pathlib import Path

import pytest

from src.agents.reference_agent import ReferenceAgent
from src.config import config as _config
from src.core.decision_engine import DecisionEngine
from src.core.scheduler import TaskScheduler, TaskState
from src.usage_ledger import read_usage_ledger, record_llm_call
from src.utils.llm_adapter import (
    CompletionBudgetExhaustedError,
    OpenAICompatibleAdapter,
    ReasoningExhaustedError,
)


RECALL = {
    "references": [{
        "source_text": "kindjal",
        "allusion_target": "Caucasian dagger",
        "strategy": "RETAIN_AND_ANNOTATE",
        "translated_term": "坎贾尔匕首",
        "reason": "cold weapon terminology",
    }],
    "entities": [],
}
CONFIRMED = {
    "references": [{
        "source_text": "kindjal",
        "allusion_target": "Caucasian dagger",
        "strategy": "RETAIN_AND_ANNOTATE",
        "translated_term": "坎贾尔匕首",
        "reason": "confirmed by source attestation",
    }],
    "entities": [],
}


def _adapter() -> OpenAICompatibleAdapter:
    adapter = OpenAICompatibleAdapter(
        api_base="https://token.ai-hf.cn/v1",
        api_key="test",
        max_retries=1,
        retry_delay=0,
        request_timeout=5,
    )
    adapter.min_request_interval = 0.0
    OpenAICompatibleAdapter._rate_limiters[
        adapter._get_limiter_key(adapter.api_base)]["interval"] = 0.0
    return adapter


def _response(*, content: str, reasoning: str, finish: str,
              completion_tokens: int = 30000):
    class _Resp:
        status_code = 200
        text = "ok"

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{
                    "message": {"content": content, "reasoning_content": reasoning},
                    "finish_reason": finish,
                }],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": completion_tokens,
                    "total_tokens": 1200 + completion_tokens,
                },
            }

    return _Resp()


class _ConfirmStub:
    def __init__(self, *, fail_first: bool = True):
        self.calls = []
        self.fail_first = fail_first
        self.last_finish_reason = ""
        self.last_reasoning_chars = 0
        self.last_content_chars = 0

    def generate(self, **kwargs):
        self.calls.append(dict(kwargs))
        effort = kwargs.get("effort")
        if self.fail_first and effort != "none":
            self.last_finish_reason = "length"
            self.last_reasoning_chars = 108445
            self.last_content_chars = 0
            raise ReasoningExhaustedError(
                "模型仅输出推理、无正文",
                model=kwargs.get("model_name", ""),
                effort=effort,
                max_tokens=kwargs.get("max_tokens"),
                input_tokens=1200,
                output_tokens=30000,
                finish_reason="length",
                reasoning_chars=108445,
                content_chars=0,
            )
        self.last_finish_reason = "stop"
        self.last_reasoning_chars = 0
        self.last_content_chars = len(json.dumps(CONFIRMED))
        return json.dumps(CONFIRMED, ensure_ascii=False)


def _confirm_agent(tmp_path: Path) -> ReferenceAgent:
    agent = ReferenceAgent.__new__(ReferenceAgent)
    agent.chapter_id = "ch07"
    agent.artifact_root = tmp_path / "output"
    agent.db = None
    agent._scheduler = None
    agent.role = _config.get_task_role("reference_extraction")
    agent._confirm_reasoning_failures = 0
    agent._confirm_force_no_thinking = False
    return agent


@pytest.fixture
def no_artifact_on_pytest(monkeypatch):
    """Artifact tests opt in by setting artifact_root; this makes intent explicit."""
    yield


class TestAdapterDiagnostics:
    def test_reasoning_only_raises_typed_error(self):
        adapter = _adapter()
        adapter._requests = types.SimpleNamespace(post=lambda *a, **k: _response(
            content="", reasoning="x" * 108445, finish="length"))
        with pytest.raises(ReasoningExhaustedError) as exc_info:
            adapter.generate("prompt", "Deepseek-V4.1-Flash-1017-SS", max_tokens=30000,
                             effort="low")
        exc = exc_info.value
        assert exc.finish_reason == "length"
        assert exc.output_tokens == 30000
        assert exc.reasoning_chars == 108445
        assert exc.content_chars == 0
        assert adapter.last_finish_reason == "length"
        assert adapter.last_reasoning_only is True

    def test_truncated_content_raises_budget_error(self):
        adapter = _adapter()
        adapter._requests = types.SimpleNamespace(post=lambda *a, **k: _response(
            content='{"references": [', reasoning="", finish="length"))
        with pytest.raises(CompletionBudgetExhaustedError):
            adapter.generate("prompt", "Deepseek-V4.1-Flash-1017-SS", max_tokens=30000,
                             effort="low")

    def test_ledger_keeps_reasoning_diagnostics(self, tmp_path, monkeypatch):
        ledger = tmp_path / "llm_calls.jsonl"
        monkeypatch.setenv("SAGATRANS_USAGE_LEDGER_PATH", str(ledger))
        row = record_llm_call(
            backend="openai_api", provider="deepseek", model="Deepseek-V4.1-Flash-1017-SS",
            status="invalid_response", finish_reason="length",
            reasoning_chars=108445, content_chars=0,
            error_class="reasoning_exhausted",
            input_tokens=1200, output_tokens=30000,
        )
        assert row is not None
        records, stats = read_usage_ledger(ledger)
        assert stats["invalid_schema"] == 0
        assert records[0]["finish_reason"] == "length"
        assert records[0]["reasoning_chars"] == 108445
        assert records[0]["error_class"] == "reasoning_exhausted"


class TestConfirmRecovery:
    def test_low_failure_retries_once_at_none(self, tmp_path, monkeypatch):
        import src.agents.reference_agent as ra

        stub = _ConfirmStub(fail_first=True)
        monkeypatch.setattr(ra, "get_llm_client_for_task", lambda task: stub)
        monkeypatch.setattr(ra, "get_role_model_name", lambda role: "Deepseek-V4.1-Flash-1017-SS")
        agent = _confirm_agent(tmp_path)
        out = agent._run_confirm_stage("ch07_chunk109", "The kindjal was on the table.", RECALL)
        assert out is not None
        assert out["status"] == "confirmed_no_thinking"
        assert [c.get("effort") for c in stub.calls] == ["low", "none"]
        assert len(stub.calls) == 2
        confirm = json.loads(
            (tmp_path / "output" / "ch07" / "ch07_chunk109_reference_confirm.json")
            .read_text(encoding="utf-8")
        )
        assert confirm["status"] == "confirmed_no_thinking"
        assert [a["status"] for a in confirm["attempts"]] == ["failed", "ok"]
        assert confirm["attempts"][0]["error_class"] == "reasoning_exhausted"

    def test_two_failures_keep_recall_and_record_failure(self, tmp_path, monkeypatch):
        import src.agents.reference_agent as ra

        stub = _ConfirmStub(fail_first=True)
        original_generate = stub.generate

        def always_fail(**kwargs):
            stub.calls.append(dict(kwargs))
            raise ReasoningExhaustedError(
                "模型仅输出推理、无正文",
                model=kwargs.get("model_name", ""),
                effort=kwargs.get("effort"),
                max_tokens=kwargs.get("max_tokens"),
                finish_reason="length",
                reasoning_chars=108445,
                content_chars=0,
            )

        stub.generate = always_fail
        monkeypatch.setattr(ra, "get_llm_client_for_task", lambda task: stub)
        monkeypatch.setattr(ra, "get_role_model_name", lambda role: "Deepseek-V4.1-Flash-1017-SS")
        out = _confirm_agent(tmp_path)._run_confirm_stage(
            "ch07_chunk113", "The kindjal was on the table.", RECALL)
        assert out is None
        assert len(stub.calls) == 2
        confirm = json.loads(
            (tmp_path / "output" / "ch07" / "ch07_chunk113_reference_confirm.json")
            .read_text(encoding="utf-8")
        )
        assert confirm["status"] == "failed_fallback_recall"
        assert confirm["data"] == RECALL
        assert len(confirm["attempts"]) == 2

    def test_minimax_has_no_none_downgrade(self, tmp_path, monkeypatch):
        import src.agents.reference_agent as ra

        stub = _ConfirmStub(fail_first=True)
        monkeypatch.setattr(ra, "get_llm_client_for_task", lambda task: stub)
        monkeypatch.setattr(ra, "get_role_model_name", lambda role: "MiniMax-M3")
        monkeypatch.setattr(
            _config, "get_role_config",
            lambda role: {"model_name": "MiniMax-M3", "api_base": "https://api.minimax.cn/v1"},
        )
        out = _confirm_agent(tmp_path)._run_confirm_stage(
            "ch07_chunk999", "The kindjal was on the table.", RECALL)
        assert out is None
        assert len(stub.calls) == 1
        assert stub.calls[0].get("effort") == "low"

    def test_circuit_breaker_skips_initial_reasoning_after_two_overruns(
        self, tmp_path, monkeypatch,
    ):
        import src.agents.reference_agent as ra

        stub = _ConfirmStub(fail_first=True)
        monkeypatch.setattr(ra, "get_llm_client_for_task", lambda task: stub)
        monkeypatch.setattr(
            ra, "get_role_model_name",
            lambda role: "Deepseek-V4.1-Flash-1017-SS",
        )
        agent = _confirm_agent(tmp_path)

        first = agent._run_confirm_stage(
            "ch07_chunk001", "The kindjal was on the table.", RECALL)
        assert first is not None
        assert [c.get("effort") for c in stub.calls] == ["low", "none"]
        assert agent._confirm_reasoning_failures == 1
        assert agent._confirm_force_no_thinking is False

        second = agent._run_confirm_stage(
            "ch07_chunk002", "The kindjal was on the table.", RECALL)
        assert second is not None
        assert [c.get("effort") for c in stub.calls[-2:]] == ["low", "none"]
        assert agent._confirm_reasoning_failures == 2
        assert agent._confirm_force_no_thinking is True

        third = agent._run_confirm_stage(
            "ch07_chunk003", "The kindjal was on the table.", RECALL)
        assert third is not None
        assert third["status"] == "confirmed_no_thinking"
        assert [c.get("effort") for c in stub.calls[-1:]] == ["none"]
        assert third["attempts"][0]["reason"] == "circuit_breaker"
        assert len(stub.calls) == 5


class TestReferenceRepair:
    def _make_root(self, tmp_path: Path, *, state: str = TaskState.COMPLETED.value):
        root = tmp_path / "book"
        (root / "db").mkdir(parents=True)
        (root / "output" / "ch07").mkdir(parents=True)
        source = "The kindjal was on the table."
        TaskScheduler(db_path=str(root / "db" / "workflow.db")).init_chapter_tasks(
            "ch07", [source])
        con = sqlite3.connect(str(root / "db" / "workflow.db"))
        con.execute(
            "UPDATE chunk_tasks SET state=? WHERE chunk_id=?",
            (state, "ch07_chunk000"),
        )
        con.commit()
        con.close()
        DecisionEngine(db_path=str(root / "db" / "decision_db.sqlite"))
        artifact = {
            "schema_version": ReferenceAgent.ARTIFACT_SCHEMA_VERSION,
            "chunk_id": "ch07_chunk000",
            "chapter_id": "ch07",
            "status": "recall_ready",
            "source_sha256": ReferenceAgent._sha256_text(source),
            "source_chars": len(source),
            "source_text": source,
            "data": RECALL,
        }
        (root / "output" / "ch07" / "ch07_chunk000_reference_recall.json").write_text(
            json.dumps(artifact, ensure_ascii=False), encoding="utf-8")
        return root

    def test_dry_run_does_not_write_decisions_or_dirty(self, tmp_path, monkeypatch):
        root = self._make_root(tmp_path)
        monkeypatch.setattr(
            ReferenceAgent, "_run_confirm_stage",
            lambda self, chunk_id, source_text, recall, persist=True: {
                "references": CONFIRMED["references"], "entities": [],
                "status": "confirmed", "attempts": [],
            },
        )
        report = ReferenceAgent.run_repair(root=root, chapter_id="ch07", apply=False)
        assert report["counts"]["would_apply"] == 1
        con = sqlite3.connect(str(root / "db" / "decision_db.sqlite"))
        assert con.execute("SELECT COUNT(*) FROM decision_db").fetchone()[0] == 0
        con.close()
        con = sqlite3.connect(str(root / "db" / "workflow.db"))
        assert con.execute("SELECT state FROM chunk_tasks").fetchone()[0] == TaskState.COMPLETED.value
        con.close()

    def test_apply_writes_decision_and_targeted_dirty(self, tmp_path, monkeypatch):
        root = self._make_root(tmp_path)
        monkeypatch.setattr(
            ReferenceAgent, "_run_confirm_stage",
            lambda self, chunk_id, source_text, recall, persist=True: {
                "references": CONFIRMED["references"], "entities": [],
                "status": "confirmed", "attempts": [],
            },
        )
        report = ReferenceAgent.run_repair(root=root, chapter_id="ch07", apply=True)
        assert report["counts"]["applied"] == 1
        assert report["counts"]["dirty"] == 1
        con = sqlite3.connect(str(root / "db" / "decision_db.sqlite"))
        row = con.execute(
            "SELECT translation FROM decision_db WHERE source_key='kindjal'").fetchone()
        assert row[0] == "坎贾尔匕首"
        con.close()
        con = sqlite3.connect(str(root / "db" / "workflow.db"))
        assert con.execute("SELECT state FROM chunk_tasks").fetchone()[0] == TaskState.DIRTY.value
        con.close()

    def test_stale_recall_source_hash_is_rejected_before_db_write(
            self, tmp_path, monkeypatch):
        root = self._make_root(tmp_path)
        recall = (
            root / "output" / "ch07"
            / "ch07_chunk000_reference_recall.json"
        )
        artifact = json.loads(recall.read_text(encoding="utf-8"))
        artifact["source_sha256"] = "0" * 64
        recall.write_text(
            json.dumps(artifact, ensure_ascii=False), encoding="utf-8")
        called = {"confirm": 0}

        def _confirm(*args, **kwargs):
            called["confirm"] += 1
            return {
                "references": CONFIRMED["references"], "entities": [],
                "status": "confirmed", "attempts": [],
            }

        monkeypatch.setattr(ReferenceAgent, "_run_confirm_stage", _confirm)
        report = ReferenceAgent.run_repair(
            root=root, chapter_id="ch07", apply=True)
        assert called["confirm"] == 0
        assert report["counts"]["failed"] == 1
        assert report["counts"]["applied"] == 0
        assert report["chunks"][0]["status"] == "failed_stale_source"
        assert report["chunks"][0]["artifact_source_sha256"] == "0" * 64
        con = sqlite3.connect(str(root / "db" / "decision_db.sqlite"))
        assert con.execute("SELECT COUNT(*) FROM decision_db").fetchone()[0] == 0
        con.close()
        con = sqlite3.connect(str(root / "db" / "workflow.db"))
        assert con.execute(
            "SELECT state FROM chunk_tasks").fetchone()[0] == TaskState.COMPLETED.value
        con.close()

    def test_no_change_does_not_dirty(self, tmp_path, monkeypatch):
        root = self._make_root(tmp_path)
        engine = DecisionEngine(db_path=str(root / "db" / "decision_db.sqlite"))
        engine.add_decision(
            level=__import__("src.core.decision_engine", fromlist=["DecisionLevel"]).DecisionLevel.TERMINOLOGY,
            source="kindjal", translation="坎贾尔匕首", reason="authority",
            affected_chunks=None,
        )
        monkeypatch.setattr(
            ReferenceAgent, "_run_confirm_stage",
            lambda self, chunk_id, source_text, recall, persist=True: {
                "references": CONFIRMED["references"], "entities": [],
                "status": "confirmed", "attempts": [],
            },
        )
        report = ReferenceAgent.run_repair(root=root, chapter_id="ch07", apply=True)
        assert report["counts"]["no_change"] == 1
        con = sqlite3.connect(str(root / "db" / "workflow.db"))
        assert con.execute("SELECT state FROM chunk_tasks").fetchone()[0] == TaskState.COMPLETED.value
        con.close()

    def test_command_is_locked_for_apply(self):
        from src.main import _MUTATING_COMMANDS
        assert "reference-repair" in _MUTATING_COMMANDS
