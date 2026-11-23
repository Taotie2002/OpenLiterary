"""Round 161: append-only, per-request LLM usage ledger and reconciliation."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.usage_ledger import (
    build_usage_report,
    current_usage_context,
    new_logical_call_id,
    read_usage_ledger,
    reconcile_usage_ledger,
    record_llm_call,
    usage_scope,
)
from tests._round145_sdk_stub import install as install_sdk_stub


@pytest.fixture
def ledger_path(tmp_path, monkeypatch):
    path = tmp_path / "ledger" / "llm_calls.jsonl"
    monkeypatch.setenv("SAGATRANS_USAGE_LEDGER_PATH", str(path))
    monkeypatch.setenv("SAGATRANS_USAGE_LEDGER_ALLOW_DETACHED", "1")
    return path


def _rows(path: Path) -> list[dict]:
    records, _stats = read_usage_ledger(path)
    return records


class TestUsageScopeAndRecord:
    def test_scope_merges_and_restores(self):
        assert current_usage_context() == {}
        with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk001",
                         stage="AUDITING", logical_call_id="logical-1"):
            assert current_usage_context()["chunk_id"] == "ch01_chunk001"
            with usage_scope(quality_retry=2, role="critic"):
                ctx = current_usage_context()
                assert ctx["stage"] == "AUDITING"
                assert ctx["quality_retry"] == 2
                assert ctx["role"] == "critic"
            assert "quality_retry" not in current_usage_context()
        assert current_usage_context() == {}

    def test_pipeline_scope_carries_retry_and_chunk(self):
        from src.pipeline import TranslationPipeline

        pipeline = TranslationPipeline.__new__(TranslationPipeline)
        pipeline.chapter_id = "ch03"
        task = {
            "chunk_id": "ch03_chunk007",
            "retries": 2,
            "quality_retries": 1,
            "backtrack_rounds": 3,
            "rescue_attempts": 1,
        }
        with pipeline._usage_scope_for(task, "AUDITING", "critic_scoring"):
            ctx = current_usage_context()
            assert ctx["chapter_id"] == "ch03"
            assert ctx["chunk_id"] == "ch03_chunk007"
            assert ctx["stage"] == "AUDITING"
            assert ctx["scheduler_retry"] == 2
            assert ctx["quality_retry"] == 1
            assert ctx["backtrack_round"] == 3
            assert ctx["rescue_attempt"] == 1
            assert ctx["logical_call_id"].startswith("auditing-")

    def test_record_is_append_only_and_never_stores_bodies(self, ledger_path):
        prompt = "PROMPT_SENTINEL should never be persisted"
        response = "RESPONSE_SENTINEL should never be persisted"
        with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk001",
                         stage="AUDITING", task_type="critic_scoring",
                         logical_call_id="logical-record"):
            row = record_llm_call(
                backend="typesafe_system_one",
                provider="moark",
                model="d3-flash",
                input_tokens=120,
                output_tokens=8,
                status="ok",
                prompt=prompt,
                response=response,
            )
        assert row is not None
        assert row["total_tokens"] == 128
        assert row["token_source"] == "provider_usage"
        assert row["chapter_id"] == "ch01"
        assert row["chunk_id"] == "ch01_chunk001"
        assert row["stage"] == "AUDITING"
        assert row["logical_call_id"] == "logical-record"
        text = ledger_path.read_text(encoding="utf-8")
        assert "PROMPT_SENTINEL" not in text
        assert "RESPONSE_SENTINEL" not in text
        parsed = json.loads(text.strip())
        assert parsed["prompt_chars"] == len(prompt)
        assert parsed["response_chars"] == len(response)
        assert len(parsed["prompt_sha256"]) == 64
        assert len(parsed["response_sha256"]) == 64

    def test_read_detects_malformed_and_duplicate_rows(self, ledger_path):
        with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk001",
                         stage="AUDITING"):
            row = record_llm_call(
                backend="openai_api", provider="deepseek", model="deepseek-chat",
                input_tokens=10, output_tokens=2, status="ok",
            )
        assert row is not None
        line = json.dumps(row, ensure_ascii=False)
        with open(ledger_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.write("{not-json}\n")
        records, stats = read_usage_ledger(ledger_path)
        assert len(records) == 1
        assert stats["duplicates"] == 1
        assert stats["malformed"] == 1

    def test_time_filters_use_real_datetime_comparison(self, ledger_path):
        record_llm_call(
            backend="openai_api", provider="deepseek", model="deepseek-chat",
            input_tokens=10, output_tokens=2, status="ok",
        )
        future, _ = read_usage_ledger(ledger_path, since="2099-01-01")
        past, _ = read_usage_ledger(ledger_path, until="2000-01-01")
        assert future == []
        assert past == []

    def test_pytest_without_explicit_path_does_not_pollute_production_ledger(
            self, tmp_path, monkeypatch):
        monkeypatch.delenv("SAGATRANS_USAGE_LEDGER_PATH", raising=False)
        monkeypatch.delenv("SAGATRANS_USAGE_LEDGER_ALLOW_DETACHED", raising=False)
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_ledger_isolation")
        row = record_llm_call(
            backend="typesafe_system_one", provider="moark", model="d3-flash",
            input_tokens=3, output_tokens=1, status="ok",
        )
        assert row is None
        assert not (tmp_path / "output" / "ledger" / "llm_calls.jsonl").exists()


class TestUsageReport:
    def test_report_groups_by_stage_and_model(self, ledger_path):
        with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk001",
                         stage="TRANSLATING_RAW", task_type="literal_translation",
                         logical_call_id=new_logical_call_id("t")):
            record_llm_call(
                backend="openai_api", provider="qwen", model="qwen-max",
                input_tokens=100, output_tokens=20, status="ok",
            )
        with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk001",
                         stage="AUDITING", task_type="critic_scoring",
                         logical_call_id=new_logical_call_id("a")):
            record_llm_call(
                backend="typesafe_system_one", provider="moark", model="d3-flash",
                input_tokens=1000, output_tokens=0, status="ok",
            )
        by_stage = build_usage_report(ledger_path=ledger_path, group_by="stage")
        assert by_stage["totals"]["total_tokens"] == 1120
        assert by_stage["groups"]["AUDITING"]["input_tokens"] == 1000
        assert by_stage["groups"]["TRANSLATING_RAW"]["output_tokens"] == 20
        by_model = build_usage_report(ledger_path=ledger_path, group_by="model")
        assert "moark/d3-flash" in by_model["groups"]
        assert "qwen/qwen-max" in by_model["groups"]


class TestSystemOneLedger:
    @pytest.fixture(autouse=True)
    def _sdk(self, monkeypatch):
        install_sdk_stub(monkeypatch)

    def _questions(self, n: int) -> dict:
        return {
            f"q{i:03d}": {"type": "noul", "instructions": "检查实体", "criteria": None}
            for i in range(n)
        }

    def test_one_row_per_system_one_batch(self, ledger_path, monkeypatch):
        from src.judges.typesafe_backend import JevBackend

        class FakeClient:
            def __init__(self):
                self.calls = []

            def system_one(self, state, questions, model=None, timeout=None):
                self.calls.append(len(questions))
                return SimpleNamespace(
                    answers={qid: object() for qid in questions},
                    usage=SimpleNamespace(input_tokens=10, output_tokens=2),
                )

        backend = JevBackend(api_key="test", model="d3-flash",
                             max_questions_per_batch=64)
        monkeypatch.setattr(backend, "_client", FakeClient(), raising=False)
        monkeypatch.setattr(backend, "_convert_answer", lambda answer: answer)
        logical_id = "logical-systemone-test"
        with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk000",
                         stage="AUDITING", task_type="critic_scoring",
                         logical_call_id=logical_id):
            answers = backend.evaluate("state", self._questions(65))
        assert len(answers) == 65
        rows = _rows(ledger_path)
        assert len(rows) == 2
        assert {row["logical_call_id"] for row in rows} == {logical_id}
        assert [row["batch_index"] for row in rows] == [1, 2]
        assert [row["batch_count"] for row in rows] == [2, 2]
        assert [row["question_count"] for row in rows] == [64, 1]
        assert [row["input_tokens"] for row in rows] == [10, 10]
        assert backend.last_diagnostics["input_tokens"] == 20
        assert backend.last_diagnostics["output_tokens"] == 4
        assert backend.last_diagnostics["logical_call_id"] == logical_id

    def test_failed_batch_is_recorded_before_reraise(self, ledger_path, monkeypatch):
        from src.judges.typesafe_backend import JevBackend

        class FakeClient:
            def __init__(self):
                self.calls = 0

            def system_one(self, state, questions, model=None, timeout=None):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("batch failed")
                return SimpleNamespace(
                    answers={qid: object() for qid in questions},
                    usage=SimpleNamespace(input_tokens=7, output_tokens=1),
                )

        backend = JevBackend(api_key="test", model="d3-flash",
                             max_questions_per_batch=64)
        monkeypatch.setattr(backend, "_client", FakeClient(), raising=False)
        monkeypatch.setattr(backend, "_convert_answer", lambda answer: answer)
        with pytest.raises(RuntimeError, match="batch failed"):
            with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk000",
                             stage="AUDITING", logical_call_id="logical-fail"):
                backend.evaluate("state", self._questions(65))
        rows = _rows(ledger_path)
        assert [row["status"] for row in rows] == ["ok", "error"]
        assert rows[0]["input_tokens"] == 7
        assert rows[1]["input_tokens"] is None
        assert rows[1]["logical_call_id"] == "logical-fail"


class TestReconciliation:
    def _write_report(self, root: Path, *, logical_id: str,
                      input_tokens: int, output_tokens: int,
                      chapter_id: str = "ch01",
                      chunk_id: str = "ch01_chunk000") -> Path:
        path = root / "output" / chapter_id / f"{chunk_id}_critic_report.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "_backend_path": "jev",
            "_backend_diagnostics": {
                "provider": "moark",
                "model": "d3-flash",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "logical_call_id": logical_id,
            },
        }, ensure_ascii=False), encoding="utf-8")
        return path

    def test_reconcile_uses_report_logical_call_id(self, ledger_path, tmp_path):
        logical_id = "logical-reconcile"
        with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk000",
                         stage="AUDITING", logical_call_id=logical_id):
            record_llm_call(
                backend="typesafe_system_one", provider="moark", model="d3-flash",
                input_tokens=100, output_tokens=5, status="ok",
                batch_index=1, batch_count=2,
            )
            record_llm_call(
                backend="typesafe_system_one", provider="moark", model="d3-flash",
                input_tokens=50, output_tokens=3, status="ok",
                batch_index=2, batch_count=2,
            )
        self._write_report(tmp_path, logical_id=logical_id,
                           input_tokens=150, output_tokens=8)
        result = reconcile_usage_ledger(root=tmp_path, ledger_path=ledger_path)
        assert result["ok"] is True
        assert result["critic_covered"] == 1
        assert result["critic_mismatches"] == []

    def test_reconcile_fails_on_token_drift(self, ledger_path, tmp_path):
        logical_id = "logical-drift"
        with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk000",
                         stage="AUDITING", logical_call_id=logical_id):
            record_llm_call(
                backend="typesafe_system_one", provider="moark", model="d3-flash",
                input_tokens=100, output_tokens=5, status="ok",
            )
        self._write_report(tmp_path, logical_id=logical_id,
                           input_tokens=999, output_tokens=5)
        result = reconcile_usage_ledger(root=tmp_path, ledger_path=ledger_path)
        assert result["ok"] is False
        assert result["critic_mismatches"][0]["ledger_input"] == 100
        assert result["critic_mismatches"][0]["report_input"] == 999

    def test_old_report_without_logical_id_is_not_credited(self, ledger_path, tmp_path):
        with usage_scope(chapter_id="ch01", chunk_id="ch01_chunk000",
                         stage="AUDITING", logical_call_id="logical-new"):
            record_llm_call(
                backend="typesafe_system_one", provider="moark", model="d3-flash",
                input_tokens=100, output_tokens=5, status="ok",
            )
        path = self._write_report(tmp_path, logical_id="", input_tokens=100,
                                  output_tokens=5)
        report = json.loads(path.read_text(encoding="utf-8"))
        report["_backend_diagnostics"].pop("logical_call_id")
        path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
        result = reconcile_usage_ledger(root=tmp_path, ledger_path=ledger_path,
                                        require_critic=True)
        assert result["ok"] is False
        assert result["critic_covered"] == 0
        assert any("缺少 logical_call_id" in warning for warning in result["warnings"])

    def test_reconcile_can_scope_to_one_rerun_chunk(self, ledger_path, tmp_path):
        for chunk_id, logical_id in (
                ("ch01_chunk000", "logical-chunk-0"),
                ("ch01_chunk001", "logical-chunk-1")):
            with usage_scope(chapter_id="ch01", chunk_id=chunk_id,
                             stage="AUDITING", logical_call_id=logical_id):
                record_llm_call(
                    backend="typesafe_system_one", provider="moark", model="d3-flash",
                    input_tokens=100, output_tokens=5, status="ok",
                )
            self._write_report(tmp_path, logical_id=logical_id,
                               input_tokens=100, output_tokens=5,
                               chunk_id=chunk_id)
        # Another chapter's report must not enter a chapter-scoped check.
        self._write_report(tmp_path, logical_id="logical-other", input_tokens=7,
                           output_tokens=1, chapter_id="ch02",
                           chunk_id="ch02_chunk000")
        result = reconcile_usage_ledger(
            root=tmp_path, ledger_path=ledger_path, require_critic=True,
            chapter_id="ch01", chunk_id="ch01_chunk001",
        )
        assert result["ok"] is True
        assert result["critic_reports"] == 1
        assert result["critic_covered"] == 1
        assert result["filters"]["chapter_id"] == "ch01"
        assert result["filters"]["chunk_id"] == "ch01_chunk001"

    def test_chapter_scope_does_not_shrink_to_last_ledger_chunk(
            self, ledger_path, tmp_path):
        for chunk_id, logical_id in (
                ("ch01_chunk000", "logical-chapter-0"),
                ("ch01_chunk001", "logical-chapter-1")):
            with usage_scope(chapter_id="ch01", chunk_id=chunk_id,
                             stage="AUDITING", logical_call_id=logical_id):
                record_llm_call(
                    backend="typesafe_system_one", provider="moark", model="d3-flash",
                    input_tokens=100, output_tokens=5, status="ok",
                )
            self._write_report(tmp_path, logical_id=logical_id,
                               input_tokens=100, output_tokens=5,
                               chunk_id=chunk_id)
        result = reconcile_usage_ledger(
            root=tmp_path, ledger_path=ledger_path, require_critic=True,
            chapter_id="ch01",
        )
        assert result["ok"] is True
        assert result["critic_reports"] == 2
        assert result["critic_covered"] == 2
        assert result["filters"]["chunk_id"] == ""


class TestOpenAIAdapterLedger:
    def _adapter(self, api_base: str):
        from src.utils.llm_adapter import OpenAICompatibleAdapter

        adapter = OpenAICompatibleAdapter(
            api_base=api_base, api_key="test", max_retries=1,
            retry_delay=0, request_timeout=5,
        )
        key = adapter._get_limiter_key(api_base)
        OpenAICompatibleAdapter._rate_limiters[key]["interval"] = 0
        adapter._sagatrans_role = "primary"
        return adapter

    def test_success_records_provider_usage_once(self, ledger_path):
        adapter = self._adapter("https://api.deepseek.com/v1")

        class Response:
            status_code = 200
            text = "ok"

            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [{"message": {"content": "译文"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3,
                              "total_tokens": 15},
                }

        adapter._requests = SimpleNamespace(post=lambda *args, **kwargs: Response())
        with usage_scope(chapter_id="ch02", chunk_id="ch02_chunk003",
                         stage="REWRITING_LITERARY", logical_call_id="logical-http"):
            out = adapter.generate("PROMPT_HTTP_SENTINEL", "deepseek-chat")
        assert out == "译文"
        rows = _rows(ledger_path)
        assert len(rows) == 1
        assert rows[0]["backend"] == "openai_api"
        assert rows[0]["role"] == "primary"
        assert rows[0]["input_tokens"] == 12
        assert rows[0]["output_tokens"] == 3
        assert rows[0]["total_tokens"] == 15
        assert rows[0]["transport_attempt"] == 1

    def test_effort_rejection_retry_records_both_http_attempts(self, ledger_path):
        adapter = self._adapter("https://api.deepseek.com/v1")
        responses = [
            SimpleNamespace(status_code=400, text="unsupported reasoning_effort"),
            SimpleNamespace(status_code=200, text="ok", raise_for_status=lambda: None,
                            json=lambda: {
                                "choices": [{"message": {"content": "译文"}}],
                                "usage": {"prompt_tokens": 20, "completion_tokens": 4},
                            }),
        ]

        def _post(*args, **kwargs):
            return responses.pop(0)

        adapter._requests = SimpleNamespace(post=_post)
        with usage_scope(chapter_id="ch02", chunk_id="ch02_chunk004",
                         stage="JUDGING", logical_call_id="logical-effort"):
            adapter.generate("PROMPT", "deepseek-chat",
                             extra_body={"reasoning_effort": "high"})
        rows = _rows(ledger_path)
        assert [row["status"] for row in rows] == [
            "http_400_unsupported_effort", "ok"]
        assert [row["transport_attempt"] for row in rows] == [1, 2]

    def test_partial_usage_is_not_labeled_exact(self, ledger_path):
        adapter = self._adapter("https://api.deepseek.com/v1")

        class Response:
            status_code = 200
            text = "ok"

            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [{"message": {"content": "译文"}}],
                    "usage": {"prompt_tokens": 12},
                }

        adapter._requests = SimpleNamespace(post=lambda *args, **kwargs: Response())
        adapter.generate("PROMPT", "deepseek-chat")
        rows = _rows(ledger_path)
        assert rows[0]["input_tokens"] == 12
        assert rows[0]["output_tokens"] is None
        assert rows[0]["token_source"] == "unavailable"
