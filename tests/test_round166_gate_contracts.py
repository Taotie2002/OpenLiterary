"""Round 166: symbol-level shims, gate ⑭ scope and README contract guards."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from src.usage_ledger import (
    record_llm_call,
    reconcile_usage_ledger,
    usage_scope,
)


ROOT = Path(__file__).resolve().parent.parent


def _load_builder():
    path = ROOT / "scripts" / "build_integrated.py"
    spec = importlib.util.spec_from_file_location("round166_builder", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestShimSymbolContract:
    def test_symbol_scanner_distinguishes_global_gap_from_fallback(self):
        builder = _load_builder()
        source = '''
def exposed(): pass
def global_but_unregistered(): pass
_SRC_SUBMODULES = {"src.covered": ["exposed"]}
def caller():
    from src.covered import exposed, global_but_unregistered, fallback_only
'''
        gaps = builder.find_uncovered_lazy_src_symbols(source)
        by_symbol = {item[1]: item for item in gaps}
        assert by_symbol["global_but_unregistered"][3] is True
        assert by_symbol["fallback_only"][3] is False
        assert "exposed" not in by_symbol

    def test_generated_snapshot_has_no_hard_symbol_gaps(self):
        builder = _load_builder()
        source = (ROOT / "src" / "translator_agent.py").read_text(encoding="utf-8")
        hard = [item for item in builder.find_uncovered_lazy_src_symbols(source)
                if item[3]]
        assert hard == []

    def test_freshness_and_evidence_symbols_are_registered(self):
        builder = _load_builder()
        source = (ROOT / "src" / "translator_agent.py").read_text(encoding="utf-8")
        shims = builder._shimmed_src_symbols(source)
        assert {"workflow_source_freshness", "decision_source_freshness"} <= (
            shims["src.artifact_freshness"])
        assert "critic_evidence_state" in shims["src.recalibrate"]
        assert {"canonical_tokens", "_NAME_SEP_CHARS"} <= (
            shims["src.core.decision_engine"])
        assert {"_source_phrase_spans", "_delete_pending_row_if_unchanged"} <= (
            shims["src.pending_backtrack_reconcile"])


def _write_report(
    root: Path,
    *,
    chapter_id: str = "ch01",
    chunk_id: str = "ch01_chunk000",
    logical_id: str = "logical-round166",
    input_tokens: int = 100,
    output_tokens: int = 5,
) -> Path:
    path = root / "output" / chapter_id / f"{chunk_id}_critic_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    diag = {
        "provider": "moark",
        "model": "d3-flash",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
    if logical_id:
        diag["logical_call_id"] = logical_id
    path.write_text(
        json.dumps({"_backend_path": "jev", "_backend_diagnostics": diag},
                   ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def _record(
    ledger: Path,
    monkeypatch,
    *,
    chunk_id: str,
    logical_id: str,
    input_tokens: int = 100,
    output_tokens: int = 5,
) -> None:
    monkeypatch.setenv("SAGATRANS_USAGE_LEDGER_PATH", str(ledger))
    with usage_scope(chapter_id="ch01", chunk_id=chunk_id,
                     stage="AUDITING", logical_call_id=logical_id):
        record_llm_call(
            backend="typesafe_system_one", provider="moark", model="d3-flash",
            input_tokens=input_tokens, output_tokens=output_tokens, status="ok",
        )


class TestGateUsageScope:
    def test_gate_scope_ignores_reports_outside_current_tasks(
            self, tmp_path, monkeypatch):
        ledger = tmp_path / "ledger.jsonl"
        _record(ledger, monkeypatch, chunk_id="ch01_chunk000",
                logical_id="logical-current")
        _write_report(tmp_path, logical_id="logical-current")
        _write_report(tmp_path, chapter_id="ch02", chunk_id="ch02_chunk999",
                      logical_id="logical-stale")

        result = reconcile_usage_ledger(
            root=tmp_path, ledger_path=ledger,
            require_critic=True, require_identified_critic=True,
            critic_chunk_ids=["ch01_chunk000"],
        )
        assert result["ok"] is True
        assert result["critic_reports"] == 1
        assert result["critic_identified_reports"] == 1
        assert result["critic_covered"] == 1

    def test_gate_scope_does_not_require_legacy_reports_without_id(
            self, tmp_path, monkeypatch):
        ledger = tmp_path / "ledger.jsonl"
        _record(ledger, monkeypatch, chunk_id="ch01_chunk000",
                logical_id="logical-current")
        _record(ledger, monkeypatch, chunk_id="ch01_chunk001",
                logical_id="logical-legacy-ledger")
        _write_report(tmp_path, logical_id="logical-current")
        _write_report(tmp_path, chunk_id="ch01_chunk001", logical_id="")

        result = reconcile_usage_ledger(
            root=tmp_path, ledger_path=ledger,
            require_critic=True, require_identified_critic=True,
            critic_chunk_ids=["ch01_chunk000", "ch01_chunk001"],
        )
        assert result["ok"] is True
        assert result["critic_reports"] == 2
        assert result["critic_identified_reports"] == 1
        assert result["critic_covered"] == 1
        assert any("缺少 logical_call_id" in warning for warning in result["warnings"])

    def test_gate_scope_still_fails_when_identified_report_has_no_ledger(
            self, tmp_path, monkeypatch):
        ledger = tmp_path / "ledger.jsonl"
        _write_report(tmp_path, logical_id="logical-missing")
        monkeypatch.setenv("SAGATRANS_USAGE_LEDGER_PATH", str(ledger))

        result = reconcile_usage_ledger(
            root=tmp_path, ledger_path=ledger,
            require_critic=True, require_identified_critic=True,
            critic_chunk_ids=["ch01_chunk000"],
        )
        assert result["ok"] is False
        assert result["critic_identified_reports"] == 1
        assert result["critic_covered"] == 0
        assert "critic 账本覆盖率不足: 0/1" in " ".join(result["failures"])

    def test_manual_strict_mode_keeps_old_all_report_denominator(
            self, tmp_path, monkeypatch):
        ledger = tmp_path / "ledger.jsonl"
        _write_report(tmp_path, logical_id="")
        monkeypatch.setenv("SAGATRANS_USAGE_LEDGER_PATH", str(ledger))

        result = reconcile_usage_ledger(
            root=tmp_path, ledger_path=ledger, require_critic=True,
        )
        assert result["ok"] is False
        assert result["critic_reports"] == 1
        assert result["critic_identified_reports"] == 0


class TestReadmeGateContract:
    def test_readme_reports_nineteen_gates(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        assert "十四项" not in text
        assert "十九项" in text
        assert "gate（①–⑲ fail-closed）" in text
        assert "⑮" in text and "⑯" in text and "⑰" in text and "⑱" in text
        assert "⑲" in text

    def test_readme_documents_source_hash_and_init_reset(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        assert "source_sha256" in text
        assert "源文一旦变化" in text
        assert "smart-force" in text


def test_reference_agent_timestamps_are_naive_local():
    from src.agents.reference_agent import ReferenceAgent

    stamp = ReferenceAgent._now_iso()
    assert "T" in stamp
    assert "+" not in stamp and stamp[-6:-5] != "-"
