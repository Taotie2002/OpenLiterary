"""Round 169: preserve EPUB Part hierarchy and identify ledger rows by call ID."""
from __future__ import annotations

import json
from pathlib import Path

from src.book_lint import chapter_heading
from src.splitters import (
    _audit_chapter_structure,
    _build_chapter_structure_manifest,
    run_conversion_audit,
)
from src.usage_ledger import record_llm_call, reconcile_usage_ledger, usage_scope


def _chapter(root: Path, chapter_id: str, source_h1: str, translated_h1: str) -> None:
    (root / "input").mkdir(parents=True, exist_ok=True)
    out_dir = root / "output" / chapter_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (root / "input" / f"{chapter_id}.md").write_text(
        f"{source_h1}\n\nSource text.\n", encoding="utf-8")
    (out_dir / f"{chapter_id}_chunk000_final.json").write_text(
        json.dumps({"text": f"{translated_h1}\n\n译文。"}, ensure_ascii=False),
        encoding="utf-8")


def test_structure_manifest_keeps_duplicate_leaf_titles_unique(tmp_path):
    _chapter(tmp_path, "ch01", "# Chapter 1", "# 第一章")
    _chapter(tmp_path, "ch02", "# Chapter 1", "# 第一章")
    manifest = {
        "chapter_paths": {
            "ch01": ["Part One"],
            "ch02": ["Part Two"],
        },
    }
    (tmp_path / "input" / "chapter_structure.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    first = chapter_heading(tmp_path, "ch01")
    second = chapter_heading(tmp_path, "ch02")
    assert first == "第一部 第一章（Chapter 1）"
    assert second == "第二部 第一章（Chapter 1）"
    assert first != second


def test_legacy_duplicate_headings_infer_part_resets(tmp_path):
    _chapter(tmp_path, "ch01", "# Chapter 1", "# 第一章")
    _chapter(tmp_path, "ch02", "# Chapter 2", "# 第二章")
    _chapter(tmp_path, "ch03", "# Chapter 1", "# 第一章")

    headings = [chapter_heading(tmp_path, f"ch{i:02d}") for i in (1, 2, 3)]
    assert headings == [
        "第一部 第一章（Chapter 1）",
        "第一部 第二章（Chapter 2）",
        "第二部 第一章（Chapter 1）",
    ]
    assert len(set(headings)) == 3


def test_conversion_audit_blocks_loss_of_parent_part_hierarchy(tmp_path):
    chapters = [
        ("ch01", "# Chapter 1\n\nA"),
        ("ch02", "# Chapter 1\n\nB"),
    ]
    missing = _audit_chapter_structure(chapters, None)
    assert missing["ok"] is False
    assert missing["missing_structure_for"] == ["ch01", "ch02"]

    manifest = _build_chapter_structure_manifest(
        chapters,
        {"ch01": ["Part One"], "ch02": ["Part Two"]},
        source_path="book.epub",
    )
    result = run_conversion_audit(
        {}, chapters, [], tmp_path / "conversion_audit.md",
        chapter_structure=manifest)
    assert manifest["complete"] is True
    assert result["ok"] is True
    assert result["structure"]["ok"] is True


def test_reconcile_uses_unique_logical_id_without_chunk_attribution(
        tmp_path, monkeypatch):
    ledger = tmp_path / "output" / "ledger" / "llm_calls.jsonl"
    monkeypatch.setenv("SAGATRANS_USAGE_LEDGER_PATH", str(ledger))
    monkeypatch.setenv("SAGATRANS_USAGE_LEDGER_ALLOW_DETACHED", "1")
    logical_id = "systemone-consolidate-without-chunk"
    with usage_scope(stage="AUDITING", logical_call_id=logical_id):
        record_llm_call(
            backend="typesafe_system_one", provider="moark", model="d3-flash",
            input_tokens=321, output_tokens=0, status="ok",
        )

    report = tmp_path / "output" / "ch11" / "ch11_chunk002_critic_report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({
        "_backend_path": "jev",
        "_backend_diagnostics": {
            "provider": "moark",
            "model": "d3-flash",
            "input_tokens": 321,
            "output_tokens": 0,
            "logical_call_id": logical_id,
        },
    }, ensure_ascii=False), encoding="utf-8")

    result = reconcile_usage_ledger(
        root=tmp_path, ledger_path=ledger, chunk_id="ch11_chunk002",
        require_critic=True)
    assert result["ok"] is True
    assert result["critic_covered"] == 1
    assert result["critic_mismatches"] == []
