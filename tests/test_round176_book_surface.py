"""Round 176: deterministic reader-facing book-surface contract."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.book_surface import (
    audit_book_surface,
    build_source_glossary,
    build_title_contract,
    extract_title_parts,
    heading_from_contract,
    rebuild_title_contract,
    repair_book_surface,
    title_contract_is_current,
    verify_book_surface_report,
    write_title_contract,
)


ROOT = Path(__file__).resolve().parent.parent


def _markdown(title: str, body: str = "正文中文。") -> str:
    return f"# {title}\n\n{body}\n"


def _mk_project(tmp_path: Path, chapters: dict[str, str],
                merged: str = "") -> Path:
    root = tmp_path / "project"
    (root / "input").mkdir(parents=True)
    (root / "output").mkdir(parents=True)
    (root / "db").mkdir(parents=True)
    for chapter_id, text in chapters.items():
        (root / "input" / f"{chapter_id}.md").write_text(text, encoding="utf-8")
    (root / "input" / "book_profile.json").write_text(
        json.dumps({"title_zh": "测试书名"}, ensure_ascii=False), encoding="utf-8")
    if merged:
        (root / "output" / "translated_full.md").write_text(merged, encoding="utf-8")
    return root


def _write_decision_db(root: Path, canonical: str = "温斯顿·史密斯") -> None:
    conn = sqlite3.connect(root / "db" / "decision_db.sqlite")
    conn.execute("CREATE TABLE decision_db (source_key TEXT, translation TEXT)")
    conn.execute("CREATE TABLE entity_registry (canonical_name TEXT, source_names TEXT)")
    conn.execute("INSERT INTO entity_registry VALUES (?, ?)",
                 (canonical, json.dumps(["Winston Smith"], ensure_ascii=False)))
    conn.commit()
    conn.close()


def _findings(report: dict, kind: str) -> list[dict]:
    return [item for item in report.get("findings") or []
            if item.get("kind") == kind]


def test_moby_subtitle_extraction_never_swallows_first_sentence():
    parts = extract_title_parts(
        "# I\n\nI\n\nLoomings\n\nCall me Ishmael. Some years ago, never mind how long.")
    assert parts["source_title"] == "I"
    assert parts["subtitle_source"] == "Loomings"
    assert parts["body_excerpt"].startswith("Call me Ishmael")


def test_front_matter_and_numbered_question_title(tmp_path: Path):
    root = _mk_project(tmp_path, {
        "ch01": "# Imprint\n\nThis ebook is a production note.\n",
        "ch02": "# Etymology\n\nA late usher supplied this.\n",
        "ch03": "# Extracts\n\n quotations.\n",
        "ch04": "# Chapter 2\n\nIn token\n\nOf my admiration for his genius\n\nThis book is inscribed\n",
        "ch05": "# Epilogue\n\nThe drama is done.\n",
        "ch06": "# CV\n\nCV\n\nDoes the Whale’s Magnitude Diminish?—Will He Perish?\n\nBody.\n",
    })
    (root / "output" / "ch06").mkdir()
    (root / "output" / "ch06" / "ch06_chunk000_final.json").write_text(
        json.dumps({"text": "# CV\n\nCV\n\n鲸鱼的体量是否会缩小？——他是否会消亡？\n\n正文。"},
                   ensure_ascii=False), encoding="utf-8")
    result = rebuild_title_contract(root)
    chapters = result["contract"]["chapters"]
    assert chapters["ch01"]["title_zh"] == "版权页"
    assert chapters["ch02"]["title_zh"] == "词源"
    assert chapters["ch03"]["title_zh"] == "摘录"
    assert chapters["ch04"]["title_zh"] == "题献"
    assert chapters["ch05"]["numbered"] is False
    assert chapters["ch05"]["heading_auto"] == "尾声（Epilogue）"
    assert "鲸鱼的体量是否会缩小" in chapters["ch06"]["heading_auto"]
    assert result["body_without_zh"] == []


def test_title_contract_becomes_stale_when_chapter_source_changes(tmp_path: Path):
    root = _mk_project(tmp_path, {"ch01": "# Loomings\n\nCall me Ishmael.\n"})
    contract = build_title_contract(root)
    chapters = contract["chapters"]
    chapters["ch01"]["title_zh"] = "海市蜃楼"
    chapters["ch01"]["heading_auto"] = "第一章 海市蜃楼（Loomings）"
    write_title_contract(root, contract)
    assert title_contract_is_current(root)
    assert heading_from_contract(root, "ch01") == "第一章 海市蜃楼（Loomings）"
    (root / "input" / "ch01.md").write_text(
        "# Loomings\n\nChanged source.\n", encoding="utf-8")
    assert not title_contract_is_current(root)
    assert heading_from_contract(root, "ch01") is None


def test_translate_mode_does_not_seed_titles_from_previous_book_output(
        tmp_path: Path, monkeypatch):
    root = _mk_project(tmp_path, {
        "ch01": "# A New Book Chapter\n\nThe new source begins.\n",
    })
    (root / "output" / "ch01").mkdir()
    (root / "output" / "ch01" / "ch01_chunk000_final.json").write_text(
        json.dumps({"text": "# 第一章 旧书标题\n\n旧书正文。"},
                   ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(
        "src.book_surface._bs_translate_titles_with_llm", lambda entries: {})
    contract = build_title_contract(root, translate=True)
    assert contract["chapters"]["ch01"]["title_zh"] == ""
    assert contract["chapters"]["ch01"].get("title_strategy") != "existing_final_seed"


def test_named_title_without_chinese_is_a_contract_blocker(tmp_path: Path):
    root = _mk_project(tmp_path, {
        "ch01": "# Story of the Door\n\nMr. Utterson walked.\n",
    }, merged="# 第一章（Story of the Door）\n\n厄特森先生散步。\n")
    contract = build_title_contract(root)
    write_title_contract(root, contract)
    report = audit_book_surface(root, write=True)
    blocking = _findings(report, "title_contract_incomplete")
    assert blocking and blocking[0]["chapter_ids"] == ["ch01"]
    assert report["status"] == "failed"


def test_contract_title_keeps_legitimate_internal_punctuation(tmp_path: Path):
    root = _mk_project(tmp_path, {"ch01": "# L\n\nBody.\n"})
    (root / "output" / "ch01").mkdir()
    (root / "output" / "ch01" / "ch01_chunk000_final.json").write_text(
        json.dumps({"text": "# 第五十章 亚哈的艇与船员。费达拉\n\n正文。"},
                   ensure_ascii=False), encoding="utf-8")
    contract = build_title_contract(root)
    write_title_contract(root, contract)
    heading = contract["chapters"]["ch01"]["heading_auto"]
    assert "。" in heading
    (root / "output" / "translated_full.md").write_text(
        f"# {heading}\n\n正文。\n", encoding="utf-8")
    report = audit_book_surface(root, write=True)
    assert _findings(report, "heading_punctuation") == []
    assert report["status"] == "verified"


def test_footnote_far_anchor_mismatch_repairs_only_wrong_reference(tmp_path: Path):
    text = (
        "# 第一章 测试\n\n"
        "他抵达一号空降场[^5]。\n\n"
        "无关段落一。\n\n无关段落二。\n\n无关段落三。\n\n无关段落四。\n\n"
        "日期是1984年4月4日[^5]。\n\n"
        "[^5]: **一号空降场**：伦敦外围供飞行器起降的场地。\n"
    )
    root = _mk_project(tmp_path, {"ch01": "# 第一章 测试\n\n正文。\n"}, merged=text)
    audit = audit_book_surface(root, write=True)
    mismatches = _findings(audit, "footnote_anchor_mismatch")
    assert len(mismatches) == 1
    assert mismatches[0]["remove_refs"][0]["line"] == 13

    repaired = repair_book_surface(root, apply=True)
    merged = (root / "output" / "translated_full.md").read_text(encoding="utf-8")
    assert "一号空降场[^5]" in merged
    assert "1984年4月4日[^5]" not in merged
    assert repaired["changed"] is True
    assert repaired["before_sha256"] != repaired["after_sha256"]
    assert Path(repaired["backup_path"]).exists()
    assert audit_book_surface(root, write=True)["status"] == "verified"


def test_legal_repeated_footnote_is_not_deleted(tmp_path: Path):
    text = (
        "# 第一章 测试\n\n"
        "那头鲸[^109]漂在船边。\n"
        "他们又靠近那头鲸[^109]。\n\n"
        "[^109]: **鲸**：一头未经捕猎便死在海上、任由无人认领的鲸尸。\n"
    )
    root = _mk_project(tmp_path, {"ch01": "# 第一章 测试\n\n正文。\n"}, merged=text)
    report = audit_book_surface(root, write=True)
    assert _findings(report, "footnote_anchor_mismatch") == []
    assert text.count("[^109]") == 3


def test_inline_note_conversion_is_complete_and_idempotent(tmp_path: Path):
    text = (
        "# 第一章 测试\n\n"
        "这是正文。【这是一条真正的译注，应当转换为编号脚注。】\n\n"
        "【后来版本：这是被引用的诗节，不是译注。】\n"
    )
    root = _mk_project(tmp_path, {"ch01": "# 第一章 测试\n\n正文。\n"}, merged=text)
    audit = audit_book_surface(root, write=True)
    assert len(_findings(audit, "inline_note_carrier")) == 1
    repaired = repair_book_surface(root, apply=True)
    merged = (root / "output" / "translated_full.md").read_text(encoding="utf-8")
    assert "【这是一条真正的译注" not in merged
    assert "[^surface_inline_001]" in merged
    assert "【后来版本：" in merged
    assert repaired["unresolved"] == []
    second = repair_book_surface(root, apply=True)
    assert second["changed"] is False
    assert audit_book_surface(root, write=True)["status"] == "verified"


def test_book_title_and_contract_headings_are_repaired_from_evidence(tmp_path: Path):
    root = _mk_project(tmp_path, {
        "ch01": "# Story of the Door\n\nMr. Utterson walked.\n",
    })
    (root / "output" / "ch01").mkdir()
    (root / "output" / "ch01" / "ch01_chunk000_final.json").write_text(
        json.dumps({"text": "# 第一章 门的故事\n\n厄特森先生散步。"},
                   ensure_ascii=False), encoding="utf-8")
    contract = build_title_contract(root)
    write_title_contract(root, contract)
    merged = (
        "# Strange Case of Dr. Jekyll and Mr. Hyde\n\n"
        "# 第一章（Story of the Door）\n\n厄特森先生散步。\n"
    )
    (root / "output" / "translated_full.md").write_text(merged, encoding="utf-8")
    audit = audit_book_surface(root, write=True)
    assert _findings(audit, "book_title_latin")
    assert _findings(audit, "heading_contract_mismatch")
    repair_book_surface(root, apply=True)
    fixed = (root / "output" / "translated_full.md").read_text(encoding="utf-8")
    assert "# 测试书名" in fixed
    assert "第一章 门的故事（Story of the Door）" in fixed
    assert audit_book_surface(root, write=True)["status"] == "verified"


def test_name_separator_variant_is_repaired_from_registry(tmp_path: Path):
    root = _mk_project(tmp_path, {"ch01": "# 第一章 测试\n\n正文。\n"},
                       merged="# 第一章 测试\n\n温斯顿史密斯进门。温斯顿史密斯坐下。\n")
    _write_decision_db(root)
    audit = audit_book_surface(root, write=True)
    variants = _findings(audit, "name_separator_variant")
    assert len(variants) == 1 and variants[0]["count"] == 2
    repair_book_surface(root, apply=True)
    merged = (root / "output" / "translated_full.md").read_text(encoding="utf-8")
    assert "温斯顿·史密斯" in merged
    assert "温斯顿史密斯" not in merged


def test_source_glossary_extracts_epub_definitions_and_audits_binding(
        tmp_path: Path):
    root = _mk_project(tmp_path, {"ch01": "# 第一章 测试\n\n正文。\n"},
                       merged="# 第一章 测试\n\n正文。\n")
    epub = root / "book.epub"
    with zipfile.ZipFile(epub, "w") as archive:
        archive.writestr("OPS/glossary.xhtml", (
            "<html><body>"
            "<p>KANLY: formal feud or vendetta under the rules of the Great Convention.</p>"
            "<p>CHOAM: Combine Honnete Ober Advancer Mercantiles, the great trading combine.</p>"
            "<p>FREMEN: the free tribes of the desert planet Arrakis.</p>"
            "<p>SIETCH: a Fremen desert stronghold hidden among the rocks.</p>"
            "<p>STILLSUIT: a full-body garment that recycles the wearer's moisture.</p>"
            "<p>ORNITHOPTER: a wing-flapping aircraft used for desert travel.</p>"
            "</body></html>"
        ))
    result = build_source_glossary(root, source_path=epub, apply=True)
    assert result["entries"] == 6
    glossary = json.loads((root / "input" / "source_glossary.json").read_text(
        encoding="utf-8"))
    assert {"KANLY", "CHOAM"} <= {item["term"] for item in glossary["entries"]}

    conn = sqlite3.connect(root / "db" / "decision_db.sqlite")
    conn.execute("CREATE TABLE decision_db (source_key TEXT, translation TEXT)")
    conn.execute("CREATE TABLE entity_registry (canonical_name TEXT, source_names TEXT)")
    conn.execute("INSERT INTO decision_db VALUES ('KANLY', '卡恩莱')")
    conn.commit()
    conn.close()
    report = audit_book_surface(root, write=True)
    missing = _findings(report, "source_glossary_translation_missing")
    assert any(item["canonical"] == "卡恩莱" for item in missing)


def test_report_hash_binding_rejects_changed_merged(tmp_path: Path):
    root = _mk_project(tmp_path, {"ch01": "# 第一章 测试\n\n正文。\n"},
                       merged="# 第一章 测试\n\n正文。\n")
    audit = audit_book_surface(root, write=True)
    assert audit["status"] == "verified"
    verified = verify_book_surface_report(root)
    assert verified["ok"] is True
    (root / "output" / "translated_full.md").write_text(
        "# 第一章 测试\n\n改写后的正文。\n", encoding="utf-8")
    stale = verify_book_surface_report(root)
    assert stale["ok"] is False
    assert any("merged SHA256" in item for item in stale["failures"])


def test_missing_surface_report_fails_closed(tmp_path: Path):
    root = _mk_project(tmp_path, {"ch01": "# 第一章 测试\n\n正文。\n"},
                       merged="# 第一章 测试\n\n正文。\n")
    result = verify_book_surface_report(root)
    assert result["ok"] is False
    assert "报告缺失" in result["failures"][0]


def test_lock_rules_and_production_wiring():
    from src.main import _command_needs_lock

    assert _command_needs_lock(
        "title-contract", SimpleNamespace(apply=True, translate=False))
    assert _command_needs_lock(
        "title-contract", SimpleNamespace(apply=False, translate=True))
    assert not _command_needs_lock(
        "book-surface-audit", SimpleNamespace(apply=False, translate=False))
    script = (ROOT / "scripts" / "translate_book.sh").read_text(encoding="utf-8")
    assert "SAGATRANS_REQUIRE_BOOK_SURFACE=1" in script
    assert script.index("title-contract --apply --translate") < script.index(
        'run_all_chapters "${chapter_files[@]}"')
    assert script.index("proofread --apply") < script.index(
        "book-surface-repair --apply") < script.index("--stage book-surface-repair")
    builder = (ROOT / "scripts" / "build_integrated.py").read_text(encoding="utf-8")
    assert "src.book_surface" in builder and "book_surface.py" in builder


def test_repair_backup_hash_and_idempotence_on_heading_only(tmp_path: Path):
    root = _mk_project(tmp_path, {"ch01": "# Story of the Door\n\nBody.\n"})
    (root / "output" / "ch01").mkdir()
    (root / "output" / "ch01" / "ch01_chunk000_final.json").write_text(
        json.dumps({"text": "# 第一章 门的故事\n\n正文。"}, ensure_ascii=False),
        encoding="utf-8")
    contract = build_title_contract(root)
    write_title_contract(root, contract)
    original = "# 第一章（Story of the Door）\n\n正文。\n"
    (root / "output" / "translated_full.md").write_text(original, encoding="utf-8")
    first = repair_book_surface(root, apply=True)
    assert first["changed"] is True
    assert first["before_sha256"] == hashlib.sha256(original.encode()).hexdigest()
    assert first["before_sha256"] != first["after_sha256"]
    second = repair_book_surface(root, apply=True)
    assert second["changed"] is False
