"""Round 170: annotation coverage is audited beyond the selected subset."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import src.rescue as rescue
from src.pipeline import run_final_gate
from src.reference_notes import (
    _annotated_occurrence_in_masked,
    extract_reference_note_candidates,
    materialize_reference_notes_outputs,
    materialize_reference_notes_text,
)
from tests.test_round119_final_gate import _CLEAN, _mk_project


ROOT = Path(__file__).resolve().parent.parent


def _annotation_project(tmp_path: Path, policy: str) -> Path:
    root = tmp_path / "project"
    (root / "input").mkdir(parents=True)
    (root / "output").mkdir(parents=True)
    (root / "db").mkdir(parents=True)
    (root / "input" / "book_profile.json").write_text(
        json.dumps({"footnote_policy": policy}, ensure_ascii=False),
        encoding="utf-8",
    )
    (root / "input" / "ch01.md").write_text(
        "The Ministry of Truth issued a bulletin.\n", encoding="utf-8")
    (root / "output" / "translated_full.md").write_text(
        "# 第一章\n\n真理部发布了公告。\n", encoding="utf-8")
    con = sqlite3.connect(root / "db" / "decision_db.sqlite")
    con.execute(
        "CREATE TABLE decision_db (id INTEGER PRIMARY KEY, source_key TEXT, "
        "translation TEXT, reason TEXT)")
    con.execute(
        "INSERT INTO decision_db VALUES (1, 'Ministry of Truth', '真理部', ?)",
        ("【来源】大洋国负责新闻与教育的机构。 | "
         "【策略】RETAIN_AND_ANNOTATE | 【依据】保留专名。",),
    )
    con.commit()
    con.close()
    return root


def test_inline_policy_never_receives_markdown_reference_notes(tmp_path: Path):
    root = _annotation_project(tmp_path, "inline")
    merged = root / "output" / "translated_full.md"
    before = merged.read_text(encoding="utf-8")
    report = materialize_reference_notes_outputs(
        project_root=root, output_dir=root / "output", apply=True)
    assert report["status"] == "skipped_by_policy"
    assert report["policy"] == "inline"
    assert report["inserted"] == 0
    assert merged.read_text(encoding="utf-8") == before


def test_interjection_rule_keeps_irish_surnames(tmp_path: Path):
    root = _annotation_project(tmp_path, "markdown_footnote")
    merged = "# 第一章\n\n奥布莱恩开口。唉呀我，他喊道。\n"
    (root / "input" / "ch01.md").write_text(
        "O’Brien spoke. Ah me, he cried.\n", encoding="utf-8")
    (root / "output" / "translated_full.md").write_text(
        merged, encoding="utf-8")
    reason = ("【来源】这是一个足够长的人物或感叹说明。 | "
              "【策略】RETAIN_AND_ANNOTATE | 【依据】保留考据。")
    con = sqlite3.connect(root / "db" / "decision_db.sqlite")
    con.execute("DELETE FROM decision_db")
    con.executemany(
        "INSERT INTO decision_db VALUES (?, ?, ?, ?)",
        [(1, "O’Brien", "奥布莱恩", reason),
         (2, "Ah me", "唉呀我", reason)],
    )
    con.commit()
    con.close()

    result = extract_reference_note_candidates(
        root / "db" / "decision_db.sqlite",
        project_root=root,
        merged_text=merged,
    )
    translations = {c["translation"] for c in result["candidates"]}
    assert translations == {"奥布莱恩"}
    assert result["skipped"].get("interjection") == 1


def test_gate_rejects_markdown_footnotes_when_profile_is_inline(tmp_path: Path):
    _mk_project(
        tmp_path,
        tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
        finals=[("ch01", "ch01_chunk000", _CLEAN)],
    )
    profile_path = tmp_path / "input" / "book_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile["footnote_policy"] = "inline"
    profile_path.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")

    result = run_final_gate(project_root=str(tmp_path))
    assert result["ok"] is False
    assert any("脚注制式与剖面策略不一致" in item
               for item in result["failures"])


def _missing_coverage_project(tmp_path: Path, max_notes: int = 400) -> None:
    merged = "# 第一章 起点\n\n阿尔法[^1]与贝塔。\n\n[^1]: 阿尔法说明。\n"
    _mk_project(
        tmp_path,
        tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
        finals=[("ch01", "ch01_chunk000", merged)],
        merged=merged,
    )
    profile_path = tmp_path / "input" / "book_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile["footnote_policy"] = "markdown_footnote"
    profile_path.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")

    db_path = tmp_path / "db" / "decision_db.sqlite"
    con = sqlite3.connect(db_path)
    con.execute("DROP TABLE decision_db")
    con.execute(
        "CREATE TABLE decision_db (id INTEGER PRIMARY KEY, source_key TEXT, "
        "translation TEXT, reason TEXT)")
    reason = ("【来源】这是一个足够长的测试考据说明。 | 【策略】RETAIN_AND_ANNOTATE | "
              "【依据】保留专名。")
    con.executemany(
        "INSERT INTO decision_db VALUES (?, ?, ?, ?)",
        [(1, "src", "阿尔法", reason),
         (2, "ch01_chunk000", "贝塔", reason)],
    )
    con.commit()
    con.close()

    merged_path = tmp_path / "output" / "translated_full.md"
    coverage_path = tmp_path / "output" / "reference_note_coverage.json"
    coverage_path.write_text(json.dumps({
        "status": "verified",
        "policy": "markdown_footnote",
        "merged_sha256_after": hashlib.sha256(
            merged_path.read_bytes()).hexdigest(),
        "inserted": 0,
        "existing": 1,
        "not_found": 0,
        "stats": {"selected": 2, "max_notes": max_notes},
        "inserted_evidence": [],
        "existing_evidence": [{
            "source": "src",
            "translation": "阿尔法",
            "note_id": "1",
        }],
    }, ensure_ascii=False), encoding="utf-8")


def test_gate_rejects_coverage_that_omits_an_eligible_decision(tmp_path: Path):
    _missing_coverage_project(tmp_path)
    result = run_final_gate(project_root=str(tmp_path))
    assert result["ok"] is False
    assert any("全量覆盖不足" in item and "贝塔" in item
               for item in result["failures"])


def test_gate_rejects_report_that_shrinks_max_notes(tmp_path: Path):
    _missing_coverage_project(tmp_path, max_notes=1)
    result = run_final_gate(project_root=str(tmp_path))
    assert result["ok"] is False
    assert any("max_notes 与固定契约不一致" in item
               for item in result["failures"])
    assert any("全量覆盖不足" in item and "贝塔" in item
               for item in result["failures"])


def test_registry_fingerprint_opens_decision_db_read_only(tmp_path: Path,
                                                          monkeypatch):
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    db_path = db_dir / "decision_db.sqlite"
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE entity_registry (canonical_name TEXT, source_names TEXT, "
        "variant_names TEXT, quarantined_names TEXT, pending_review INTEGER)")
    con.commit()
    con.close()

    captured = {}

    class _Cursor:
        def fetchone(self):
            return (1,)

        def fetchall(self):
            return []

    class _Conn:
        def execute(self, sql):
            return _Cursor()

        def close(self):
            return None

    def _connect(db_uri, **kwargs):
        captured["uri"] = db_uri
        captured["uri_mode"] = kwargs.get("uri")
        return _Conn()

    monkeypatch.setattr(rescue.sqlite3, "connect", _connect)
    rescue._entity_registry_digest(tmp_path)
    assert captured["uri"].startswith("file:")
    assert "mode=ro" in captured["uri"]
    assert captured["uri_mode"] is True


def test_reset_and_streaming_repairs_are_present_in_shell_contract():
    script = (ROOT / "scripts" / "translate_book.sh").read_text(encoding="utf-8")
    snapshot = script[script.index("run_log_snapshot="):script.index(
        "rm -rf \"$PROJECT_ROOT/db/workflow.db\"")]
    assert "if ! cp --" in snapshot
    assert "wc -c" in snapshot
    assert "快照字节数不一致" in snapshot
    assert "2> >(_stamp_stream" not in script


def test_nfkc_and_case_variant_existing_footnote_is_not_duplicated():
    manuscript = (
        "真部（MINITRUE）[^157]、和部与爱部。\n\n"
        "[^157]: 真理部的英文原名。\n"
    )
    occurrence = _annotated_occurrence_in_masked(
        manuscript, "真部（Minitrue）", {"157"})
    assert occurrence is not None
    assert occurrence["note_id"] == "157"

    result = materialize_reference_notes_text(
        manuscript,
        [{"source": "Minitrue", "translation": "真部（Minitrue）",
          "note": "真理部的原名。"}],
    )
    assert result["insertions"] == []
    assert result["existing_evidence"][0]["note_id"] == "157"
    assert result["text"] == manuscript


def test_nested_marker_before_parenthetical_alias_counts_as_existing():
    manuscript = (
        "《泰晤士报》[^42]（The Times）报道了此事。\n\n"
        "[^42]: 英国报纸。\n"
    )
    occurrence = _annotated_occurrence_in_masked(
        manuscript, "《泰晤士报》（The Times）", {"42"})
    assert occurrence is not None
    assert occurrence["note_id"] == "42"

    result = materialize_reference_notes_text(
        manuscript,
        [{"source": "The Times", "translation": "《泰晤士报》（The Times）",
          "note": "英国报纸。"}],
    )
    assert result["insertions"] == []
    assert result["text"] == manuscript


def test_nfkc_fallback_never_inserts_inside_footnote_definition():
    manuscript = (
        "# 第一章\n\n思想犯被带走。\n\n"
        "[^10]: 奥威尔《1984》中的秘密警察组织，负责监控和惩罚思想犯罪。\n"
    )
    result = materialize_reference_notes_text(
        manuscript,
        [{"source": "thoughtcrime", "translation": "思想犯",
          "note": "大洋国罪名。"}],
    )
    assert len(result["insertions"]) == 1
    body, definition = result["text"].split("[^10]:", 1)
    assert "思想犯[^ref-0001]被带走" in body
    assert "思想犯[^ref-0001]罪" not in definition
