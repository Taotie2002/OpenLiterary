"""Round 165: chapter IDs are reusable; task source bytes are the authority."""
from __future__ import annotations

import json
import importlib.util
import sqlite3
from pathlib import Path

from src.artifact_freshness import (
    decision_source_freshness,
    profile_source_freshness,
    workflow_source_freshness,
)
from src.core.scheduler import TaskScheduler, TaskState
from src.style_profiler import bind_profile_source_inputs


_REPAIR_SPEC = importlib.util.spec_from_file_location(
    "round165_repair",
    Path(__file__).resolve().parents[1] / "scripts" / "repair_book_identity_contamination.py",
)
repair = importlib.util.module_from_spec(_REPAIR_SPEC)
assert _REPAIR_SPEC.loader is not None
_REPAIR_SPEC.loader.exec_module(repair)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _mark_completed(scheduler: TaskScheduler, chunk_id: str) -> None:
    scheduler.conn.execute(
        "UPDATE chunk_tasks SET state = ? WHERE chunk_id = ?",
        (TaskState.COMPLETED.value, chunk_id),
    )
    scheduler.conn.commit()


def _row(scheduler: TaskScheduler, chunk_id: str):
    return scheduler.conn.execute(
        "SELECT text_content, source_sha256, state FROM chunk_tasks WHERE chunk_id = ?",
        (chunk_id,),
    ).fetchone()


def test_changed_source_resets_completed_slot_without_force(tmp_path: Path):
    scheduler = TaskScheduler(db_path=str(tmp_path / "db" / "workflow.db"))
    first = ["old book chunk zero", "old book chunk one"]
    result = scheduler.init_chapter_tasks("ch01", first)
    assert result["inserted"] == 2
    _mark_completed(scheduler, "ch01_chunk000")
    _mark_completed(scheduler, "ch01_chunk001")

    replacement = ["new book chunk zero"]
    result = scheduler.init_chapter_tasks("ch01", replacement)

    # Only reusable IDs participate in source comparison; the now-absent 001
    # slot is handled by the orphan sweep below.
    assert result["source_changed"] == ["ch01_chunk000"]
    assert result["orphans_removed"] == ["ch01_chunk001"]
    text, digest, state = _row(scheduler, "ch01_chunk000")
    assert text == replacement[0]
    assert len(digest) == 64
    assert state == TaskState.PENDING.value
    assert _row(scheduler, "ch01_chunk001") is None


def test_unchanged_completed_slot_is_preserved_even_with_force(tmp_path: Path):
    scheduler = TaskScheduler(db_path=str(tmp_path / "db" / "workflow.db"))
    chunks = ["same source"]
    scheduler.init_chapter_tasks("ch02", chunks)
    _mark_completed(scheduler, "ch02_chunk000")

    ordinary = scheduler.init_chapter_tasks("ch02", chunks)
    assert ordinary["skipped"] == 1
    assert _row(scheduler, "ch02_chunk000")[2] == TaskState.COMPLETED.value

    forced = scheduler.init_chapter_tasks("ch02", chunks, force=True)
    assert forced["preserved_completed"] == 1
    assert forced["source_changed"] == []
    assert _row(scheduler, "ch02_chunk000")[2] == TaskState.COMPLETED.value


def test_workflow_source_freshness_detects_reused_ids_and_extra_chapters(tmp_path: Path):
    root = tmp_path
    _write(root / "input" / "ch01.md", "alpha scene")
    _write(root / "input" / "ch02.md", "beta scene")
    db = root / "db" / "workflow.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db))
    try:
        con.execute(
            "CREATE TABLE chunk_tasks (chunk_id TEXT PRIMARY KEY, chapter_id TEXT, "
            "text_content TEXT, source_sha256 TEXT, state TEXT)"
        )
        con.executemany(
            "INSERT INTO chunk_tasks VALUES (?, ?, ?, ?, ?)",
            [
                ("ch01_chunk000", "ch01", "old book imprint", "", "COMPLETED"),
                ("ch02_chunk000", "ch02", "beta scene", "", "COMPLETED"),
                ("ch03_chunk000", "ch03", "old book residue", "", "COMPLETED"),
            ],
        )
        con.commit()
    finally:
        con.close()

    result = workflow_source_freshness(db, root / "input", soft_limit=1000, hard_limit=2500)
    assert result["ok"] is False
    assert result["status"] == "stale"
    assert "chunk_source_mismatch" in result["reasons"]
    assert "workflow_extra_chapters" in result["reasons"]
    assert result["details"]["extra_chapters"] == ["ch03"]
    assert [x["chunk_id"] for x in result["details"]["mismatched_chunks"]] == [
        "ch01_chunk000"
    ]


def test_workflow_source_freshness_detects_stale_source_hash(tmp_path: Path):
    root = tmp_path
    _write(root / "input" / "ch01.md", "alpha scene")
    db = root / "db" / "workflow.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db))
    try:
        con.execute(
            "CREATE TABLE chunk_tasks (chunk_id TEXT PRIMARY KEY, chapter_id TEXT, "
            "text_content TEXT, source_sha256 TEXT, state TEXT)"
        )
        con.execute(
            "INSERT INTO chunk_tasks VALUES (?, ?, ?, ?, ?)",
            ("ch01_chunk000", "ch01", "alpha scene", "0" * 64, "COMPLETED"),
        )
        con.commit()
    finally:
        con.close()

    result = workflow_source_freshness(
        db, root / "input", soft_limit=1000, hard_limit=2500)
    assert result["ok"] is False
    assert result["status"] == "stale"
    assert "chunk_source_mismatch" in result["reasons"]
    assert [x["reason"] for x in result["details"]["mismatched_chunks"]] == [
        "source_hash_stale"
    ]


def test_decision_source_freshness_rejects_cross_book_rows(tmp_path: Path):
    root = tmp_path
    _write(root / "input" / "ch01.md", "Paul crossed the sand.")
    db = root / "db" / "decision_db.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db))
    try:
        con.execute(
            "CREATE TABLE decision_db (id INTEGER PRIMARY KEY, source_key TEXT, "
            "translation TEXT)"
        )
        con.executemany(
            "INSERT INTO decision_db (id, source_key, translation) VALUES (?, ?, ?)",
            [
                (1, "Paul", "保罗"),
                (2, "Mr. Hyde", "海德先生"),
            ],
        )
        con.commit()
    finally:
        con.close()

    result = decision_source_freshness(db, root / "input")
    assert result["ok"] is False
    assert result["actual"] == {"decisions": 2, "absent": 1}
    assert result["details"]["absent"][0]["id"] == 2


def test_decision_source_freshness_normalizes_smart_punctuation(tmp_path: Path):
    root = tmp_path
    _write(root / "input" / "ch01.md", "The Baron’s voice was cold.")
    db = root / "db" / "decision_db.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db))
    try:
        con.execute(
            "CREATE TABLE decision_db (id INTEGER PRIMARY KEY, source_key TEXT, "
            "translation TEXT)"
        )
        con.execute(
            "INSERT INTO decision_db (id, source_key, translation) VALUES (?, ?, ?)",
            (1, "The Baron's voice", "男爵的声音"),
        )
        con.commit()
    finally:
        con.close()

    result = decision_source_freshness(db, root / "input")
    assert result["ok"] is True
    assert result["status"] == "fresh"


def test_jekyll_marker_uses_word_boundaries():
    assert repair._has_marker("Mr. Hyde") is True
    assert repair._has_marker("aldehydes and acids") is False
    assert repair._has_marker("careworn expression") is False
    assert repair._has_marker("厄特森先生") is True


def test_registry_plan_keeps_legitimate_chinese_alias(tmp_path: Path):
    db = tmp_path / "decision_db.sqlite"
    con = sqlite3.connect(str(db))
    try:
        con.execute(
            "CREATE TABLE entity_registry ("
            "id INTEGER PRIMARY KEY, canonical_name TEXT, source_names TEXT, "
            "variant_names TEXT, context_names TEXT, quarantined_names TEXT, "
            "review_reason TEXT, first_seen_chunk TEXT)"
        )
        con.executemany(
            "INSERT INTO entity_registry VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "保罗·厄崔迪", '["Paul Atreides"]', '["保罗"]', "[]",
                 "[]", "", "ch01_chunk001"),
                (2, "厄特森先生", '["Mr. Utterson"]', "[]", "[]",
                 "[]", "", "ch02_chunk000"),
            ],
        )
        con.commit()
    finally:
        con.close()

    plan = repair._registry_plan(db, [], [])
    assert [row["id"] for row in plan["delete"]] == [2]
    assert plan["clean"] == []


def test_sampled_profile_binds_every_current_chapter_hash(tmp_path: Path):
    _write(tmp_path / "input" / "ch01.md", "first chapter")
    _write(tmp_path / "input" / "ch02.md", "second chapter")
    profile = {"generation": {"model": "sample-model"}}

    bind_profile_source_inputs(profile, tmp_path / "input")

    assert set(profile["generation"]["inputs"]["chapters"]) == {"ch01", "ch02"}
    assert profile_source_freshness(profile, tmp_path)["ok"] is True
