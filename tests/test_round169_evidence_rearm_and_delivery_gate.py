"""Round 169: stale-evidence PF rearm and all-state delivery closure."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from src.core.decision_engine import query_reviewable_entities
from src.core.scheduler import TaskScheduler
from src.pipeline import TranslationPipeline, consolidate_dirty_chapters
from src.rescue import append_rescue_event, latest_events_by_chunk


ROOT = Path(__file__).resolve().parent.parent


def _registry_conn(rows):
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE entity_registry ("
        "canonical_name TEXT, source_names TEXT, variant_names TEXT, "
        "quarantined_names TEXT, pending_review INTEGER)")
    for canonical, aliases in rows:
        conn.execute(
            "INSERT INTO entity_registry VALUES (?, ?, '[]', '[]', 0)",
            (canonical, json.dumps(aliases, ensure_ascii=False)),
        )
    conn.commit()
    return conn


def _manual_aliases(conn, canonical):
    for row in query_reviewable_entities(conn, for_hard_injection=True):
        if row[0] == canonical:
            return json.loads(row[1])
    return []


def test_exact_alias_with_multiple_owners_is_never_a_hard_constraint():
    conn = _registry_conn([
        ("真理部", ["Ministry"]),
        ("和平部", ["Ministry"]),
    ])
    assert _manual_aliases(conn, "真理部") == []
    assert _manual_aliases(conn, "和平部") == []


def test_containment_shadow_is_source_aware_not_global():
    conn = _registry_conn([
        ("真理部", ["Ministry"]),
        ("和平部", ["Ministry of Peace"]),
    ])
    nested = query_reviewable_entities(
        conn, source_text="The Ministry of Peace issued a bulletin.")
    truth_nested = json.loads(next(r[1] for r in nested if r[0] == "真理部"))
    assert "Ministry" not in truth_nested

    standalone = query_reviewable_entities(
        conn, source_text="Ministry agents watched the corridor.")
    truth_standalone = json.loads(
        next(r[1] for r in standalone if r[0] == "真理部"))
    assert truth_standalone == ["Ministry"]


def _rescue_pipeline(tmp_path):
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True)
    decision = sqlite3.connect(str(db_dir / "decision_db.sqlite"))
    decision.execute(
        "CREATE TABLE entity_registry ("
        "canonical_name TEXT, source_names TEXT, variant_names TEXT, "
        "quarantined_names TEXT, pending_review INTEGER)")
    decision.execute(
        "INSERT INTO entity_registry VALUES (?, ?, '[]', '[]', 0)",
        ("和平部", json.dumps(["Ministry of Peace"], ensure_ascii=False)),
    )
    decision.commit()
    decision.close()

    pipeline = TranslationPipeline.__new__(TranslationPipeline)
    pipeline.chapter_id = "ch04"
    pipeline._root_dir = tmp_path
    pipeline.output_dir = tmp_path / "output" / "ch04"
    pipeline.output_dir.mkdir(parents=True)
    pipeline.scheduler = TaskScheduler(db_path=str(db_dir / "workflow.db"))
    pipeline.scheduler.conn.execute(
        "INSERT INTO chunk_tasks "
        "(chunk_id, chapter_id, text_content, state, retries, last_error, "
        " rescue_attempts, pf_requeues) "
        "VALUES ('ch04_chunk010', 'ch04', ?, 'PERMANENTLY_FAILED', 0, ?, 2, 1)",
        ("The Ministry of Peace issued a bulletin.",
         "[STAGNATION] identical reject reason"),
    )
    pipeline.scheduler.conn.commit()
    for suffix, payload in {
        "raw": {"text": "和平部发布公告。"},
        "literary": {"text": "和平部发布了一份公告。"},
        "final": {"text": "和平部发布了一份公告。"},
        "critic_report": {"_backend_path": "jev", "scores": {"literal": 9.5}},
    }.items():
        (pipeline.output_dir / f"ch04_chunk010_{suffix}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return pipeline


def _checkpoint_failure(pipeline, task):
    append_rescue_event(pipeline._root_dir, {
        "chunk_id": "ch04_chunk010",
        "failure_class": "quality",
        "reason": "[STAGNATION] identical reject reason",
        "action": "quarantine",
        "result": "quarantined",
        "evidence_fingerprint": pipeline._rescue_fingerprint(task),
    })


def test_pf_rearms_once_after_registry_evidence_changes(tmp_path):
    pipeline = _rescue_pipeline(tmp_path)
    task = pipeline.scheduler.get_task("ch04_chunk010")
    _checkpoint_failure(pipeline, task)

    assert pipeline._auto_rescue_existing_failures() == 0
    assert pipeline.scheduler.get_task("ch04_chunk010")["state"] == "PERMANENTLY_FAILED"

    conn = sqlite3.connect(str(tmp_path / "db" / "decision_db.sqlite"))
    conn.execute(
        "UPDATE entity_registry SET source_names=? WHERE canonical_name='和平部'",
        (json.dumps(["Ministry of Peace", "the Peace Ministry"],
                    ensure_ascii=False),),
    )
    conn.commit()
    conn.close()

    assert pipeline._auto_rescue_existing_failures() == 1
    row = pipeline.scheduler.get_task("ch04_chunk010")
    assert row["state"] == "DIRTY"
    assert row["rescue_stage"] == "AUDITING"
    event = latest_events_by_chunk(tmp_path)["ch04_chunk010"]
    assert event["action"] == "evidence_rearm"
    assert event["result"] == "queued"


def test_same_evidence_does_not_rearm_twice(tmp_path):
    pipeline = _rescue_pipeline(tmp_path)
    task = pipeline.scheduler.get_task("ch04_chunk010")
    _checkpoint_failure(pipeline, task)
    pipeline.scheduler.conn.execute(
        "UPDATE chunk_tasks SET rescue_attempts=0, pf_requeues=0 "
        "WHERE chunk_id='ch04_chunk010'")
    pipeline.scheduler.conn.commit()
    assert pipeline._auto_rescue_existing_failures() == 1

    pipeline.scheduler.conn.execute(
        "UPDATE chunk_tasks SET state='PERMANENTLY_FAILED', rescue_attempts=2, "
        "pf_requeues=1 WHERE chunk_id='ch04_chunk010'")
    pipeline.scheduler.conn.commit()
    failed_again = pipeline.scheduler.get_task("ch04_chunk010")
    _checkpoint_failure(pipeline, failed_again)

    assert pipeline._auto_rescue_existing_failures() == 0
    assert pipeline.scheduler.get_task("ch04_chunk010")["state"] == "PERMANENTLY_FAILED"


def test_legacy_event_without_fingerprint_records_baseline_before_rearm(tmp_path):
    pipeline = _rescue_pipeline(tmp_path)
    task = pipeline.scheduler.get_task("ch04_chunk010")
    append_rescue_event(pipeline._root_dir, {
        "chunk_id": "ch04_chunk010",
        "failure_class": "quality",
        "reason": "[STAGNATION] legacy event without fingerprint",
        "action": "quarantine",
        "result": "quarantined",
    })

    assert pipeline._auto_rescue_existing_failures() == 0
    assert pipeline.scheduler.get_task("ch04_chunk010")["state"] == "PERMANENTLY_FAILED"
    baseline = latest_events_by_chunk(tmp_path)["ch04_chunk010"]
    assert baseline["action"] == "evidence_baseline"
    assert baseline["result"] == "quarantined"
    assert baseline["evidence_fingerprint"] == pipeline._rescue_fingerprint(
        pipeline.scheduler.get_task("ch04_chunk010"))

    conn = sqlite3.connect(str(tmp_path / "db" / "decision_db.sqlite"))
    conn.execute(
        "UPDATE entity_registry SET source_names=? WHERE canonical_name='和平部'",
        (json.dumps(["Ministry of Peace", "the Peace Ministry"],
                    ensure_ascii=False),),
    )
    conn.commit()
    conn.close()

    assert pipeline._auto_rescue_existing_failures() == 1
    event = latest_events_by_chunk(tmp_path)["ch04_chunk010"]
    assert event["action"] == "evidence_rearm"
    assert event["result"] == "queued"


def _consolidate_project(tmp_path, state):
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True)
    sched = TaskScheduler(db_path=str(db_dir / "workflow.db"))
    sched.conn.execute(
        "INSERT INTO chunk_tasks (chunk_id, chapter_id, text_content, state) "
        "VALUES ('ch01_chunk000', 'ch01', 'source', ?)", (state,))
    sched.conn.commit()
    decision = sqlite3.connect(str(db_dir / "decision_db.sqlite"))
    decision.execute(
        "CREATE TABLE entity_registry (id INTEGER PRIMARY KEY, "
        "canonical_name TEXT, source_names TEXT, variant_names TEXT, "
        "quarantined_names TEXT, confidence TEXT, pending_review INTEGER)")
    decision.execute(
        "CREATE TABLE decision_db (id INTEGER PRIMARY KEY, source_key TEXT, "
        "translation TEXT, locked INTEGER, reason TEXT)")
    decision.commit()
    decision.close()
    return sched


def _factory(handler):
    def factory(chapter_id):
        class _Pipeline:
            def run(self):
                return handler(chapter_id)
        return _Pipeline()
    return factory


def test_consolidate_owns_pf_instead_of_declaring_dirty_zero_converged(tmp_path):
    sched = _consolidate_project(tmp_path, "PERMANENTLY_FAILED")

    def recover(chapter_id):
        sched.conn.execute(
            "UPDATE chunk_tasks SET state='COMPLETED' WHERE chunk_id='ch01_chunk000'")
        sched.conn.commit()
        return True

    result = consolidate_dirty_chapters(
        project_root=tmp_path,
        pipeline_factory=_factory(recover),
        pending_applier=lambda: {"ok": True, "after_counts": {}},
        name_only_applier=lambda: {"ok": True, "counts": {"completed": 0}},
        confirmed_term_applier=lambda: {"ok": True, "counts": {}},
        completed_name_applier=lambda: {"ok": True, "counts": {}},
        term_contract_applier=lambda: {"ok": True, "counts": {}},
        article_alias_applier=lambda: {
            "ok": True, "counts": {}, "blocked_candidates": []},
    )
    assert result["converged"] is True
    assert result["rerun"] == ["ch01_chunk000"]


def test_consolidate_reports_unresolved_pf_as_non_converged(tmp_path):
    _consolidate_project(tmp_path, "PERMANENTLY_FAILED")
    result = consolidate_dirty_chapters(
        project_root=tmp_path,
        max_rounds=2,
        pipeline_factory=_factory(lambda chapter_id: True),
        pending_applier=lambda: {"ok": True, "after_counts": {}},
        name_only_applier=lambda: {"ok": True, "counts": {"completed": 0}},
        confirmed_term_applier=lambda: {"ok": True, "counts": {}},
        completed_name_applier=lambda: {"ok": True, "counts": {}},
        term_contract_applier=lambda: {"ok": True, "counts": {}},
    )
    assert result["converged"] is False
    assert result["remaining"] == {"ch01": ["ch01_chunk000"]}


def test_consolidate_blocks_convergence_when_enabled_repair_fails(tmp_path):
    _consolidate_project(tmp_path, "COMPLETED")

    def failed_alias_audit():
        return {
            "ok": False,
            "errors": ["alias_audit_unavailable"],
            "counts": {},
            "blocked_candidates": [],
        }

    result = consolidate_dirty_chapters(
        project_root=tmp_path,
        pending_applier=lambda: {"ok": True, "after_counts": {}},
        name_only_applier=lambda: {"ok": True, "counts": {}},
        confirmed_term_applier=lambda: {"ok": True, "counts": {}},
        completed_name_applier=lambda: {"ok": True, "counts": {}},
        term_contract_applier=lambda: {"ok": True, "counts": {}},
        article_alias_applier=failed_alias_audit,
    )
    assert result["converged"] is False
    assert result["blocking_steps"] == ["article_alias_repair"]


def test_consolidate_missing_workflow_db_is_not_a_green_convergence(tmp_path):
    result = consolidate_dirty_chapters(project_root=tmp_path)
    assert result["converged"] is False
    assert result["errors"] and result["errors"][0].startswith(
        "workflow_db_missing:")


def test_shell_merge_gate_blocks_every_non_completed_state():
    script = (ROOT / "scripts" / "translate_book.sh").read_text(encoding="utf-8")
    gate = script[script.index("merge 前置硬闸"):script.index("# 2.55 Round 131")]
    assert 'WHERE state != ?' in gate
    assert '("COMPLETED",)' in gate
    assert "非 COMPLETED" in gate
    assert "PERMANENTLY_FAILED" in gate or "gate_dist" in gate


def test_shell_merge_uses_natural_chapter_order():
    script = (ROOT / "scripts" / "translate_book.sh").read_text(encoding="utf-8")
    merge = script[script.index("merge_output()"):script.index("# 残缺校验")]
    assert "sort -V" in merge
    assert 'for ch_file in "$PROJECT_ROOT/$CHAPTERS_DIR"/ch*.md' not in merge
