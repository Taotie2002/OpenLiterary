"""Round 159: integrated snapshot must reject symbol collisions.

The single-file snapshot flattens many source modules into one module global
namespace.  ``--check`` alone only proves reproducibility; it cannot detect a
later top-level definition silently replacing an earlier one.  These tests
cover the collision guard and the two production paths that the Round 159
precheck showed were broken by such replacements.
"""
from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _load_builder():
    path = ROOT / "scripts" / "build_integrated.py"
    spec = importlib.util.spec_from_file_location("_round159_build_integrated", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestTopLevelCollisionGuard:
    def test_extract_function_preserves_decorators(self):
        builder = _load_builder()
        source = (
            "from functools import lru_cache\n"
            "\n"
            "@lru_cache(maxsize=8)\n"
            "def cached(value):\n"
            "    return value\n"
        )
        extracted = builder.extract_function(source, "cached")
        assert extracted.startswith("@lru_cache(maxsize=8)\n")
        assert "def cached(value):" in extracted

    def test_current_snapshot_has_no_different_implementation_collisions(self):
        builder = _load_builder()
        source = (ROOT / "src" / "translator_agent.py").read_text(encoding="utf-8")
        collisions, identical = builder.find_top_level_collisions(source)
        assert collisions == []
        # Exact duplicates are harmless, but they should remain visible to the
        # builder rather than being silently reclassified as conflicts.
        assert isinstance(identical, list)

    def test_detects_later_definition_with_different_shape(self):
        builder = _load_builder()
        source = (
            "def shared():\n"
            "    return 'first'\n"
            "\n"
            "def shared():\n"
            "    return 'second'\n"
        )
        collisions, identical = builder.find_top_level_collisions(source)
        assert [item["name"] for item in collisions] == ["shared"]
        assert identical == []

    def test_exact_duplicates_are_not_rejected(self):
        builder = _load_builder()
        source = (
            "def shared():\n"
            "    return 'same'\n"
            "\n"
            "def shared():\n"
            "    return 'same'\n"
        )
        collisions, identical = builder.find_top_level_collisions(source)
        assert collisions == []
        assert [item["name"] for item in identical] == ["shared"]

    def test_all_export_metadata_is_exempt(self):
        builder = _load_builder()
        source = "__all__ = ['one']\n__all__ = ['two']\n"
        collisions, identical = builder.find_top_level_collisions(source)
        assert collisions == []
        assert identical == []

    def test_validate_generated_fails_closed_on_collision(self):
        builder = _load_builder()
        source = (
            "def shared():\n"
            "    return 1\n"
            "\n"
            "def shared():\n"
            "    return 2\n"
        )
        assert builder.validate_generated(source, verbose=False) is False


def _minimal_decision_db(path: Path) -> None:
    con = sqlite3.connect(path)
    try:
        con.execute(
            "CREATE TABLE entity_registry ("
            "id INTEGER PRIMARY KEY, canonical_name TEXT, source_names TEXT, "
            "variant_names TEXT, entity_type TEXT, confidence TEXT, "
            "pending_review INTEGER, quarantined_names TEXT)"
        )
        con.execute(
            "CREATE TABLE decision_db ("
            "id INTEGER PRIMARY KEY, level INTEGER, source_key TEXT, translation TEXT)"
        )
        con.execute("CREATE TABLE pending_backtrack (chunk_id TEXT)")
        con.execute("CREATE TABLE decision_impact (decision_id INTEGER, chunk_id TEXT)")
        con.commit()
    finally:
        con.close()


class TestIntegratedRuntimeParity:
    def test_consistency_accepts_a_path_and_does_not_hit_connection_api(self, tmp_path):
        import src.translator_agent as ta

        db = tmp_path / "decision_db.sqlite"
        out = tmp_path / "output"
        out.mkdir()
        _minimal_decision_db(db)

        assert ta.run_consistency_check(
            dry_run=True, db_path=str(db), output_dir=str(out)
        ) == 0

    def test_build_manifest_returns_a_mapping_from_a_path(self, tmp_path):
        import src.translator_agent as ta

        (tmp_path / "input").mkdir()
        (tmp_path / "input" / "ch01.md").write_text("# Chapter 1\nText.\n", encoding="utf-8")
        (tmp_path / "output" / "ch01").mkdir(parents=True)
        (tmp_path / "output" / "沙丘.md").write_text("# merged\n", encoding="utf-8")
        wf = tmp_path / "db" / "workflow.db"
        wf.parent.mkdir()
        con = sqlite3.connect(wf)
        try:
            con.execute(
                "CREATE TABLE chunk_tasks ("
                "chunk_id TEXT, chapter_id TEXT, state TEXT, text_content TEXT, updated_at TEXT)"
            )
            con.execute(
                "INSERT INTO chunk_tasks VALUES "
                "('ch01_chunk001', 'ch01', 'COMPLETED', 'Text.', 'now')"
            )
            con.commit()
        finally:
            con.close()

        manifest = ta.build_manifest(
            tmp_path,
            tmp_path / "output" / "沙丘.md",
            input_dir=tmp_path / "input",
            output_dir=tmp_path / "output",
            db_path=wf,
        )
        assert manifest["totals"]["chapters"] == 1
        assert manifest["totals"]["db_chunks"] == 1
        assert manifest["chapters"][0]["chunks"][0]["chunk_id"] == "ch01_chunk001"

    def test_scan_inflight_keeps_its_own_five_state_contract(self, tmp_path):
        import src.translator_agent as ta

        db_dir = tmp_path / "db"
        db_dir.mkdir()
        wf = db_dir / "workflow.db"
        con = sqlite3.connect(wf)
        try:
            con.execute(
                "CREATE TABLE chunk_tasks ("
                "chapter_id TEXT, chunk_id TEXT, state TEXT, retries INTEGER, "
                "quality_retries INTEGER, last_error TEXT, updated_at TEXT, "
                "backtrack_rounds INTEGER, rescue_attempts INTEGER, rescue_stage TEXT)"
            )
            con.execute(
                "INSERT INTO chunk_tasks VALUES "
                "('ch01', 'ch01_chunk001', 'DIRTY', 0, 0, '', 'now', 0, 0, '')"
            )
            con.commit()
        finally:
            con.close()

        report = ta.scan_inflight(tmp_path)
        assert report["nonterminal_states"] == [
            "EXTRACTING_TERMS", "TRANSLATING_RAW", "REWRITING_LITERARY",
            "AUDITING", "JUDGING",
        ]

    def test_canonical_identity_tokens_keeps_source_decorator(self):
        import src.translator_agent as ta

        assert hasattr(ta.canonical_identity_tokens, "cache_info")
