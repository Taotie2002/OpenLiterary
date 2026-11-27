"""Round 167: EPUB soft-hyphen markers and merge title-block normalization."""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.artifact_freshness import normalize_source_for_match
from src.core.decision_engine import DecisionEngine
from src.utils.text_match import strip_dehyphen_marks

_spec = importlib.util.spec_from_file_location("pun_audit", _ROOT / "scripts" / "pun_audit.py")
pa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pa)


def test_strip_dehyphen_marks_preserves_real_questions():
    assert strip_dehyphen_marks("Feyd-?Rautha") == "Feyd-Rautha"
    assert strip_dehyphen_marks("will-?o’-the-?sand") == "will-o’-the-sand"
    assert strip_dehyphen_marks("Why? Really?") == "Why? Really?"
    assert strip_dehyphen_marks("plain text") == "plain text"


def test_decision_source_hit_matches_epub_marker():
    assert DecisionEngine._decision_source_hit(
        "Feyd-Rautha", "the na-?Baron and Feyd-?Rautha")
    assert DecisionEngine._decision_source_hit(
        "na-Baron", "where the na-?Baron was at all times")
    assert DecisionEngine._decision_source_hit(
        "will-o’-the-sand", "will-?o’-the-?sand people called Fremen")
    assert not DecisionEngine._decision_source_hit("Feyd-Rautha", "Feyd alone")


def test_pun_anchor_hit_matches_epub_marker():
    assert pa._anchor_hit("na-Baron", "the na-?Baron was saying")
    assert pa._anchor_hit("will-o’-the-sand", "will-?o’-the-?sand people")


def test_provenance_normalization_folds_epub_marker():
    assert (normalize_source_for_match("na-?Baron")
            == normalize_source_for_match("na-Baron"))
    assert (normalize_source_for_match("will-?o’-the-?sand")
            == normalize_source_for_match("will-o’-the-sand"))


def test_seed_missing_decisions_backfills_landed_cjk_anchor(tmp_path):
    db_path = tmp_path / "decision_db.sqlite"
    engine = DecisionEngine(db_path=str(db_path))
    engine.conn.close()
    watchlist = [{
        "source": "na-Baron",
        "anchors": ["纳男爵"],
        "strategy": "正文译作纳男爵，脚注说明其与正式男爵身份不同。",
    }]
    texts = [("merged", "他问那位纳男爵身在何处。")]
    before = pa.audit(watchlist, texts, pa.load_decision_texts(db_path), set())
    assert not before["items"][0]["decision_ok"]
    assert before["summary"]["uncovered_nonwaived"] == 1

    planned = pa.seed_missing_decisions(
        watchlist, texts, before, db_path, apply=True)
    assert [action["source"] for action in planned] == ["na-Baron"]
    assert Path(planned[0]["backup"]).exists()

    after = pa.audit(watchlist, texts, pa.load_decision_texts(db_path), set())
    assert after["items"][0]["decision_ok"]
    assert after["summary"]["covered"] == 1

    con = sqlite3.connect(str(db_path))
    assert con.execute("SELECT COUNT(*) FROM decision_impact").fetchone()[0] == 0
    con.close()


def test_seed_missing_requires_cjk_landing(tmp_path):
    db_path = tmp_path / "decision_db.sqlite"
    engine = DecisionEngine(db_path=str(db_path))
    engine.conn.close()
    watchlist = [{
        "source": "na-Baron",
        "anchors": ["纳男爵", "na-Baron"],
        "strategy": "正文译作纳男爵。",
    }]
    texts = [("merged", "原文只是 (na-Baron) 括注。")]
    result = pa.audit(watchlist, texts, pa.load_decision_texts(db_path), set())
    planned = pa.seed_missing_decisions(
        watchlist, texts, result, db_path, apply=True)
    assert planned == []


def test_chapter_heading_reads_translated_h2_title(tmp_path):
    from src.book_lint import chapter_heading, postprocess_chunk_text

    (tmp_path / "input").mkdir()
    (tmp_path / "input" / "ch07.md").write_text(
        "# Chapter 7\n\nBody.\n", encoding="utf-8")
    (tmp_path / "output" / "ch07").mkdir(parents=True)
    final = tmp_path / "output" / "ch07" / "ch07_chunk000_final.json"
    final.write_text(
        '{"text": "## 第7章\\n\\n“正文。”"}', encoding="utf-8")

    assert chapter_heading(tmp_path, "ch07") == "第7章（Chapter 7）"
    assert postprocess_chunk_text(
        "## 第7章\n\n“正文。”", "ch07", 0) == "“正文。”"


def test_postprocess_drops_repeated_part_title_block():
    from src.book_lint import postprocess_chunk_text

    text = (
        "# 第一卷\n沙丘\n\n第一卷\n沙丘\n\n= = = = = =\n\n"
        "开端之时，须以极慎之心。"
    )
    # translate_book.sh passes CH_IDX through environment variables, i.e. a
    # string.  The title-block branch must not silently disable itself.
    assert postprocess_chunk_text(text, "ch01", "0") == (
        "沙丘\n\n开端之时，须以极慎之心。")


def test_postprocess_preserves_later_chunk_section_headings():
    from src.book_lint import postprocess_chunk_text

    text = "## 帝国术语\n\n在研究帝国时会遇到许多陌生术语。"
    assert postprocess_chunk_text(text, "ch07", "147") == text
    glossary = "### 弗拉基米尔·哈克南（10,110-10,193）\n\n人物说明。"
    assert postprocess_chunk_text(glossary, "ch07", 146) == glossary
