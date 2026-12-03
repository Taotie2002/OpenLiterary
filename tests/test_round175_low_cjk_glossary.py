"""Round 175: source-aware CJK gate for non-CJK lexical glossaries.

Production evidence: ``ch03_chunk001`` is Melville's etymology table
(``Wal Dutch.`` / ``Hwal Swedish.`` ...).  A faithful Chinese rendering keeps
the Latin headwords and therefore has a CJK ratio around 0.245, below the
global 0.30 prose threshold.  The old gate rejected every retry and exhausted
the rescue budget even though the translation contained all language labels.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from src.utils.text_match import (
    is_non_cjk_glossary_list,
    low_cjk_glossary_translation_ok,
    raw_cjk_gate_passes,
)


SOURCE = (
    "Wal Dutch.\n\n"
    "Hwal Swedish.\n\n"
    "Whale Icelandic.\n\n"
    "Whale English.\n\n"
    "Baleine French.\n\n"
    "Ballena Spanish.\n\n"
    "Pekee-nuee-nuee Fiji.\n\n"
    "Pehee-nuee-nuee Erromangoan."
)

TRANSLATED = (
    "Wal——荷兰语。\n"
    "Hwal——瑞典语。\n"
    "Whale——冰岛语。\n"
    "Whale——英语。\n"
    "Baleine——法语。\n"
    "Ballena——西班牙语。\n"
    "Pekee-nuee-nuee——斐济语。\n"
    "Pehee-nuee-nuee——埃罗曼加语。"
)


def test_glossary_shape_is_detected():
    assert is_non_cjk_glossary_list(SOURCE)


def test_faithful_glossary_translation_passes_with_exemption():
    assert low_cjk_glossary_translation_ok(SOURCE, TRANSLATED, 0.3)
    assert raw_cjk_gate_passes(SOURCE, TRANSLATED, 0.3)


def test_unchanged_english_source_still_fails():
    assert not low_cjk_glossary_translation_ok(SOURCE, SOURCE, 0.3)
    assert not raw_cjk_gate_passes(SOURCE, SOURCE, 0.3)


def test_tiny_chinese_note_does_not_exempt_english_body():
    raw = SOURCE + "\n\n（以上为各语言中的鲸鱼称谓）"
    assert not low_cjk_glossary_translation_ok(SOURCE, raw, 0.3)
    assert not raw_cjk_gate_passes(SOURCE, raw, 0.3)


def test_ordinary_english_prose_does_not_match_glossary_shape():
    prose = (
        "The pale Usher threaded his old lexicons and grammars with a queer "
        "handkerchief, and he loved to dust his old grammars because it "
        "mildly reminded him of his mortality."
    )
    assert not is_non_cjk_glossary_list(prose)
    assert not low_cjk_glossary_translation_ok(prose, prose, 0.3)


def test_final_sanity_gate_records_glossary_exemption(tmp_path, monkeypatch):
    import src.config
    from src.pipeline import TranslationPipeline

    monkeypatch.setitem(src.config.config.pipeline, "final_cjk_threshold", 0.5)

    pipeline = MagicMock()
    pipeline.output_dir = tmp_path
    pipeline.scheduler.get_task.return_value = {"text_content": SOURCE}

    def _save_intermediate(chunk_id, step, data):
        payload = {"text": data} if isinstance(data, str) else data
        (tmp_path / f"{chunk_id}_{step}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    pipeline._save_intermediate = _save_intermediate
    pipeline._load_intermediate = MagicMock(side_effect=FileNotFoundError)
    bound = TranslationPipeline._save_final_with_sanity.__get__(
        pipeline, MagicMock)

    result = bound("ch03_chunk001", TRANSLATED, source_step="literary")

    assert result["metadata"]["cjk_gate_exemption"] == "non_cjk_glossary"
    assert "sanity_failed" not in result["metadata"]
    assert result["metadata"]["cjk_ratio"] == pytest.approx(0.227, abs=1e-3)
