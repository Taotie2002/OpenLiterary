"""Round 168: deterministic Reference Agent note materialization."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import src.reference_notes as reference_notes
from src.book_lint import normalize_notes_document
from src.reference_notes import (
    _ref_note_now_iso,
    extract_reference_note_candidates,
    materialize_reference_notes_outputs,
    materialize_reference_notes_text,
    verify_reference_note_evidence,
)


def _mk_project(tmp_path: Path, merged: str) -> Path:
    root = tmp_path / "project"
    (root / "input").mkdir(parents=True)
    (root / "output").mkdir(parents=True)
    (root / "db").mkdir(parents=True)
    (root / "input" / "book_profile.json").write_text(
        json.dumps({"footnote_policy": "markdown_footnote"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (root / "input" / "ch01.md").write_text(
        "The gom jabbar is a test. The Kwisatz Haderach is a legend. "
        "Paul watched. A Juggernaut appears elsewhere.\n",
        encoding="utf-8",
    )
    (root / "output" / "translated_full.md").write_text(merged, encoding="utf-8")
    con = sqlite3.connect(root / "db" / "decision_db.sqlite")
    con.execute(
        "CREATE TABLE decision_db (id INTEGER PRIMARY KEY, level INTEGER, "
        "source_key TEXT, translation TEXT, reason TEXT)"
    )
    con.execute(
        "CREATE TABLE entity_registry (canonical_name TEXT, source_names TEXT, "
        "entity_type TEXT, context_names TEXT)"
    )
    con.execute(
        "INSERT INTO entity_registry VALUES (?, ?, ?, ?)",
        ("戈姆刺", json.dumps(["gom jabbar"]), "object", json.dumps([])),
    )
    con.execute(
        "INSERT INTO entity_registry VALUES (?, ?, ?, ?)",
        ("魁萨茨·哈德拉克", json.dumps(["Kwisatz Haderach"]), "concept",
         json.dumps([])),
    )
    con.execute(
        "INSERT INTO entity_registry VALUES (?, ?, ?, ?)",
        ("保罗·厄崔迪", json.dumps(["Paul"]), "person", json.dumps([])),
    )
    rows = [
        (1, 1, "gom jabbar", "戈姆刺",
         "【来源】贝尼·杰瑟里特用于测试人类是否受控于本能的神经毒针。"
         " | 【策略】RETAIN_AND_ANNOTATE | 【依据】保留音译。"),
        (2, 1, "Kwisatz Haderach", "魁萨茨·哈德拉克",
         "【来源】贝尼·杰瑟里特育种计划试图创造的男性全知者称号。"
         " | 【策略】RETAIN_AND_ANNOTATE | 【依据】音译。"),
        (3, 1, "Paul", "保罗",
         "【来源】厄崔迪家族的继承人，本段的主角。"
         " | 【策略】RETAIN_AND_ANNOTATE | 【依据】音译。"),
        (4, 1, "Juggernaut", "贾格纳特",
         "【来源】印度教神像车，喻不可阻挡的力量。"
         " | 【策略】RETAIN_AND_ANNOTATE | 【依据】保留音译。"),
        (5, 1, "gom jabbar", "戈姆刺",
         "【来源】保留并加注策略要求本段生成注释。"
         " | 【策略】RETAIN_AND_ANNOTATE | 【依据】需加注说明。"),
    ]
    con.executemany(
        "INSERT INTO decision_db (id, level, source_key, translation, reason) "
        "VALUES (?, ?, ?, ?, ?)", rows)
    con.commit()
    con.close()
    return root


def test_extract_keeps_editorial_identity_but_filters_meta_and_unlocatable(
        tmp_path: Path):
    root = _mk_project(tmp_path, "# 第1章\n\n保罗取出戈姆刺，听见魁萨茨·哈德拉克之名。\n")
    merged = (root / "output" / "translated_full.md").read_text(encoding="utf-8")
    result = extract_reference_note_candidates(
        root / "db" / "decision_db.sqlite",
        project_root=root,
        merged_text=merged,
    )
    sources = {c["source"] for c in result["candidates"]}
    # ``Paul`` is a person-like name, but RETAIN_AND_ANNOTATE is already the
    # Reference Agent's editorial decision.  Delivery must not veto it merely
    # because the registry type is person.
    assert sources == {"gom jabbar", "Kwisatz Haderach", "Paul"}
    assert result["stats"]["retain_and_annotate_rows"] == 5
    assert result["skipped"]["meta_note"] >= 1
    assert result["stats"]["score_role"] == "ranking_only"


def test_extract_rejects_heading_only_and_nested_duplicate_candidates(
        tmp_path: Path):
    text = (
        "# 第1章\n\n"
        "那邪恶的国王被杀后，狗难道没有舔他的血吗？\n\n"
        "# 甘姆\n\n正文继续。\n"
    )
    root = _mk_project(tmp_path, text)
    (root / "input" / "ch01.md").write_text(
        "The Gam appears here. wicked king was slain, the dogs, did they not "
        "lick his blood? dogs, did they not lick his blood?\n",
        encoding="utf-8",
    )
    con = sqlite3.connect(root / "db" / "decision_db.sqlite")
    con.executemany(
        "INSERT INTO decision_db (id, level, source_key, translation, reason) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (20, 1, "The Gam", "甘姆",
             "【来源】捕鲸船海上互访。 | 【策略】RETAIN_AND_ANNOTATE"),
            (21, 1,
             "wicked king was slain, the dogs, did they not lick his blood?",
             "那邪恶的国王被杀后，狗难道没有舔他的血吗？",
             "【来源】《列王纪上》21:19。 | 【策略】RETAIN_AND_ANNOTATE"),
            (22, 1, "dogs, did they not lick his blood?",
             "狗难道没有舔他的血吗？",
             "【来源】《列王纪上》22:38。 | 【策略】RETAIN_AND_ANNOTATE"),
        ],
    )
    con.commit()
    con.close()

    result = extract_reference_note_candidates(
        root / "db" / "decision_db.sqlite",
        project_root=root,
        merged_text=text,
    )
    translations = {c["translation"] for c in result["candidates"]}
    assert "甘姆" not in translations
    assert "狗难道没有舔他的血吗？" not in translations
    assert "那邪恶的国王被杀后，狗难道没有舔他的血吗？" in translations
    assert result["skipped"]["translation_not_in_prose"] >= 1
    assert result["skipped"]["nested_duplicate"] >= 1


def test_materialize_inserts_once_and_is_idempotent(tmp_path: Path):
    text = "# 第1章\n\n他取出戈姆刺，听见魁萨茨·哈德拉克之名。\n"
    root = _mk_project(tmp_path, text)
    result = extract_reference_note_candidates(
        root / "db" / "decision_db.sqlite",
        project_root=root,
        merged_text=text,
    )
    out = materialize_reference_notes_text(text, result["candidates"])
    assert out["changed"] is True
    assert len(out["insertions"]) == 2
    assert "戈姆刺[^ref-" in out["text"]
    assert "魁萨茨·哈德拉克[^ref-" in out["text"]
    assert re.search(r"(?m)^\[\^ref-\d{4}\]: 贝尼·杰瑟里特", out["text"])
    assert "保留并加注" not in out["text"]

    again = materialize_reference_notes_text(out["text"], result["candidates"])
    assert again["changed"] is False
    assert again["insertions"] == []


def test_materialized_notes_survive_normalization_without_dangling_refs(tmp_path: Path):
    text = "# 第1章\n\n他取出戈姆刺，听见魁萨茨·哈德拉克之名。\n"
    root = _mk_project(tmp_path, text)
    result = extract_reference_note_candidates(
        root / "db" / "decision_db.sqlite",
        project_root=root,
        merged_text=text,
    )
    out = materialize_reference_notes_text(text, result["candidates"])
    normalized, report = normalize_notes_document(out["text"])
    defs = set(re.findall(r"(?m)^\[\^([^\]]+)\]:", normalized))
    refs = {m.group(1) for m in re.finditer(r"\[\^([^\]]+)\](?!:)", normalized)}
    assert refs == defs
    assert report["stats"]["dangling_refs_removed"] == 0
    after_normalize = materialize_reference_notes_text(
        normalized, result["candidates"])
    assert after_normalize["changed"] is False
    assert len(after_normalize["existing_evidence"]) == 2


def test_materialize_outputs_writes_report_and_merged_once(tmp_path: Path):
    text = "# 第1章\n\n他取出戈姆刺，听见魁萨茨·哈德拉克之名。\n"
    root = _mk_project(tmp_path, text)
    dry = materialize_reference_notes_outputs(
        project_root=root, output_dir=root / "output", apply=False)
    assert dry["status"] == "dry_run"
    assert dry["inserted"] == 2
    assert (root / "output" / "reference_note_coverage.json").exists()

    applied = materialize_reference_notes_outputs(
        project_root=root, output_dir=root / "output", apply=True)
    assert applied["status"] == "applied"
    merged = (root / "output" / "translated_full.md").read_text(encoding="utf-8")
    assert "戈姆刺[^ref-" in merged
    second = materialize_reference_notes_outputs(
        project_root=root, output_dir=root / "output", apply=True)
    assert second["inserted"] == 0
    assert second["status"] == "up_to_date"

    before_verify = merged
    verified = materialize_reference_notes_outputs(
        project_root=root, output_dir=root / "output", apply=False,
        verify_only=True)
    assert verified["status"] == "verified"
    assert (root / "output" / "translated_full.md").read_text(encoding="utf-8") == before_verify
    assert verified["merged_sha256_after"] == hashlib.sha256(
        before_verify.encode("utf-8")).hexdigest()


def test_partial_apply_writes_all_locatable_notes(tmp_path: Path, monkeypatch):
    text = "# 第1章\n\n他取出戈姆刺。\n"
    root = _mk_project(tmp_path, text)
    candidates = [
        {
            "source": "gom jabbar",
            "translation": "戈姆刺",
            "note": "贝尼·杰瑟里特用于测试本能的神经毒针。",
            "score": 5,
            "decision_id": 1,
            "entity_types": ["object"],
        },
        {
            "source": "missing phrase",
            "translation": "成稿中不存在的译名",
            "note": "这条候选无法在正文中定位。",
            "score": 1,
            "decision_id": 2,
            "entity_types": [],
        },
    ]
    monkeypatch.setattr(
        reference_notes,
        "extract_reference_note_candidates",
        lambda *args, **kwargs: {
            "candidates": candidates,
            "stats": {"selected": 2, "decision_rows": 2},
            "skipped": {},
        },
    )

    result = reference_notes.materialize_reference_notes_outputs(
        project_root=root, output_dir=root / "output", apply=True)
    assert result["status"] == "partial"
    assert result["inserted"] == 1
    assert result["not_found"] == 1
    merged = (root / "output" / "translated_full.md").read_text(encoding="utf-8")
    assert "戈姆刺[^ref-0001]" in merged
    assert re.search(r"(?m)^\[\^ref-0001\]: 贝尼·杰瑟里特", merged)


def test_existing_note_for_same_term_is_not_duplicated(tmp_path: Path):
    text = (
        "# 第1章\n\n他取出戈姆刺[^1]，听见魁萨茨·哈德拉克之名。\n\n"
        "---\n\n[^1]: 戈姆刺：贝尼·杰瑟里特用于测试本能的神经毒针。\n"
    )
    root = _mk_project(tmp_path, text)
    result = extract_reference_note_candidates(
        root / "db" / "decision_db.sqlite",
        project_root=root,
        merged_text=text,
    )
    out = materialize_reference_notes_text(text, result["candidates"])
    assert len(out["insertions"]) == 1
    assert out["insertions"][0]["translation"] == "魁萨茨·哈德拉克"
    assert len(out["existing_evidence"]) == 1
    assert out["existing_evidence"][0]["translation"] == "戈姆刺"
    assert out["existing_evidence"][0]["note_id"] == "1"


def test_loose_matches_warn_but_do_not_suppress_insertion():
    text = (
        "# 第1章\n\n他学习贝尼·杰瑟里特式作风，并搭起蒸馏帐篷。\n\n"
        "---\n\n"
        "[^1]: 贝尼·杰瑟里特：一个古老的女性修会。\n"
        "[^2]: 弗雷曼人用于在沙漠中回收身体水分与呼吸湿气的密封帐篷。\n"
    )
    candidates = [
        {
            "source": "B.G. Way",
            "translation": "贝尼·杰瑟里特式作风",
            "note": "贝尼·杰瑟里特修会的行事风格。",
        },
        {
            "source": "stilltent",
            "translation": "蒸馏帐篷",
            "note": "弗雷曼人用于在沙漠中回收身体水分与呼吸湿气的密封帐篷。",
        },
    ]
    out = materialize_reference_notes_text(text, candidates)
    assert len(out["insertions"]) == 2
    assert out["existing_evidence"] == []
    kinds = {
        reason["kind"]
        for collision in out["soft_collisions"]
        for reason in collision["reasons"]
    }
    assert kinds == {"translation_key", "note_content"}


def test_verify_reference_note_evidence_requires_marker_and_definition():
    text = (
        "# 第1章\n\n他取出戈姆刺[^1]。\n\n"
        "---\n\n[^1]: 戈姆刺：贝尼·杰瑟里特的神经毒针。\n"
    )
    ok = verify_reference_note_evidence(text, [{
        "source": "gom jabbar",
        "translation": "戈姆刺",
        "note_id": "1",
    }])
    assert ok["ok"] is True
    assert ok["checked"] == 1

    absent = verify_reference_note_evidence(text, [{
        "source": "Kwisatz Haderach",
        "translation": "魁萨茨·哈德拉克",
        "note_id": "1",
    }])
    assert absent["ok"] is False
    assert any("没有" in item and "脚注标记" in item for item in absent["failures"])

    dangling = verify_reference_note_evidence(text, [{
        "source": "gom jabbar",
        "translation": "戈姆刺",
        "note_id": "9",
    }])
    assert dangling["ok"] is False
    assert any("没有非空定义" in item for item in dangling["failures"])


def test_reference_note_timestamp_is_naive_local():
    stamp = _ref_note_now_iso()
    assert "T" in stamp
    assert "+" not in stamp
    assert not re.search(r"-\d{2}:\d{2}$", stamp)


def test_gate_keeps_item_18_visible_when_markdown_notes_not_required(
        tmp_path: Path, capsys):
    from src.pipeline import run_final_gate
    from tests.test_round119_final_gate import _CLEAN, _mk_project

    _mk_project(
        tmp_path,
        tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
        finals=[("ch01", "ch01_chunk000", _CLEAN)],
    )
    result = run_final_gate(project_root=str(tmp_path))
    assert result["ok"] is True, result["failures"]
    notes = result["stats"]["reference_notes"]
    assert notes["status"] == "not_required"
    assert notes["applicable"] is False
    assert "⑱ 考据注: 不适用" in capsys.readouterr().out


def test_gate_requires_applied_reference_notes_when_profile_requests_markdown(
        tmp_path: Path):
    from src.pipeline import run_final_gate
    from tests.test_round119_final_gate import _CLEAN, _mk_project

    merged = (
        "# 第一章 起点\n\n他取出戈姆刺[^1]，又见魁萨茨·哈德拉克[^2]。\n\n"
        "[^1]: 戈姆刺：贝尼·杰瑟里特的神经毒针。\n"
        "[^2]: 魁萨茨·哈德拉克：育种计划试图创造的男性全知者。\n"
    )
    _mk_project(
        tmp_path,
        tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
        finals=[("ch01", "ch01_chunk000", _CLEAN)],
        merged=merged,
    )
    profile_path = tmp_path / "input" / "book_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile["footnote_policy"] = "markdown_footnote"
    profile_path.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")

    missing = run_final_gate(project_root=str(tmp_path))
    assert missing["ok"] is False
    assert any("⑱" in item and "reference_note_coverage.json" in item
               for item in missing["failures"])

    coverage_path = tmp_path / "output" / "reference_note_coverage.json"
    merged_path = tmp_path / "output" / "translated_full.md"
    merged_sha = hashlib.sha256(merged_path.read_bytes()).hexdigest()
    coverage_path.write_text(json.dumps({
        "status": "applied",
        "merged_path": str(merged_path),
        "merged_sha256_after": merged_sha,
        "inserted": 2,
        "existing": 0,
        "not_found": 0,
        "stats": {"selected": 2},
        "inserted_evidence": [
            {"source": "gom jabbar", "translation": "戈姆刺", "note_id": "1"},
            {"source": "Kwisatz Haderach",
             "translation": "魁萨茨·哈德拉克", "note_id": "2"},
        ],
        "existing_evidence": [],
    }, ensure_ascii=False), encoding="utf-8")
    green = run_final_gate(project_root=str(tmp_path))
    assert green["ok"] is True, green["failures"]

    stale = json.loads(coverage_path.read_text(encoding="utf-8"))
    stale["status"] = "verified"
    coverage_path.write_text(json.dumps(stale, ensure_ascii=False), encoding="utf-8")
    verified = run_final_gate(project_root=str(tmp_path))
    assert verified["ok"] is True, verified["failures"]

    stale["merged_sha256_after"] = "0" * 64
    coverage_path.write_text(json.dumps(stale, ensure_ascii=False), encoding="utf-8")
    rejected = run_final_gate(project_root=str(tmp_path))
    assert rejected["ok"] is False
    assert any("⑱" in item and "哈希" in item for item in rejected["failures"])


def test_gate_rejects_metadata_only_existing_reference_note(tmp_path: Path):
    from src.pipeline import run_final_gate
    from tests.test_round119_final_gate import _CLEAN, _mk_project

    _mk_project(
        tmp_path,
        tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
        finals=[("ch01", "ch01_chunk000", _CLEAN)],
    )
    profile_path = tmp_path / "input" / "book_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile["footnote_policy"] = "markdown_footnote"
    profile_path.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")

    merged_path = tmp_path / "output" / "translated_full.md"
    coverage_path = tmp_path / "output" / "reference_note_coverage.json"
    coverage_path.write_text(json.dumps({
        "status": "verified",
        "merged_sha256_after": hashlib.sha256(
            merged_path.read_bytes()).hexdigest(),
        "inserted": 0,
        "existing": 1,
        "not_found": 0,
        "stats": {"selected": 1},
        "inserted_evidence": [],
        "existing_evidence": [{
            "source": "stilltent",
            "translation": "蒸馏帐篷",
            "note_id": "1",
        }],
    }, ensure_ascii=False), encoding="utf-8")

    rejected = run_final_gate(project_root=str(tmp_path))
    assert rejected["ok"] is False
    joined = " ".join(rejected["failures"])
    assert "⑱ 覆盖证据与成稿不一致" in joined
    assert "脚注标记" in joined


def test_gate_rejects_dangling_reference_note_evidence(tmp_path: Path):
    from src.pipeline import run_final_gate
    from tests.test_round119_final_gate import _CLEAN, _mk_project

    merged = "# 第一章 起点\n\n他取出戈姆刺[^9]。\n\n[^1]: 说明。\n"
    _mk_project(
        tmp_path,
        tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
        finals=[("ch01", "ch01_chunk000", _CLEAN)],
        merged=merged,
    )
    profile_path = tmp_path / "input" / "book_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile["footnote_policy"] = "markdown_footnote"
    profile_path.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")

    merged_path = tmp_path / "output" / "translated_full.md"
    coverage_path = tmp_path / "output" / "reference_note_coverage.json"
    coverage_path.write_text(json.dumps({
        "status": "verified",
        "merged_sha256_after": hashlib.sha256(
            merged_path.read_bytes()).hexdigest(),
        "inserted": 0,
        "existing": 1,
        "not_found": 0,
        "stats": {"selected": 1},
        "inserted_evidence": [],
        "existing_evidence": [{
            "source": "gom jabbar",
            "translation": "戈姆刺",
            "note_id": "9",
        }],
    }, ensure_ascii=False), encoding="utf-8")

    rejected = run_final_gate(project_root=str(tmp_path))
    assert rejected["ok"] is False
    assert any("⑱" in item and "非空定义" in item for item in rejected["failures"])

