"""Round 119 (T4): 完成信号不变量化 — _verify_final_outputs DIRTY 语义 + CLI gate.

背景（D2/D3）: 旧流程章节 verify 把 DIRTY 且带 final 的"回溯前陈旧稿"当
fallback 放行（return True），merge 不检查状态，97/126 DIRTY 直接进成书；
完成信号（退出码/🎉）与实际不变量不一致。

测试目标（对应方案 T4 验收）:
  1. _verify_final_outputs: DIRTY 且带 final → False（"陈旧待整合"）;
     DIRTY 收敛为 COMPLETED 后 → True; fallback 语义（round76）不动。
  2. run_final_gate 五类不变量: ①状态机(COMPLETED/DIRTY) ②产物(final 数/
     final_backup) ③QA_REPORT ④lint ⑤T1 转换审计 → 全绿 ok=True；
     任一红 ok=False + 失败项定位（构造 DIRTY=1 必红）。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3

from src.core.scheduler import TaskScheduler
from src.pipeline import TranslationPipeline, run_final_gate

_CLEAN = "# 第一章 起点\n\n他说：“你好。”然后[^1]。\n\n[^1]: 说明。\n"
_AUDIT_PASS = "# 转换完整性审计报告 (T1)\n\n- 全书覆盖率: 99.900%\n- 结论: ✅ 通过\n"
_AUDIT_FAIL = "# 转换完整性审计报告 (T1)\n\n- 全书覆盖率: 97.000%\n- 结论: ❌ 未通过\n"


def _mk_project(tmp_path, tasks, finals, merged=_CLEAN, audit=_AUDIT_PASS,
                qa="", backups=0, critic_backends=None, critic_batch_counts=None):
    db = tmp_path / "db"
    db.mkdir(exist_ok=True)
    sched = TaskScheduler(db_path=str(db / "workflow.db"))
    chapter_chunks = {}
    for cid, ch, st in tasks:
        chapter_chunks.setdefault(ch, []).append(cid)
        sched.conn.execute(
            "INSERT INTO chunk_tasks (chunk_id, chapter_id, text_content, state) "
            "VALUES (?,?,?,?)", (cid, ch, "src " + cid, st))
    sched.conn.commit()
    # Round 165 gate ⑮/⑯/⑰ fixtures: a minimal project must still carry the
    # current source bytes, a matching profile, and a Decision DB.  Production
    # gate semantics are not relaxed for tests.
    input_dir = tmp_path / "input"
    input_dir.mkdir(exist_ok=True)
    generation_chapters = {}
    for ch, chunk_ids in chapter_chunks.items():
        text = "\n\n".join("src " + cid for cid in chunk_ids)
        (input_dir / f"{ch}.md").write_text(text, encoding="utf-8")
        generation_chapters[ch] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (input_dir / "book_profile.json").write_text(json.dumps({
        "generation": {"inputs": {"chapters": generation_chapters}},
    }, ensure_ascii=False), encoding="utf-8")
    ddb = sqlite3.connect(str(db / "decision_db.sqlite"))
    try:
        ddb.execute(
            "CREATE TABLE decision_db (id INTEGER PRIMARY KEY, source_key TEXT, "
            "translation TEXT)"
        )
        ddb.commit()
    finally:
        ddb.close()
    out = tmp_path / "output"
    for ch, cid, text in finals:
        d = out / ch
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{cid}_final.json").write_text(
            json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")
        backend_path = (critic_backends or {}).get(cid, "jev")
        if backend_path is not None:
            report = {"_backend_path": backend_path}
            batch_count = (critic_batch_counts or {}).get(cid)
            if batch_count is not None:
                report["_backend_diagnostics"] = {"batch_count": batch_count}
            (d / f"{cid}_critic_report.json").write_text(
                json.dumps(report, ensure_ascii=False),
                encoding="utf-8")
    out.mkdir(exist_ok=True)
    if merged is not None:
        (out / "translated_full.md").write_text(merged, encoding="utf-8")
    (out / "QA_REPORT.md").write_text(
        "# 译文质量验收报告 (QA Report)\n\n" + qa, encoding="utf-8")
    if audit is not None:
        (input_dir / "_conversion_audit.md").write_text(audit, encoding="utf-8")
    d01 = out / "ch01"
    d01.mkdir(exist_ok=True)
    for i in range(backups):
        (d01 / f"ch01_chunk9{i:02d}_final_backup.json").write_text("{}", encoding="utf-8")
    return sched


# ── 1. _verify_final_outputs DIRTY 语义 ──────────────────────────────

def test_verify_final_outputs_dirty_then_converged(tmp_path, capsys):
    db = tmp_path / "db"
    db.mkdir()
    sched = TaskScheduler(db_path=str(db / "workflow.db"))
    for cid, st in [("ch_test_chunk000", "COMPLETED"),
                    ("ch_test_chunk001", "DIRTY")]:
        sched.conn.execute(
            "INSERT INTO chunk_tasks (chunk_id, chapter_id, text_content, state) "
            "VALUES (?,?,?,?)", (cid, "ch_test", "src", st))
    sched.conn.commit()
    out = tmp_path / "output" / "ch_test"
    out.mkdir(parents=True)
    for cid in ("ch_test_chunk000", "ch_test_chunk001"):
        (out / f"{cid}_final.json").write_text(
            json.dumps({"text": "译"}, ensure_ascii=False), encoding="utf-8")

    p = TranslationPipeline.__new__(TranslationPipeline)
    p.chapter_id = "ch_test"
    p.output_dir = out
    p.scheduler = sched

    assert p._verify_final_outputs(2, strict=True) is False
    captured = capsys.readouterr().out
    assert "DIRTY" in captured and "陈旧待整合" in captured

    sched.conn.execute("UPDATE chunk_tasks SET state='COMPLETED' WHERE chunk_id=?",
                       ("ch_test_chunk001",))
    sched.conn.commit()
    assert p._verify_final_outputs(2, strict=True) is True


# ── 2. run_final_gate 五类不变量 ─────────────────────────────────────

def test_gate_green(tmp_path, capsys):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)])
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is True, res["failures"]
    assert res["failures"] == []
    assert res["stats"]["tasks"] == 1
    assert res["stats"]["states"] == {"COMPLETED": 1}
    assert res["stats"]["qa_fallbacks"] == 0
    assert res["stats"]["audit_coverage"] == 99.9
    assert res["stats"]["calibrated_ratio"] == 1.0
    assert res["stats"]["book_surface"]["applicable"] is False
    assert "gate 全绿" in capsys.readouterr().out


def test_gate_book_surface_required_missing_report_red(tmp_path, monkeypatch):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)])
    monkeypatch.setenv("SAGATRANS_REQUIRE_BOOK_SURFACE", "1")
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    assert res["stats"]["book_surface"]["applicable"] is True
    assert any("⑲" in item and "报告缺失" in item for item in res["failures"])


def test_gate_uncalibrated_backend_red(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)],
                critic_backends={"ch01_chunk000": "openai_compat"})
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    joined = "\n".join(res["failures"])
    assert "⑧ 校准裁决占比 0.0%" in joined
    assert "⑧ 章节校准占比不足" in joined


def test_gate_calibration_can_be_explicitly_exempted(tmp_path, monkeypatch):
    from src.pipeline import _config as pipeline_config

    original_get = pipeline_config.get

    def _get(key, default=None):
        if key == "pipeline.final_gate":
            return {
                "enforce_calibrated_ratio": False,
                "min_calibrated_ratio": 0.95,
                "calibrated_backends": ["jev"],
            }
        return original_get(key, default)

    monkeypatch.setattr(pipeline_config, "get", _get)
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)],
                critic_backends={"ch01_chunk000": "openai_compat"})
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is True, res["failures"]
    assert any("⑧ 校准裁决占比" in w and "enforce_calibrated_ratio=false" in w
               for w in res["warnings"])


def test_gate_missing_critic_report_red(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)],
                critic_backends={"ch01_chunk000": None})
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    assert "⑧ 校准审计缺少 critic_report 1 个" in "\n".join(res["failures"])


def test_gate_multi_batch_is_visible_warning(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)],
                critic_batch_counts={"ch01_chunk000": 4})
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is True, res["failures"]
    assert res["stats"]["multi_batch_calibrated"] == 1
    assert any("整批/拆批 A/B" in w for w in res["warnings"])


def test_gate_qa_report_read_error_does_not_raise(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)])
    qa = tmp_path / "output" / "QA_REPORT.md"
    qa.unlink()
    qa.mkdir()
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    assert "③ QA_REPORT 读取失败" in "\n".join(res["failures"])


def test_gate_audit_read_error_does_not_raise(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)])
    audit = tmp_path / "input" / "_conversion_audit.md"
    audit.unlink()
    audit.mkdir()
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    assert "⑤ 转换审计报告读取失败" in "\n".join(res["failures"])


def test_gate_dirty_red(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED"),
                       ("ch01_chunk001", "ch01", "DIRTY")],
                finals=[("ch01", "ch01_chunk000", _CLEAN),
                        ("ch01", "ch01_chunk001", _CLEAN)])
    res = run_final_gate(project_root=str(tmp_path))
    joined = "\n".join(res["failures"])
    assert res["ok"] is False
    assert "① DIRTY=1" in joined
    assert "非 COMPLETED 任务 1 个" in joined


def test_gate_non_completed_red(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED"),
                       ("ch01_chunk001", "ch01", "PERMANENTLY_FAILED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN),
                        ("ch01", "ch01_chunk001", _CLEAN)])
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    assert "PERMANENTLY_FAILED" in "\n".join(res["failures"])


def test_gate_missing_final_red(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[])
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    assert "② ch01: final.json 0 个 != DB 任务 1 个" in "\n".join(res["failures"])


def test_gate_backup_red(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)],
                backups=1)
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    assert "② 残留 final_backup 1 个" in "\n".join(res["failures"])


def test_gate_qa_fallback_red(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)],
                qa="## ch02\n- 状态: 未通过自动化验收（已 fallback）\n")
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    joined = "\n".join(res["failures"])
    assert "③ QA_REPORT 记录 1 个 fallback 章节" in joined
    assert "ch02" in joined


def test_gate_lint_red(tmp_path):
    dirty_text = '他说"你好"。\n'
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", dirty_text)])
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    assert "④ lint 未通过" in "\n".join(res["failures"])


def test_gate_audit_missing_red(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)],
                audit=None)
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    assert "⑤ 转换审计报告不存在" in "\n".join(res["failures"])


def test_gate_audit_not_passed_red(tmp_path):
    _mk_project(tmp_path,
                tasks=[("ch01_chunk000", "ch01", "COMPLETED")],
                finals=[("ch01", "ch01_chunk000", _CLEAN)],
                audit=_AUDIT_FAIL)
    res = run_final_gate(project_root=str(tmp_path))
    assert res["ok"] is False
    assert "⑤ 转换审计未通过" in "\n".join(res["failures"])
