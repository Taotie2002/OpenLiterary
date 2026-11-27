#!/usr/bin/env python3
"""Quarantine cross-book residue and rebind reusable chapter IDs to current source.

Default is a read-only plan.  ``--apply`` performs the following atomic order:

1. snapshot both DBs and archive every selected artifact;
2. reset only source-mismatched workflow chunks to PENDING;
3. remove workflow rows for chapters absent from the current input manifest;
4. quarantine Decision DB rows whose source key is absent from this book;
5. quarantine Jekyll/Hyde-era entity rows and strip their aliases from Dune
   entities that survived an earlier bad merge;
6. archive stale profile/graph/manifest/merged/QA artifacts so the normal
   pipeline rebuilds them from the clean state.

No final text is edited or deleted.  Chapter finals and all derived artifacts
for affected chunks are moved to ``output/quarantine/...`` intact.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import json
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.artifact_freshness import (  # noqa: E402
    chapter_manifest,
    normalize_source_for_match,
    workflow_source_freshness,
)
from src.core.scheduler import TaskScheduler  # noqa: E402
from src.utils.chunker import SmartChunker  # noqa: E402


JEKYLL_MARKERS = (
    "jekyll", "hyde", "utterson", "lanyon", "enfield", "poole", "carew",
    "soho", "cavendish", "gaunt street", "newcomen", "danvers", "messrs. maw",
    "bradshaw", "denman", "regent's park", "portland street", "coutts",
    "scotland yard",
    "杰基尔", "海德", "厄特森", "兰尼恩", "恩菲尔德", "普尔", "卡鲁",
    "苏荷", "卡文迪什", "化身博士",
)

DERIVED_OUTPUT_PATTERNS = (
    "QA_REPORT.md", "book_lint.md", "build_manifest.json",
    "book_repair_report.*", "book_repair_round164_dry.*",
    "proofread*", "pun_audit*", "verse_lint.md", "book_link_audit.*",
    "name_*", "completed_name_repair_apply.*",
    "confirmed_term_drift_repair_apply.*",
    "decision_article_alias_repair_apply.*", "name_only_fastpath_apply.*",
    "consistency_diff.md", "consolidation_diff.md", "finalize_diff.md",
    "note_policy_diff.md", "pending_backtrack_reconcile.*",
    "recalibrate_critic_report.json", "round164_targeted_repair_report.*",
    "style_profile_audit.*", "term_form_contracts.*", "usage_reconcile.json",
    "_name_drift_vetting.json", "化身博士.md", "translated_full.md",
)

DERIVED_INPUT_FILES = (
    "book_profile.json", "story_graph.json", "term_form_contracts.json",
    "term_form_contracts.json.bak",
)


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _json_list(raw: Any) -> List[str]:
    try:
        value = json.loads(raw or "[]")
    except (TypeError, json.JSONDecodeError):
        return []
    return [str(x) for x in value if isinstance(x, str) and x.strip()]


def _has_marker(value: str) -> bool:
    norm = normalize_source_for_match(value)
    for marker in JEKYLL_MARKERS:
        if marker.isascii():
            # Word boundaries avoid ``hyde`` matching ``aldehydes`` and
            # ``carew`` matching ``careworn`` in legitimate source prose.
            pattern = rf"(?<![0-9a-z]){re.escape(marker)}(?![0-9a-z])"
            if re.search(pattern, norm):
                return True
        elif marker in norm:
            return True
    return False


def _corpus_norm(input_dir: Path) -> str:
    text = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted(input_dir.glob("ch*.md"))
    )
    return normalize_source_for_match(text)


def _decision_plan(db_path: Path, corpus_norm: str) -> Dict[str, Any]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute(
            "SELECT * FROM decision_db ORDER BY id"
        )]
        absent = [
            row for row in rows
            if normalize_source_for_match(str(row.get("source_key") or ""))
            and normalize_source_for_match(str(row.get("source_key") or ""))
            not in corpus_norm
        ]
        ids = [int(row["id"]) for row in absent]
        impacts: List[Dict[str, Any]] = []
        if ids:
            placeholders = ",".join("?" for _ in ids)
            impacts = [dict(r) for r in con.execute(
                f"SELECT * FROM decision_impact WHERE decision_id IN ({placeholders})",
                tuple(ids),
            )]
    finally:
        con.close()
    return {"rows": absent, "ids": ids, "impacts": impacts}


def _registry_plan(db_path: Path, bad_chunk_ids: Sequence[str],
                   extra_chapters: Sequence[str]) -> Dict[str, Any]:
    bad_chunks = set(bad_chunk_ids)
    extra = set(extra_chapters)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute(
            "SELECT * FROM entity_registry ORDER BY id"
        )]
    finally:
        con.close()

    delete: List[Dict[str, Any]] = []
    clean: List[Dict[str, Any]] = []
    for row in rows:
        chapter = str(row.get("first_seen_chunk") or "").split("_chunk", 1)[0]
        canonical = str(row.get("canonical_name") or "")
        if _has_marker(canonical) or chapter in extra or \
                str(row.get("first_seen_chunk") or "") in bad_chunks:
            delete.append(row)
            continue

        removed: List[str] = []
        changed: Dict[str, List[str]] = {}
        # Only quarantines carrying explicit old-book markers are removed from
        # surviving Dune entities.  Chinese aliases cannot be tested against the
        # English corpus; doing so would delete legitimate variants such as
        # 保罗 from 保罗·厄崔迪.  Cross-person alias conflicts remain the
        # responsibility of name-authority-align, not this identity repair.
        for field in ("source_names", "variant_names"):
            original = _json_list(row.get(field))
            kept = []
            for alias in original:
                if _has_marker(alias):
                    removed.append(alias)
                else:
                    kept.append(alias)
            if kept != original:
                changed[field] = kept
        original_context = _json_list(row.get("context_names"))
        kept_context = [x for x in original_context if not _has_marker(x)]
        if kept_context != original_context:
            removed.extend(x for x in original_context if _has_marker(x))
            changed["context_names"] = kept_context
        if changed:
            changed["quarantined_names"] = list(dict.fromkeys(
                _json_list(row.get("quarantined_names")) + removed
            ))
            changed["review_reason"] = (
                str(row.get("review_reason") or "")
                + " | Round165 source-boundary cleanup: quarantined cross-book aliases"
            ).strip(" |")
            clean.append({"row": row, "changes": changed, "removed": removed})
    return {"delete": delete, "clean": clean, "total": len(rows)}


def _artifact_plan(root: Path, bad_chunk_ids: Sequence[str],
                   extra_chapters: Sequence[str]) -> Dict[str, Any]:
    files: List[Path] = []
    for chunk_id in bad_chunk_ids:
        chapter = chunk_id.split("_chunk", 1)[0]
        chapter_dir = root / "output" / chapter
        if chapter_dir.is_dir():
            files.extend(sorted(chapter_dir.glob(f"{chunk_id}_*")))
    dirs = [root / "output" / ch for ch in extra_chapters
            if (root / "output" / ch).is_dir()]
    global_files: List[Path] = []
    for rel in DERIVED_INPUT_FILES:
        path = root / "input" / rel
        if path.exists():
            global_files.append(path)
    for pattern in DERIVED_OUTPUT_PATTERNS:
        global_files.extend(sorted((root / "output").glob(pattern)))
    # Keep incident snapshots, logs, ledgers, and the quarantine tree itself.
    global_files = [p for p in dict.fromkeys(global_files)
                    if p.is_file() and "output/incidents" not in p.as_posix()
                    and "output/quarantine" not in p.as_posix()]
    return {"chunk_files": list(dict.fromkeys(files)), "chapter_dirs": dirs,
            "global_files": global_files}


def _move_file(root: Path, path: Path, qdir: Path) -> str:
    rel = path.relative_to(root)
    dest = qdir / "artifacts" / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dest))
    return str(dest.relative_to(root))


def _move_dir(root: Path, path: Path, qdir: Path) -> str:
    rel = path.relative_to(root)
    dest = qdir / "artifacts" / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(dest))
    return str(dest.relative_to(root))


def _archive_db(path: Path, qdir: Path) -> str:
    dest = qdir / "db" / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    return str(dest)


def _apply_workflow(root: Path, extra_chapters: Sequence[str]) -> Dict[str, Any]:
    from src.config import config
    scheduler = TaskScheduler(db_path=str(root / "db" / "workflow.db"))
    chunker = SmartChunker(
        soft_limit=config.chunker.get("soft_limit", 1000),
        hard_limit=config.chunker.get("hard_limit", 2500),
        verbose=False,
    )
    chapters: Dict[str, Any] = {}
    for path in sorted((root / "input").glob("ch*.md")):
        cid = path.stem
        chunks = chunker.split_markdown(path.read_text(encoding="utf-8"))
        chapters[cid] = scheduler.init_chapter_tasks(cid, chunks, force=False)
    extra_ids = [
        row[0] for row in scheduler.conn.execute(
            "SELECT chunk_id FROM chunk_tasks WHERE chapter_id IN (%s)"
            % ",".join("?" for _ in extra_chapters),
            tuple(extra_chapters),
        )
    ] if extra_chapters else []
    scheduler.delete_tasks(extra_ids)
    return {"chapters": chapters, "extra_rows_removed": extra_ids}


def _apply_decision(db_path: Path, plan: Dict[str, Any]) -> None:
    ids = plan["ids"]
    if not ids:
        return
    con = sqlite3.connect(str(db_path))
    try:
        placeholders = ",".join("?" for _ in ids)
        con.execute(f"DELETE FROM decision_impact WHERE decision_id IN ({placeholders})",
                    tuple(ids))
        con.execute(f"DELETE FROM decision_db WHERE id IN ({placeholders})",
                    tuple(ids))
        con.commit()
    finally:
        con.close()


def _apply_registry(db_path: Path, plan: Dict[str, Any]) -> None:
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        for row in plan["delete"]:
            con.execute("DELETE FROM entity_registry WHERE id = ?", (row["id"],))
        for item in plan["clean"]:
            row = item["row"]
            changes = item["changes"]
            assignments = []
            values = []
            for field, value in changes.items():
                assignments.append(f"{field} = ?")
                if field == "review_reason":
                    values.append(str(value))
                else:
                    values.append(json.dumps(value, ensure_ascii=False))
            assignments.append("updated_at = CURRENT_TIMESTAMP")
            values.append(row["id"])
            con.execute(
                "UPDATE entity_registry SET " + ", ".join(assignments) + " WHERE id = ?",
                tuple(values),
            )
        con.commit()
    finally:
        con.close()


def _write_report(root: Path, qdir: Path, payload: Dict[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    (qdir / "repair_report.json").write_text(text, encoding="utf-8")
    path = root / "output" / "book_identity_repair.json"
    path.write_text(text, encoding="utf-8")
    lines = [
        "# 全书身份污染隔离报告",
        "",
        f"- 模式: {payload['mode']}",
        f"- 时间: {payload['at']}",
        f"- 隔离目录: `{payload['quarantine_dir']}`",
        f"- workflow 源文错位: {payload['workflow']['mismatched']}",
        f"- workflow 旧章节: {len(payload['workflow']['extra_chapters'])} "
        f"({', '.join(payload['workflow']['extra_chapters']) or '-'})",
        f"- Decision 跨书条目: {payload['decisions']['count']}",
        f"- 实体删除/清理: {payload['entities']['delete']} / {payload['entities']['clean']}",
        f"- 隔离 chunk 文件: {payload['artifacts']['chunk_files']}",
        f"- 隔离旧章目录: {payload['artifacts']['chapter_dirs']}",
        f"- 隔离全局陈旧制品: {payload['artifacts']['global_files']}",
        "",
        "应用后必须重跑 `style-profile --force`、受影响章节的 `pipeline`，",
        "再按一键流程重建 final/lint/gate。旧 final 未被编辑，全部保留在隔离区。",
        "",
    ]
    (qdir / "repair_report.md").write_text("\n".join(lines), encoding="utf-8")
    (root / "output" / "book_identity_repair.md").write_text(
        "\n".join(lines), encoding="utf-8")


def build_plan(root: Path) -> Dict[str, Any]:
    from src.config import config
    wf = workflow_source_freshness(
        root / "db" / "workflow.db", root / "input",
        soft_limit=config.chunker.get("soft_limit", 1000),
        hard_limit=config.chunker.get("hard_limit", 2500),
    )
    details = wf.get("details") or {}
    bad_ids = [str(x.get("chunk_id")) for x in details.get("mismatched_chunks") or []]
    extra_chapters = [str(x) for x in details.get("extra_chapters") or []]
    corpus = _corpus_norm(root / "input")
    decisions = _decision_plan(root / "db" / "decision_db.sqlite", corpus)
    entities = _registry_plan(
        root / "db" / "decision_db.sqlite", bad_ids, extra_chapters)
    artifacts = _artifact_plan(root, bad_ids, extra_chapters)
    return {
        "workflow": {
            "status": wf.get("status"),
            "mismatched": len(bad_ids),
            "mismatched_ids": bad_ids,
            "extra_chapters": extra_chapters,
        },
        "decisions": {
            "count": len(decisions["ids"]),
            "ids": decisions["ids"],
            "rows": decisions["rows"],
            "impacts": decisions["impacts"],
        },
        "entities": entities,
        "artifacts": artifacts,
        "input_chapters": chapter_manifest(root / "input"),
    }


def _acquire_lock(root: Path):
    path = root / "db" / ".sagatrans.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise RuntimeError(f"production lock is held: {path}")
    os.ftruncate(fd, 0)
    os.write(fd, f"pid={os.getpid()} started={_now()} cmd=repair_book_identity_contamination.py\n".encode())
    return fd


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(PROJECT))
    parser.add_argument("--apply", action="store_true", help="execute; default dry-run")
    parser.add_argument("--quarantine-dir", default="")
    args = parser.parse_args(argv)

    root = Path(args.project_root).resolve()
    plan = build_plan(root)
    stamp = _dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    qdir = (Path(args.quarantine_dir).resolve() if args.quarantine_dir
            else root / "output" / "quarantine" / f"round165_book_identity_{stamp}")
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "mode": "apply" if args.apply else "dry-run",
        "at": _now(),
        "quarantine_dir": str(qdir.relative_to(root)) if qdir.is_relative_to(root) else str(qdir),
        "workflow": plan["workflow"],
        "decisions": {"count": plan["decisions"]["count"],
                      "ids": plan["decisions"]["ids"]},
        "entities": {
            "total": plan["entities"]["total"],
            "delete": len(plan["entities"]["delete"]),
            "clean": len(plan["entities"]["clean"]),
            "delete_ids": [int(x["id"]) for x in plan["entities"]["delete"]],
            "clean_ids": [int(x["row"]["id"]) for x in plan["entities"]["clean"]],
        },
        "artifacts": {
            "chunk_files": len(plan["artifacts"]["chunk_files"]),
            "chapter_dirs": len(plan["artifacts"]["chapter_dirs"]),
            "global_files": len(plan["artifacts"]["global_files"]),
        },
    }
    print(json.dumps({k: payload[k] for k in ("mode", "workflow", "decisions", "entities", "artifacts")},
                     ensure_ascii=False, indent=2))
    if not args.apply:
        print(f"quarantine_plan: {qdir}")
        return 0

    lock_fd = _acquire_lock(root)
    try:
        qdir.mkdir(parents=True, exist_ok=True)
        (qdir / "plan.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (qdir / "decision_quarantine.json").write_text(
            json.dumps(plan["decisions"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (qdir / "entity_quarantine.json").write_text(
            json.dumps(plan["entities"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        payload["db_backups"] = [
            _archive_db(root / "db" / "workflow.db", qdir),
            _archive_db(root / "db" / "decision_db.sqlite", qdir),
        ]

        moved_files = [_move_file(root, p, qdir)
                       for p in plan["artifacts"]["chunk_files"]]
        moved_dirs = [_move_dir(root, p, qdir)
                      for p in plan["artifacts"]["chapter_dirs"]]
        moved_global = [_move_file(root, p, qdir)
                        for p in plan["artifacts"]["global_files"]]
        payload["moved"] = {
            "chunk_files": moved_files,
            "chapter_dirs": moved_dirs,
            "global_files": moved_global,
        }

        _apply_decision(root / "db" / "decision_db.sqlite", plan["decisions"])
        _apply_registry(root / "db" / "decision_db.sqlite", plan["entities"])
        workflow_apply = _apply_workflow(root, plan["workflow"]["extra_chapters"])
        payload["workflow_apply"] = workflow_apply
        _write_report(root, qdir, payload)
        print(f"✅ book identity repair applied: {qdir}")
        return 0
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


if __name__ == "__main__":
    raise SystemExit(main())
