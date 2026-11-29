"""Round 168: --reset must not break its own persistent run log."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TS_RE = re.compile(
    r"^\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+08:00\] ")


def _assert_all_screen_lines_timestamped(*chunks: str) -> None:
    lines = [line for chunk in chunks for line in chunk.splitlines()]
    assert lines
    for line in lines:
        assert TS_RE.match(line), line


def test_reset_preserves_active_run_log_and_completes(tmp_path: Path):
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / "translate_book.sh",
                 scripts / "translate_book.sh")
    (project / "input").mkdir()
    (project / "input" / "ch01.md").write_text("# 第一章\n", encoding="utf-8")
    (project / "db").mkdir()
    (project / "db" / "workflow.db").write_bytes(b"stale")
    (project / "db" / "decision_db.sqlite").write_bytes(b"stale")
    (project / "output" / "logs" / "runs").mkdir(parents=True)
    (project / "output" / "tmpdir").mkdir()
    (project / "output" / "stale.txt").write_text("old", encoding="utf-8")

    run_id = "20261127T134133-3086253"
    env = os.environ.copy()
    env.update({
        "SAGATRANS_RUN_ID": run_id,
        "SAGATRANS_PYTHON": sys.executable,
        "SAGATRANS_GUARD_LOCK_PATH": str(tmp_path / "guard.lock"),
        "SAGATRANS_ALLOW_CONCURRENT": "1",
        "TMPDIR": str(project / "output" / "tmpdir"),
    })
    proc = subprocess.run(
        [str(scripts / "translate_book.sh"), "--reset"],
        cwd=str(project),
        env=env,
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )

    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "No such file or directory" not in proc.stderr
    _assert_all_screen_lines_timestamped(proc.stdout, proc.stderr)
    assert not (project / "input").exists()
    assert not (project / "db" / "workflow.db").exists()
    assert not (project / "db" / "decision_db.sqlite").exists()
    assert not (project / "output" / "stale.txt").exists()

    run_log = project / "output" / "logs" / "runs" / f"{run_id}.log"
    assert run_log.exists()
    text = run_log.read_text(encoding="utf-8")
    assert f"运行 ID: {run_id}" in text
    assert "历史状态已清空" in text
    assert all(TS_RE.match(line) for line in text.splitlines())


def test_help_output_is_plain(tmp_path: Path):
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / "translate_book.sh",
                 scripts / "translate_book.sh")
    proc = subprocess.run(
        [str(scripts / "translate_book.sh"), "--help"],
        cwd=str(project),
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    lines = proc.stdout.splitlines() + proc.stderr.splitlines()
    assert lines
    assert any(line.startswith("用法:") for line in lines)
    assert all(not TS_RE.match(line) for line in lines)


def test_error_line_is_timestamped_but_usage_is_plain(tmp_path: Path):
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / "translate_book.sh",
                 scripts / "translate_book.sh")
    proc = subprocess.run(
        [str(scripts / "translate_book.sh"), "--not-a-real-option"],
        cwd=str(project),
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode != 0
    lines = proc.stdout.splitlines() + proc.stderr.splitlines()
    error_lines = [line for line in lines if "未知选项" in line]
    usage_lines = [line for line in lines if line.startswith("用法:")]
    assert error_lines and all(TS_RE.match(line) for line in error_lines)
    assert usage_lines and all(not TS_RE.match(line) for line in usage_lines)
