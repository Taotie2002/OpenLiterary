"""Round 158: shell tee/finalizer helper tests."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from src.task_logging import now_iso, sha256_file


ROOT = Path(__file__).resolve().parent.parent
TS_RE = re.compile(
    r"^\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+08:00\] ")


def test_task_log_tee_stamps_effective_lines_only(tmp_path):
    log_path = tmp_path / "run.log"
    banner = (
        "\n"
        "   _____                  ______\n"
        "  / ___/____ _____ _____ /_  __/________ _____  _____\n"
        "  \\__ \\/ __ `/ __ `/ __ `// / / ___/ __ `/ __ \\/ ___/\n"
        " ___/ / /_/ / /_/ / /_/ // / / /  / /_/ / / / (__  )\n"
        "/____/\\__,_/\\__, /\\__,_//_/ /_/   \\__,_/_/ /_/____/\n"
        "           /____/\n"
        "\n"
        "  SagaTrans — AI 文学语义编译系统  (散装模块化版)\n"
        "  共 51 个模块 | 散装 = 事实源，整合脚本定期同步\n"
        "\n"
    )
    effective = "🚀 [Pipeline] 启动\n\n[Gate] 18 项通过\n"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "task_log_tee.py"), str(log_path)],
        input=banner + effective, text=True, capture_output=True, check=False,
    )
    assert proc.returncode == 0
    stdout_lines = proc.stdout.splitlines()
    assert len(stdout_lines) == 14
    assert stdout_lines[0] == ""
    assert all(not TS_RE.match(line) for line in stdout_lines[1:7])
    assert "_____                  ______" in stdout_lines[1]
    assert stdout_lines[7] == ""
    assert "SagaTrans — AI 文学语义编译系统" in stdout_lines[8]
    assert "共 51 个模块" in stdout_lines[9]
    assert not TS_RE.match(stdout_lines[8])
    assert not TS_RE.match(stdout_lines[9])
    assert stdout_lines[10] == ""
    assert TS_RE.match(stdout_lines[11]) and "Pipeline" in stdout_lines[11]
    assert stdout_lines[12] == ""
    assert TS_RE.match(stdout_lines[13]) and "Gate" in stdout_lines[13]
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert lines == stdout_lines


def _probe_run_cmd_output(tmp_path: Path, *, with_tee: bool) -> tuple[str, str, str]:
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / "translate_book.sh",
                 scripts / "translate_book.sh")
    if with_tee:
        shutil.copy2(ROOT / "scripts" / "task_log_tee.py",
                     scripts / "task_log_tee.py")
    child = scripts / "child.sh"
    child.write_text(
        "#!/usr/bin/env bash\n"
        "cat <<'EOF'\n"
        "\n"
        "   _____                  ______\n"
        "  / ___/____ _____ _____ /_  __/________ _____  _____\n"
        "  \\__ \\/ __ `/ __ `/ __ `// / / ___/ __ `/ __ \\/ ___/\n"
        " ___/ / /_/ / /_/ / /_/ // / / /  / /_/ / / / (__  )\n"
        "/____/\\__,_/\\__, /\\__,_//_/ /_/   \\__,_/_/ /_/____/\n"
        "           /____/\n"
        "  SagaTrans — AI 文学语义编译系统  (散装模块化版)\n"
        "  共 51 个模块 | 散装 = 事实源，整合脚本定期同步\n"
        "\n"
        "alpha\n"
        "\n"
        "beta\n"
        "EOF\n",
        encoding="utf-8",
    )
    child.chmod(0o755)
    probe = scripts / "probe.sh"
    probe.write_text(
        "#!/usr/bin/env bash\n"
        "set -uo pipefail\n"
        'HERE="$(cd "$(dirname "$0")" && pwd)"\n'
        'source "$HERE/translate_book.sh"\n'
        "trap - EXIT\n"
        "assert_instance_lock_intact() { :; }\n"
        'SAGATRANS_RUN_LOG="$1"\n'
        "export SAGATRANS_RUN_LOG\n"
        'run_cmd bash "$HERE/child.sh"\n',
        encoding="utf-8",
    )
    probe.chmod(0o755)
    log_path = tmp_path / "run.log"
    proc = subprocess.run(
        ["bash", str(probe), str(log_path)], text=True,
        capture_output=True, check=False, timeout=30,
    )
    return proc.stdout, proc.stderr, log_path.read_text(encoding="utf-8")


def test_run_cmd_tee_path_timestamps_stdout_and_log(tmp_path):
    stdout, stderr, log = _probe_run_cmd_output(tmp_path, with_tee=True)
    lines = stdout.splitlines()
    assert lines == log.splitlines()
    assert len(lines) == 13
    assert lines[0] == ""
    assert all(not TS_RE.match(line) for line in lines[1:7])
    assert "SagaTrans — AI 文学语义编译系统" in lines[7] and not TS_RE.match(lines[7])
    assert "共 51 个模块" in lines[8] and not TS_RE.match(lines[8])
    assert lines[9] == ""
    assert TS_RE.match(lines[10]) and "alpha" in lines[10]
    assert lines[11] == ""
    assert TS_RE.match(lines[12]) and "beta" in lines[12]
    assert stderr == ""


def test_run_cmd_without_tee_fallback_timestamps_stdout_and_log(tmp_path):
    stdout, stderr, log = _probe_run_cmd_output(tmp_path, with_tee=False)
    lines = stdout.splitlines()
    assert lines == log.splitlines()
    assert len(lines) == 13
    assert lines[0] == ""
    assert all(not TS_RE.match(line) for line in lines[1:7])
    assert "SagaTrans — AI 文学语义编译系统" in lines[7] and not TS_RE.match(lines[7])
    assert "共 51 个模块" in lines[8] and not TS_RE.match(lines[8])
    assert lines[9] == ""
    assert TS_RE.match(lines[10]) and "alpha" in lines[10]
    assert lines[11] == ""
    assert TS_RE.match(lines[12]) and "beta" in lines[12]
    assert stderr == ""


def test_task_log_finalizer_recomputes_seal(tmp_path):
    run_id = "20261116T150401-12345"
    jsonl = tmp_path / f"{run_id}.jsonl"
    log = tmp_path / f"{run_id}.log"
    rows = [
        {"ts": now_iso(), "seq": 1, "run_id": run_id, "command": "pipeline",
         "stage": "RUN", "event": "run_start", "status": "running"},
        {"ts": now_iso(), "seq": 2, "run_id": run_id, "command": "pipeline",
         "stage": "RUN", "event": "run_end", "status": "ok"},
    ]
    jsonl.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                     encoding="utf-8")
    log.write_text("console line\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "task_log_finalize.py"),
         "--run-id", run_id, "--log-dir", str(tmp_path)],
        text=True, capture_output=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    seal = json.loads((tmp_path / f"{run_id}.sha256").read_text(encoding="utf-8"))
    assert seal["sealed_by"] == "shell_finalizer"
    assert seal["jsonl_sha256"] == sha256_file(jsonl)
    assert seal["log_sha256"] == sha256_file(log)
    assert seal["validation"]["ok"] is True
