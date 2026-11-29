#!/usr/bin/env python3
"""Timestamp effective console lines and append them to a run log.

Decorative/program-description lines (logo, product title, module summary,
usage and blank separators) are passed through unchanged.
"""
from __future__ import annotations

import datetime as _dt
import re
import sys
from pathlib import Path


CST = _dt.timezone(_dt.timedelta(hours=8), name="Asia/Shanghai")


def _now() -> str:
    return _dt.datetime.now(CST).isoformat(timespec="seconds")


_MODULE_LINE_RE = re.compile(r"^\s*共\s+\d+\s+个模块")
_LOGO_TAIL_RE = re.compile(r"^\s*/____/")


def _is_chrome(text: str) -> bool:
    if not text.strip():
        return True
    if "SagaTrans — AI 文学语义编译系统" in text:
        return True
    if _MODULE_LINE_RE.match(text):
        return True
    if "散装 src/ 聚合 | 全量代码审计快照" in text:
        return True
    if "_____                  ______" in text:
        return True
    if "/ ___/____ _____ _____ /_  __/" in text:
        return True
    if "__ `/ __ `/ __" in text:
        return True
    if "___/ / /_/ / /_/ / /_/ // / / /" in text:
        return True
    if _LOGO_TAIL_RE.match(text):
        return True
    if text.startswith("usage:"):
        return True
    return False


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: task_log_tee.py <run.log>", file=sys.stderr)
        return 2
    path = Path(argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    with open(path, "a", encoding="utf-8", buffering=1) as handle:
        for raw in sys.stdin:
            text = raw.rstrip("\r\n")
            if _is_chrome(text):
                line = f"{text}\n" if text else "\n"
            else:
                line = f"[{_now()}] {text}\n"
            handle.write(line)
            handle.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
