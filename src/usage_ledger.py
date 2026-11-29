"""Append-only LLM usage ledger.

One JSONL line represents one billable model request at a project boundary:
one OpenAI-compatible HTTP attempt, or one System One SDK batch.  The ledger
is deliberately independent from per-process cumulative counters and from the
short-lived cost summary.  Prompt bodies and model responses are never stored;
only hashes and lengths are retained.
"""
from __future__ import annotations

import contextlib
import builtins
import hashlib
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


USAGE_LEDGER_SCHEMA_VERSION = 1
USAGE_LEDGER_PATH_ENV = "SAGATRANS_USAGE_LEDGER_PATH"
USAGE_LEDGER_DISABLE_ENV = "SAGATRANS_USAGE_LEDGER"
USAGE_LEDGER_STRICT_ENV = "SAGATRANS_USAGE_LEDGER_STRICT"
USAGE_LEDGER_ALLOW_DETACHED_ENV = "SAGATRANS_USAGE_LEDGER_ALLOW_DETACHED"
DEFAULT_USAGE_LEDGER_REL = Path("output") / "ledger" / "llm_calls.jsonl"

_USAGE_CONTEXT_STATE_ATTR = "_sagatrans_usage_context_local"


def _shared_usage_context_local() -> threading.local:
    """Share usage context across the scattered and generated module copies.

    The generated ``src/translator_agent.py`` is a repository-mode snapshot:
    some classes (notably the System One backends) are rebound to their
    ``src.*`` module implementations.  Without a process-wide thread-local,
    the monolith's ``usage_scope`` and the imported backend's
    ``current_usage_context`` are two different objects, so a critic call loses
    its chunk/stage/logical-call id.
    """
    state = getattr(builtins, _USAGE_CONTEXT_STATE_ATTR, None)
    if not isinstance(state, threading.local):
        state = threading.local()
        setattr(builtins, _USAGE_CONTEXT_STATE_ATTR, state)
    return state


_usage_context_local = _shared_usage_context_local()
_usage_uid_lock = threading.Lock()
_usage_uid_counter = 0
_USAGE_SCOPE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _usage_project_root() -> Path:
    try:
        return Path(__file__).resolve().parent.parent
    except (NameError, OSError):
        return Path.cwd()


def _usage_now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _usage_logger():
    """Return the active TaskLogger without requiring it at import time."""
    try:
        return get_active_logger()  # type: ignore[name-defined]
    except Exception:
        pass
    try:
        from src.task_logging import get_active_logger as _get_logger
        _logger = _get_logger()
        if _logger is not None:
            return _logger
    except Exception:
        pass
    # Repository-mode monolith: System One backends are imported from
    # ``src.judges.typesafe_backend`` while the active logger lives in
    # ``src.translator_agent``.  The two module identities deliberately exist,
    # so fall back to the monolith's process-wide logger binding.
    for _module_name in ("src.translator_agent", "__main__"):
        _module = sys.modules.get(_module_name)
        if _module is None:
            continue
        _logger = getattr(_module, "_ACTIVE_LOGGER", None)
        if _logger is not None:
            return _logger
    return None


def _usage_env_truthy(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _usage_is_pytest_process() -> bool:
    """Return True while a pytest test is executing in this process tree."""
    return bool(str(os.environ.get("PYTEST_CURRENT_TEST") or "").strip())


def usage_ledger_path(root: Optional[Path] = None) -> Path:
    """Resolve the ledger path, preferring the explicit environment override."""
    override = str(os.environ.get(USAGE_LEDGER_PATH_ENV) or "").strip()
    if override:
        path = Path(override).expanduser()
        return path if path.is_absolute() else (Path(root or _usage_project_root()) / path)
    logger = _usage_logger()
    base = Path(root) if root is not None else (
        Path(getattr(logger, "root", _usage_project_root())) if logger is not None
        else _usage_project_root()
    )
    return base / DEFAULT_USAGE_LEDGER_REL


def _usage_new_uid(prefix: str = "call") -> str:
    global _usage_uid_counter
    with _usage_uid_lock:
        _usage_uid_counter += 1
        counter = _usage_uid_counter
    return f"{prefix}-{os.getpid()}-{time.time_ns()}-{counter:06d}"


def new_logical_call_id(prefix: str = "logical") -> str:
    """Create an id shared by retries/batches stemming from one logical call."""
    return _usage_new_uid(prefix)


class _UsageScope:
    def __init__(self, fields: Dict[str, Any]):
        self._fields = dict(fields or {})
        self._previous: Optional[Dict[str, Any]] = None

    def __enter__(self):
        self._previous = dict(getattr(_usage_context_local, "context", {}) or {})
        merged = dict(self._previous)
        for key, value in self._fields.items():
            if value is not None:
                merged[str(key)] = value
        _usage_context_local.context = merged
        return merged

    def __exit__(self, exc_type, exc, tb):
        _usage_context_local.context = dict(self._previous or {})
        return False


def usage_scope(**fields: Any) -> _UsageScope:
    """Set/merge per-call ledger fields for the enclosed model calls."""
    return _UsageScope(fields)


def current_usage_context() -> Dict[str, Any]:
    return dict(getattr(_usage_context_local, "context", {}) or {})


def _usage_digest_text(text: Any) -> Tuple[Optional[str], Optional[int]]:
    if text is None:
        return None, None
    if not isinstance(text, str):
        text = str(text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), len(text)


def _usage_optional_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _usage_parse_ts(value: Any) -> Optional[datetime]:
    """Parse an ISO timestamp; date-only filters are handled by the caller."""
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed


def _usage_append(record: Dict[str, Any], path: Path) -> bool:
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    strict = _usage_env_truthy(USAGE_LEDGER_STRICT_ENV)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        import fcntl
        with open(path, "a", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return True
    except Exception as exc:
        message = f"⚠️ [UsageLedger] 写入失败 {path}: {exc}"
        if strict:
            raise RuntimeError(message) from exc
        print(message, file=sys.stderr)
        return False


def record_llm_call(
    *,
    backend: str,
    provider: str = "",
    model: str = "",
    role: str = "",
    input_tokens: Any = None,
    output_tokens: Any = None,
    total_tokens: Any = None,
    token_source: str = "",
    status: str = "ok",
    http_status: Any = None,
    latency_ms: Any = None,
    finish_reason: Any = None,
    reasoning_chars: Any = None,
    content_chars: Any = None,
    error_class: str = "",
    prompt: Any = None,
    response: Any = None,
    effort: Any = None,
    max_tokens: Any = None,
    temperature: Any = None,
    logical_call_id: str = "",
    batch_index: Any = None,
    batch_count: Any = None,
    transport_attempt: Any = 0,
    question_count: Any = None,
    cached_input_tokens: Any = None,
    reasoning_tokens: Any = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Append one billable-call record.

    Detached calls (unit tests, ad-hoc scripts) are ignored unless an explicit
    ledger path or ``SAGATRANS_USAGE_LEDGER_ALLOW_DETACHED=1`` is supplied.
    This prevents the test suite from polluting the production ledger.
    """
    if not _usage_env_truthy(USAGE_LEDGER_DISABLE_ENV, default=True):
        return None

    logger = _usage_logger()
    explicit_path = bool(str(os.environ.get(USAGE_LEDGER_PATH_ENV) or "").strip())
    allow_detached = _usage_env_truthy(USAGE_LEDGER_ALLOW_DETACHED_ENV)
    if _usage_is_pytest_process() and not explicit_path:
        return None
    if logger is None and not explicit_path and not allow_detached:
        return None

    prompt_sha, prompt_chars = _usage_digest_text(prompt)
    response_sha, response_chars = _usage_digest_text(response)
    in_tok = _usage_optional_int(input_tokens)
    out_tok = _usage_optional_int(output_tokens)
    tot_tok = _usage_optional_int(total_tokens)
    if tot_tok is None and in_tok is not None and out_tok is not None:
        tot_tok = in_tok + out_tok
    if not token_source:
        token_source = "provider_usage" if in_tok is not None and out_tok is not None else "unavailable"

    ctx = current_usage_context()
    run_id = str(
        ctx.get("run_id")
        or getattr(logger, "run_id", "")
        or os.environ.get("SAGATRANS_RUN_ID")
        or f"detached-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    )
    command = str(ctx.get("command") or getattr(logger, "command", "") or "unknown")
    call_uid = _usage_new_uid("llm")
    logical_id = str(logical_call_id or ctx.get("logical_call_id") or call_uid)

    record: Dict[str, Any] = {
        "schema_version": USAGE_LEDGER_SCHEMA_VERSION,
        "call_uid": call_uid,
        "ts": _usage_now_iso(),
        "run_id": run_id,
        "command": command,
        "pid": os.getpid(),
        "chapter_id": str(ctx.get("chapter_id") or ""),
        "chunk_id": str(ctx.get("chunk_id") or ""),
        "stage": str(ctx.get("stage") or ""),
        "task_type": str(ctx.get("task_type") or ""),
        "logical_call_id": logical_id,
        "batch_index": _usage_optional_int(batch_index),
        "batch_count": _usage_optional_int(batch_count),
        "transport_attempt": _usage_optional_int(transport_attempt),
        "scheduler_retry": _usage_optional_int(ctx.get("scheduler_retry")),
        "quality_retry": _usage_optional_int(ctx.get("quality_retry")),
        "backtrack_round": _usage_optional_int(ctx.get("backtrack_round")),
        "rescue_attempt": _usage_optional_int(ctx.get("rescue_attempt")),
        "backend": str(backend or ""),
        "provider": str(provider or ""),
        "model": str(model or ""),
        "role": str(role or ctx.get("role") or ""),
        "effort": str(effort) if effort is not None else None,
        "max_tokens": _usage_optional_int(max_tokens),
        "temperature": float(temperature) if isinstance(temperature, (int, float)) else None,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "cached_input_tokens": _usage_optional_int(cached_input_tokens),
        "reasoning_tokens": _usage_optional_int(reasoning_tokens),
        "token_source": token_source,
        "status": str(status or ""),
        "http_status": _usage_optional_int(http_status),
        "latency_ms": _usage_optional_int(latency_ms),
        # Additive fields (schema v1 stays readable): a 200 response can fail
        # after consuming the completion budget.  Without finish_reason and
        # reasoning/content lengths the ledger cannot distinguish "model
        # refused" from "reasoning consumed every completion token".
        "finish_reason": str(finish_reason) if finish_reason is not None else None,
        "reasoning_chars": _usage_optional_int(reasoning_chars),
        "content_chars": _usage_optional_int(content_chars),
        "error_class": str(error_class or ""),
        "question_count": _usage_optional_int(question_count),
        "prompt_sha256": prompt_sha,
        "prompt_chars": prompt_chars,
        "response_sha256": response_sha,
        "response_chars": response_chars,
    }
    if extra:
        for key, value in extra.items():
            record.setdefault(str(key), value)
    _usage_append(record, usage_ledger_path())
    return record


def read_usage_ledger(
    path: Optional[Path] = None,
    *,
    since: str = "",
    until: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    ledger_path = Path(path) if path is not None else usage_ledger_path()
    records: List[Dict[str, Any]] = []
    seen = set()
    stats = {
        "ledger_path": str(ledger_path),
        "lines": 0,
        "malformed": 0,
        "duplicates": 0,
        "invalid_schema": 0,
    }
    since_s = str(since or "").strip()
    until_s = str(until or "").strip()
    if len(since_s) == 10:
        since_s += "T00:00:00"
    if len(until_s) == 10:
        until_s += "T23:59:59.999999"
    since_dt = _usage_parse_ts(since_s) if since_s else None
    until_dt = _usage_parse_ts(until_s) if until_s else None
    try:
        handle = open(ledger_path, "r", encoding="utf-8")
    except OSError:
        return records, stats
    with handle:
        try:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        except (ImportError, OSError):
            pass
        for raw in handle:
            stats["lines"] += 1
            try:
                record = json.loads(raw)
            except json.JSONDecodeError:
                stats["malformed"] += 1
                continue
            if not isinstance(record, dict):
                stats["malformed"] += 1
                continue
            if record.get("schema_version") != USAGE_LEDGER_SCHEMA_VERSION:
                stats["invalid_schema"] += 1
                continue
            call_uid = str(record.get("call_uid") or "")
            if not call_uid:
                stats["malformed"] += 1
                continue
            if call_uid in seen:
                stats["duplicates"] += 1
                continue
            if since_dt is not None or until_dt is not None:
                ts_dt = _usage_parse_ts(record.get("ts"))
                if ts_dt is None:
                    stats["malformed"] += 1
                    continue
                if since_dt is not None and ts_dt < since_dt:
                    continue
                if until_dt is not None and ts_dt > until_dt:
                    continue
            seen.add(call_uid)
            records.append(record)
    return records, stats


def _usage_matches_filters(record: Dict[str, Any], *, run_id: str = "",
                           chapter_id: str = "", chunk_id: str = "",
                           model: str = "", stage: str = "") -> bool:
    for field, expected in (
        ("run_id", run_id), ("chapter_id", chapter_id), ("chunk_id", chunk_id),
        ("model", model), ("stage", stage),
    ):
        if expected and str(record.get(field) or "") != expected:
            return False
    return True


def _usage_token_bucket(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(rows)
    exact = 0
    estimated = 0
    unavailable = 0
    inp = 0
    out = 0
    total = 0
    for row in rows:
        source = str(row.get("token_source") or "unavailable")
        if source == "provider_usage":
            exact += 1
        elif source in {"mock_estimate", "estimated"}:
            estimated += 1
        else:
            unavailable += 1
        inp += int(row.get("input_tokens") or 0)
        out += int(row.get("output_tokens") or 0)
        total += int(row.get("total_tokens") or 0)
    return {
        "calls": len(rows),
        "exact_calls": exact,
        "estimated_calls": estimated,
        "unavailable_calls": unavailable,
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": total,
    }


def build_usage_report(
    *,
    root: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
    since: str = "",
    until: str = "",
    run_id: str = "",
    chapter_id: str = "",
    chunk_id: str = "",
    model: str = "",
    stage: str = "",
    group_by: str = "stage",
) -> Dict[str, Any]:
    path = Path(ledger_path) if ledger_path is not None else usage_ledger_path(root)
    records, stats = read_usage_ledger(path, since=since, until=until)
    records = [
        row for row in records
        if _usage_matches_filters(
            row, run_id=run_id, chapter_id=chapter_id, chunk_id=chunk_id,
            model=model, stage=stage,
        )
    ]
    allowed = {"stage", "model", "provider", "backend", "chapter_id", "chunk_id",
               "run_id", "task_type", "role", "status"}
    group_key = group_by if group_by in allowed else "stage"
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in records:
        if group_key == "model":
            key = f"{row.get('provider') or '?'}/{row.get('model') or '?'}"
        else:
            key = str(row.get(group_key) or "UNKNOWN")
        grouped.setdefault(key, []).append(row)
    groups = {
        key: _usage_token_bucket(rows)
        for key, rows in sorted(grouped.items(), key=lambda kv: (-sum(int(r.get("total_tokens") or 0) for r in kv[1]), kv[0]))
    }
    return {
        "schema_version": USAGE_LEDGER_SCHEMA_VERSION,
        "generated_at": _usage_now_iso(),
        "ledger_path": str(path),
        "filters": {
            "since": since, "until": until, "run_id": run_id,
            "chapter_id": chapter_id, "chunk_id": chunk_id,
            "model": model, "stage": stage, "group_by": group_key,
        },
        "ledger_stats": stats,
        "totals": _usage_token_bucket(records),
        "groups": groups,
        "by_stage": {
            key: _usage_token_bucket(rows)
            for key, rows in sorted(
                ((k, [r for r in records if str(r.get("stage") or "UNKNOWN") == k])
                 for k in {str(r.get("stage") or "UNKNOWN") for r in records}),
                key=lambda kv: kv[0],
            )
        },
        "by_token_source": {
            key: sum(1 for r in records if str(r.get("token_source") or "unavailable") == key)
            for key in sorted({str(r.get("token_source") or "unavailable") for r in records})
        },
    }


def format_usage_report(report: Dict[str, Any]) -> str:
    totals = report.get("totals") or {}
    stats = report.get("ledger_stats") or {}
    lines = [
        "# SagaTrans LLM Usage Ledger",
        "",
        f"- ledger: {report.get('ledger_path')}",
        f"- lines: {stats.get('lines', 0)}; malformed: {stats.get('malformed', 0)}; "
        f"duplicates: {stats.get('duplicates', 0)}; invalid_schema: {stats.get('invalid_schema', 0)}",
        f"- calls: {totals.get('calls', 0)}; exact: {totals.get('exact_calls', 0)}; "
        f"estimated: {totals.get('estimated_calls', 0)}; unavailable: {totals.get('unavailable_calls', 0)}",
        f"- tokens: input={totals.get('input_tokens', 0):,} "
        f"output={totals.get('output_tokens', 0):,} total={totals.get('total_tokens', 0):,}",
        "",
        f"## By {(report.get('filters') or {}).get('group_by', 'stage')}",
        "",
        "| group | calls | exact | input | output | total |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, bucket in (report.get("groups") or {}).items():
        lines.append(
            f"| {key} | {bucket.get('calls', 0)} | {bucket.get('exact_calls', 0)} | "
            f"{bucket.get('input_tokens', 0):,} | {bucket.get('output_tokens', 0):,} | "
            f"{bucket.get('total_tokens', 0):,} |"
        )
    return "\n".join(lines) + "\n"


def reconcile_usage_ledger(
    *,
    root: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
    require_critic: bool = False,
    require_identified_critic: bool = False,
    critic_chunk_ids: Optional[Sequence[str]] = None,
    chapter_id: str = "",
    chunk_id: str = "",
    run_id: str = "",
) -> Dict[str, Any]:
    root = Path(root) if root is not None else _usage_project_root()
    path = Path(ledger_path) if ledger_path is not None else usage_ledger_path(root)
    chapter_id = str(chapter_id or "").strip()
    chunk_id = str(chunk_id or "").strip()
    run_id = str(run_id or "").strip()
    critic_ids = {
        str(value).strip() for value in (critic_chunk_ids or [])
        if str(value).strip()
    }
    for name, value in (("chapter_id", chapter_id), ("chunk_id", chunk_id),
                        ("run_id", run_id)):
        if value and not _USAGE_SCOPE_ID_RE.fullmatch(value):
            raise ValueError(f"非法 {name}: {value!r}")
    all_records, stats = read_usage_ledger(path)
    records = [
        row for row in all_records
        if _usage_matches_filters(
            row, run_id=run_id, chapter_id=chapter_id, chunk_id=chunk_id,
        )
    ]
    # Some legitimate recalibration paths execute System One before attaching
    # chapter/chunk scope.  Keep those rows available for logical-ID matching;
    # they cannot be credited unless a critic report names the exact ID.
    if chapter_id or chunk_id:
        seen_call_uids = {str(r.get("call_uid") or "") for r in records}
        for row in all_records:
            if str(row.get("backend") or "") != "typesafe_system_one":
                continue
            if str(row.get("chunk_id") or ""):
                continue
            uid = str(row.get("call_uid") or "")
            if uid and uid not in seen_call_uids:
                records.append(row)
                seen_call_uids.add(uid)
    failures: List[str] = []
    warnings: List[str] = []
    if stats.get("malformed"):
        failures.append(f"ledger 有 {stats['malformed']} 条 malformed 行")
    if stats.get("duplicates"):
        failures.append(f"ledger 有 {stats['duplicates']} 个重复 call_uid")
    if stats.get("invalid_schema"):
        failures.append(f"ledger 有 {stats['invalid_schema']} 条 schema_version 不匹配记录")

    provider_rows = [r for r in records if str(r.get("token_source") or "") == "provider_usage"]
    missing_usage = [
        r for r in records
        if str(r.get("status") or "") == "ok"
        and str(r.get("token_source") or "") not in {"provider_usage", "mock_estimate", "estimated"}
    ]
    if missing_usage:
        failures.append(f"成功调用中有 {len(missing_usage)} 条缺少 provider usage")

    by_chunk: Dict[str, List[Dict[str, Any]]] = {}
    by_logical_id: Dict[str, List[Dict[str, Any]]] = {}
    for row in provider_rows:
        if str(row.get("backend") or "") != "typesafe_system_one":
            continue
        logical_id = str(row.get("logical_call_id") or "")
        if logical_id:
            by_logical_id.setdefault(logical_id, []).append(row)
        row_chunk_id = str(row.get("chunk_id") or "")
        if row_chunk_id:
            by_chunk.setdefault(row_chunk_id, []).append(row)

    critic_reports = 0
    critic_identified_reports = 0
    critic_covered = 0
    critic_mismatches: List[Dict[str, Any]] = []
    output_root = root / "output"
    if chapter_id:
        report_paths = output_root / chapter_id / "**" / "*_critic_report.json"
    else:
        report_paths = output_root / "ch*" / "**" / "*_critic_report.json"
    for report_path in sorted(output_root.glob(str(report_paths.relative_to(output_root)))):
        if "repair_backups" in report_path.parts:
            continue
        report_chunk_id = report_path.name[: -len("_critic_report.json")]
        if chunk_id and report_chunk_id != chunk_id:
            continue
        if critic_ids and report_chunk_id not in critic_ids:
            continue
        critic_reports += 1
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            warnings.append(f"critic 报告不可读: {report_path}")
            continue
        diag = report.get("_backend_diagnostics") or {}
        expected_logical_id = str(diag.get("logical_call_id") or "")
        if expected_logical_id:
            critic_identified_reports += 1
        rows = by_chunk.get(report_chunk_id) or []
        if not rows and not expected_logical_id:
            warnings.append(f"{report_chunk_id}: ledger 无当前可核对的 System One 记录")
            continue
        if not expected_logical_id:
            warnings.append(
                f"{report_chunk_id}: critic 报告缺少 logical_call_id，不能证明与账本同源"
            )
            continue
        logical_id = expected_logical_id
        group = [
            r for r in rows
            if str(r.get("logical_call_id") or "") == logical_id
        ]
        # Consolidate/recalibrate paths can execute a critic batch under a
        # stable logical_call_id before the per-chunk usage scope is attached.
        # The logical ID is unique and is exactly what the report records, so
        # it is stronger evidence than the row's optional chunk attribution.
        if not group:
            group = list(by_logical_id.get(logical_id) or [])
        if not group:
            if not rows:
                warnings.append(
                    f"{report_chunk_id}: ledger 无当前可核对的 System One 记录")
                continue
            warnings.append(
                f"{report_chunk_id}: critic 报告标记的 logical_call_id 不在账本中"
                f"（{logical_id or 'empty'}）"
            )
            continue
        ins = sum(int(r.get("input_tokens") or 0) for r in group)
        outs = sum(int(r.get("output_tokens") or 0) for r in group)
        exp_in = _usage_optional_int(diag.get("input_tokens"))
        exp_out = _usage_optional_int(diag.get("output_tokens"))
        if exp_in is None and exp_out is None:
            warnings.append(f"{report_chunk_id}: critic 报告缺少 _backend_diagnostics token")
            continue
        critic_covered += 1
        if ((exp_in is not None and ins != exp_in)
                or (exp_out is not None and outs != exp_out)):
            critic_mismatches.append({
                "chunk_id": report_chunk_id,
                "ledger_input": ins, "report_input": exp_in,
                "ledger_output": outs, "report_output": exp_out,
                "logical_call_id": logical_id,
            })
    if critic_mismatches:
        failures.append(f"{len(critic_mismatches)} 个 critic 报告的 token 与账本不一致")
    coverage_denominator = (
        critic_identified_reports if require_identified_critic else critic_reports
    )
    if require_critic and critic_covered < coverage_denominator:
        failures.append(
            f"critic 账本覆盖率不足: {critic_covered}/{coverage_denominator}"
        )

    return {
        "ok": not failures,
        "generated_at": _usage_now_iso(),
        "ledger_path": str(path),
        "filters": {
            "chapter_id": chapter_id, "chunk_id": chunk_id, "run_id": run_id,
            "require_critic": bool(require_critic),
            "require_identified_critic": bool(require_identified_critic),
            "critic_chunk_ids": sorted(critic_ids),
        },
        "ledger_stats": stats,
        "provider_usage_calls": len(provider_rows),
        "critic_reports": critic_reports,
        "critic_identified_reports": critic_identified_reports,
        "critic_covered": critic_covered,
        "critic_mismatches": critic_mismatches[:50],
        "failures": failures,
        "warnings": warnings[:50],
        "warning_count": len(warnings),
    }


def _usage_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_usage_report(path: Path, report: Dict[str, Any]) -> None:
    _usage_write_json(Path(path), report)


def write_usage_reconciliation(path: Path, result: Dict[str, Any]) -> None:
    _usage_write_json(Path(path), result)


__all__ = [
    "USAGE_LEDGER_SCHEMA_VERSION",
    "USAGE_LEDGER_PATH_ENV",
    "USAGE_LEDGER_DISABLE_ENV",
    "USAGE_LEDGER_STRICT_ENV",
    "USAGE_LEDGER_ALLOW_DETACHED_ENV",
    "DEFAULT_USAGE_LEDGER_REL",
    "usage_ledger_path", "new_logical_call_id", "usage_scope",
    "current_usage_context", "record_llm_call", "read_usage_ledger",
    "build_usage_report", "format_usage_report", "reconcile_usage_ledger",
    "write_usage_report", "write_usage_reconciliation",
]
