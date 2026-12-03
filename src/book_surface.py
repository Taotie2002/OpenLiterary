"""Deterministic book-surface contract for delivered Markdown.

The chunk pipeline owns sentence quality; this module owns the reader-facing
surface that is assembled after chunks finish: chapter titles/numbers, footnote
anchors, note carriers, and canonical-surface name variants.  It deliberately
separates **audit** (read-only findings bound to a merged-file hash) from
**repair** (small, byte-backed deterministic edits).

Design constraints:

  - No prose rewriting and no free-form LLM repair in the deterministic path.
  - A title contract is the authoritative source for merged H1 headings.
  - Repeated footnote references are legal; only anchors that do not match the
    note's topic are blocking findings.
  - Reports bind to the exact merged bytes and the title-contract bytes.  Gate
    verification re-computes both hashes instead of trusting a stale report.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


TITLE_CONTRACT_SCHEMA_VERSION = 2
BOOK_SURFACE_SCHEMA_VERSION = 1
TITLE_CONTRACT_NAME = "title_contract.json"
SOURCE_GLOSSARY_NAME = "source_glossary.json"
SOURCE_GLOSSARY_SCHEMA_VERSION = 1
SURFACE_REPORT_JSON = "book_surface_audit.json"
SURFACE_REPORT_MD = "book_surface_audit.md"

_bs_ROMAN_RE = re.compile(r"^[IVXLCDM]+$", re.IGNORECASE)
_bs_CN_NUM = "零一二三四五六七八九"

_bs_FRONT_MATTER_TITLES: Dict[str, str] = {
    "imprint": "版权页",
    "dedication": "题献",
    "preface": "前言",
    "foreword": "序言",
    "introduction": "导言",
    "etymology": "词源",
    "extracts": "摘录",
    "contents": "目录",
    "title page": "书名页",
}
_bs_BACK_MATTER_TITLES: Dict[str, str] = {
    "endnotes": "尾注",
    "end notes": "尾注",
    "notes": "注释",
    "colophon": "版权说明",
    "uncopyright": "公共领域声明",
    "appendix": "附录",
    "glossary": "术语表",
    "terminology": "术语表",
    "index": "索引",
    "bibliography": "参考书目",
}
_bs_BODY_MATTER_TITLES: Dict[str, str] = {
    "epilogue": "尾声",
    "prologue": "序幕",
}

_bs_HEADING_NUMBER_RE = re.compile(
    r"^第\s*([一二三四五六七八九十百千零〇\d]+)\s*([章部卷篇节])")
_bs_PURE_CN_NUMBER_RE = re.compile(r"^[零〇一二三四五六七八九十百千]+$")
_bs_LATIN_HEADING_RE = re.compile(r"^[A-Za-z0-9'’\- ,.():;!?]+$")
_bs_MD_DEF_RE = re.compile(r"^\[\^([^\]]+)\]:\s?(.*)$")
_bs_MD_REF_RE = re.compile(r"\[\^([^\]]+)\](?!:)")
_bs_INLINE_NOTE_RE = re.compile(r"【([^】]{8,})】")
_bs_NOTE_META_PREFIXES = ("译注", "来源", "策略", "依据", "注释", "脚注", "章末注")

_bs_STOP_TERMS = {
    "一个", "一种", "这个", "那个", "这些", "那些", "以及", "但是", "因为",
    "所以", "如果", "并且", "或者", "其中", "对于", "关于", "可以", "不能",
    "没有", "不是", "就是", "已经", "当时", "这里", "那里", "本书", "原文",
    "作者", "译者", "注释", "指的是", "意思", "表示", "称为", "所谓",
}


def _bs_now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _bs_sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _bs_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _bs_atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def _bs_atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _bs_clean_title(value: str) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\[\^[^\]]+\]", "", text)
    text = re.sub(r"^#{1,6}\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _bs_to_cn_number(value: int) -> str:
    if value <= 0:
        return str(value)
    if value < 10:
        return _bs_CN_NUM[value]
    if value < 20:
        return "十" + ("" if value == 10 else _bs_CN_NUM[value - 10])
    if value < 100:
        tens, ones = divmod(value, 10)
        return _bs_CN_NUM[tens] + "十" + ("" if ones == 0 else _bs_CN_NUM[ones])
    if value < 1000:
        hundreds, rest = divmod(value, 100)
        text = _bs_CN_NUM[hundreds] + "百"
        if rest == 0:
            return text
        if rest < 10:
            return text + "零" + _bs_CN_NUM[rest]
        return text + _bs_to_cn_number(rest)
    return str(value)


def _bs_parse_heading_number(value: str) -> Optional[int]:
    text = _bs_clean_title(value)
    m = _bs_HEADING_NUMBER_RE.match(text)
    if m:
        token = m.group(1)
        if token.isdigit():
            return int(token)
        return _bs_cn_token_to_int(token)
    m = re.match(r"^chapter\s+([0-9]+|[ivxlcdm]+)\b", text, re.IGNORECASE)
    if m:
        token = m.group(1)
        if token.isdigit():
            return int(token)
        return _bs_roman_to_int(token)
    if _bs_ROMAN_RE.fullmatch(text):
        return _bs_roman_to_int(text)
    return None


def _bs_cn_token_to_int(token: str) -> Optional[int]:
    token = str(token or "").strip()
    if not token:
        return None
    if token.isdigit():
        return int(token)
    total, current = 0, 0
    units = {"十": 10, "百": 100, "千": 1000}
    for ch in token:
        if ch in _bs_CN_NUM:
            current = _bs_CN_NUM.index(ch)
        elif ch in units:
            total += (current or 1) * units[ch]
            current = 0
        else:
            return None
    return total + current


def _bs_roman_to_int(value: str) -> int:
    numerals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    previous = 0
    for ch in reversed(str(value).upper()):
        value_i = numerals.get(ch, 0)
        if value_i < previous:
            total -= value_i
        else:
            total += value_i
            previous = value_i
    return total


def _bs_looks_like_prose(value: str) -> bool:
    text = _bs_clean_title(value)
    if not text:
        return False
    if len(text) > 90:
        return True
    # Question/exclamation marks are common in genuine chapter titles
    # (``Does the Whale's Magnitude Diminish?—Will He Perish?``).  Only a
    # terminal full stop is categorically prose-like here; other terminal
    # punctuation is accepted only for a short, unquoted title-shaped line.
    if re.search(r"[.。]\s*$", text):
        return True
    if len(text.split()) > 12:
        return True
    if re.search(r"[!?！？]\s*$", text):
        return bool(re.search(r"[“”\"'「」『』]", text))
    return False


def extract_title_parts(markdown: str) -> Dict[str, str]:
    """Extract the H1 plus an optional short subtitle from a chapter source.

    Standard Ebooks renders Moby-Dick-style chapters as ``# II`` followed by a
    bare duplicate numeral and then the real title (``The Carpetbag``).  Treat
    only a short, non-prose line after the duplicate numeral as the subtitle;
    the first narrative sentence must never become a chapter title.
    """
    lines = str(markdown or "").splitlines()
    source_title = ""
    for line in lines[:10]:
        stripped = line.strip()
        if stripped.startswith("# "):
            source_title = _bs_clean_title(stripped)
            break
    if not source_title:
        return {"source_title": "", "subtitle_source": "", "body_excerpt": ""}

    seen_title = {source_title.casefold(), _bs_clean_title(source_title).casefold()}
    subtitle = ""
    body_start = 0
    nonempty_idx = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# "):
            body_start = idx + 1
            continue
        if not source_title:
            continue
        nonempty_idx += 1
        value = _bs_clean_title(stripped)
        if not value:
            continue
        norm = value.casefold()
        if norm in seen_title or _bs_parse_heading_number(value) is not None and _bs_ROMAN_RE.fullmatch(value):
            body_start = idx + 1
            continue
        if len(value.split()) <= 10 and len(value) <= 80 and not _bs_looks_like_prose(value):
            subtitle = value
            body_start = idx + 1
            break
        break

    body_lines = [line.strip() for line in lines[body_start:] if line.strip()]
    excerpt = " ".join(body_lines[:2])[:360]
    return {
        "source_title": source_title,
        "subtitle_source": subtitle,
        "body_excerpt": excerpt,
    }


def _bs_classify_title(source_title: str, toc_path: List[str], body_excerpt: str) -> Dict[str, Any]:
    norm = _bs_clean_title(source_title).casefold().strip(" .:：")
    excerpt = str(body_excerpt or "").casefold()
    if any(marker in excerpt[:420] for marker in (
            "in token of", "inscribed", "this book is dedicated", "dedicat")):
        return {"kind": "front_matter", "title_zh": "题献", "number": None}
    if norm in _bs_FRONT_MATTER_TITLES:
        return {"kind": "front_matter", "title_zh": _bs_FRONT_MATTER_TITLES[norm], "number": None}
    if norm in _bs_BACK_MATTER_TITLES:
        return {"kind": "back_matter", "title_zh": _bs_BACK_MATTER_TITLES[norm], "number": None}
    if norm in _bs_BODY_MATTER_TITLES:
        return {"kind": "body", "title_zh": _bs_BODY_MATTER_TITLES[norm],
                "number": None, "numbered": False}
    if re.match(r"^(book|part|volume|section)\b", norm, re.IGNORECASE):
        return {"kind": "part", "title_zh": "", "number": _bs_parse_heading_number(source_title)}
    return {"kind": "body", "title_zh": "", "number": _bs_parse_heading_number(source_title)}


def _bs_strip_parenthetical_source(value: str) -> str:
    text = re.sub(r"[（(][^）)]*(?:Chapter|Book|Part|Volume|第[一二三四五六七八九十百千零〇\d]+)[^）)]*[）)]",
                  "", value)
    text = re.sub(r"^第\s*[一二三四五六七八九十百千零〇\d]+\s*[章部卷篇节]\s*", "", text)
    text = re.sub(
        r"[（(][^）)]*[A-Za-z][^）)]*[）)]\s*$", "", text)
    return text.strip(" .:：—-")


def _bs_seed_translated_title(project_root: Path, chapter_id: str) -> str:
    """Recover a Chinese chapter title from already generated finals.

    Finals are not uniform: some start with ``## 中文标题``, some with
    ``# 第一章`` followed by a bare ``中文标题`` line, and older runs may carry a
    bilingual H1.  This helper accepts all three shapes but rejects prose.
    """
    out_dir = project_root / "output" / chapter_id
    finals = sorted(out_dir.glob("*_final.json"))
    for final in finals[:1]:
        try:
            data = json.loads(final.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        text = data.get("text", "") if isinstance(data, dict) else str(data)
        lines = [line.strip() for line in str(text).splitlines() if line.strip()]
        headings = []
        for line in lines[:12]:
            m = re.match(r"^(#{1,6})\s+(.+)$", line)
            if m:
                headings.append(_bs_clean_title(m.group(2)))
        candidates = headings[:]
        candidates.extend(lines[:8])
        for candidate in candidates:
            value = _bs_clean_title(candidate)
            if not value or not re.search(r"[\u4e00-\u9fff]", value):
                continue
            if _bs_HEADING_NUMBER_RE.match(value) or value.casefold() in _bs_FRONT_MATTER_TITLES:
                rest = _bs_strip_parenthetical_source(_bs_HEADING_NUMBER_RE.sub("", value, count=1))
                if rest and re.search(r"[\u4e00-\u9fff]", rest):
                    value = rest
                else:
                    continue
            elif re.search(r"[\u4e00-\u9fff]", value):
                value = _bs_strip_parenthetical_source(value)
            if len(value) > 60 or _bs_looks_like_prose(value):
                continue
            if (_bs_HEADING_NUMBER_RE.match(value) or _bs_ROMAN_RE.fullmatch(value)
                    or _bs_PURE_CN_NUMBER_RE.fullmatch(value)):
                continue
            return value
    return ""


def _bs_heading_numbers(entries: List[Dict[str, Any]]) -> None:
    """Fill missing body/part numbers in chapter order without renumbering explicit ones."""
    body_counter = 0
    part_counter = 0
    explicit_body: List[int] = []
    for entry in entries:
        if entry.get("kind") == "body":
            explicit_body.append(int(entry.get("number") or 0))
    sequential_body = 0
    sequential_part = 0
    for entry in entries:
        kind = entry.get("kind")
        number = entry.get("number")
        if kind == "body":
            if entry.get("numbered") is False:
                entry["number"] = None
                continue
            sequential_body += 1
            if number is None:
                entry["number"] = sequential_body
            else:
                sequential_body = max(sequential_body, int(number))
        elif kind == "part":
            sequential_part += 1
            if number is None:
                entry["number"] = sequential_part
            else:
                sequential_part = max(sequential_part, int(number))


def _bs_render_heading(entry: Dict[str, Any], style: str) -> str:
    kind = entry.get("kind")
    source_title = _bs_clean_title(entry.get("title_source") or "")
    subtitle = _bs_clean_title(entry.get("subtitle_source") or "")
    title_zh = _bs_clean_title(entry.get("title_zh") or "")
    number = entry.get("number")
    numbered = entry.get("numbered") is not False

    if style == "keep":
        return source_title or entry.get("chapter_id", "")

    if kind == "front_matter" or kind == "back_matter":
        zh = title_zh or source_title or entry.get("chapter_id", "")
        if style == "zh":
            return zh
        if source_title and source_title.casefold() != zh.casefold():
            return f"{zh}（{source_title}）"
        return zh

    if kind in ("body", "part"):
        unit = "章" if kind == "body" else "部"
        zh_number = (f"第{_bs_to_cn_number(int(number))}{unit}"
                     if numbered and number else "")
        zh = (zh_number + (" " + title_zh if title_zh else "")).strip()
        if not zh:
            zh = title_zh or source_title or entry.get("chapter_id", "")
        if style == "zh":
            return zh
        label = source_title
        if kind == "body" and subtitle and _bs_ROMAN_RE.fullmatch(source_title):
            label = source_title
        if label and label.casefold() not in zh.casefold():
            return f"{zh}（{label}）"
        return zh

    return title_zh or source_title or entry.get("chapter_id", "")


def _bs_chapter_structure(project_root: Path) -> Dict[str, Any]:
    path = project_root / "input" / "chapter_structure.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _bs_chapter_rows(project_root: Path) -> List[Dict[str, Any]]:
    structure = _bs_chapter_structure(project_root)
    rows = structure.get("chapters")
    if isinstance(rows, list) and rows:
        return [row for row in rows if isinstance(row, dict) and row.get("chapter_id")]
    input_dir = project_root / "input"
    return [
        {"chapter_id": path.stem, "title": _bs_clean_title(
            next((line[2:] for line in path.read_text(encoding="utf-8").splitlines()[:10]
                  if line.startswith("# ")), path.stem)), "toc_path": []}
        for path in sorted(input_dir.glob("ch*.md"))
    ]


def _bs_natural_key(value: str) -> Tuple[int, str]:
    match = re.search(r"(\d+)$", str(value))
    return (int(match.group(1)) if match else 10**9, str(value))


def _bs_source_manifest(project_root: Path) -> Dict[str, Any]:
    """Hash every split chapter plus the structure manifest."""
    root = Path(project_root)
    chapters: Dict[str, str] = {}
    for path in sorted((root / "input").glob("ch*.md"), key=lambda p: _bs_natural_key(p.stem)):
        try:
            chapters[path.stem] = _bs_sha256_file(path)
        except OSError:
            continue
    structure_path = root / "input" / "chapter_structure.json"
    structure_sha = ""
    if structure_path.exists():
        try:
            structure_sha = _bs_sha256_file(structure_path)
        except OSError:
            structure_sha = ""
    payload = {
        "chapters": chapters,
        "chapter_structure_sha256": structure_sha,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    payload["sha256"] = _bs_sha256_text(canonical)
    return payload


def title_contract_is_current(project_root: Path, contract: Optional[Dict[str, Any]] = None) -> bool:
    payload = contract if isinstance(contract, dict) else load_title_contract(project_root)
    if not payload or payload.get("schema_version") != TITLE_CONTRACT_SCHEMA_VERSION:
        return False
    recorded = str(payload.get("source_manifest_sha256") or "")
    return bool(recorded and recorded == _bs_source_manifest(Path(project_root)).get("sha256"))


def _bs_book_title_zh(project_root: Path) -> str:
    try:
        from src.book_lint import book_title_zh
        return str(book_title_zh(project_root) or "").strip()
    except Exception:
        return ""


def load_title_contract(project_root: Path) -> Dict[str, Any]:
    path = Path(project_root) / "input" / TITLE_CONTRACT_NAME
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _bs_title_contract_path(project_root: Path) -> Path:
    return Path(project_root) / "input" / TITLE_CONTRACT_NAME


def _bs_contract_entry_map(contract: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    chapters = contract.get("chapters") if isinstance(contract, dict) else None
    if isinstance(chapters, dict):
        return {str(k): v for k, v in chapters.items() if isinstance(v, dict)}
    if isinstance(chapters, list):
        return {str(v.get("chapter_id")): v for v in chapters if isinstance(v, dict)}
    return {}


def heading_from_contract(project_root: Path, chapter_id: str,
                          style: str = "auto") -> Optional[str]:
    contract = load_title_contract(project_root)
    if contract and not title_contract_is_current(project_root, contract):
        return None
    entry = _bs_contract_entry_map(contract).get(str(chapter_id))
    if not entry:
        return None
    return _bs_render_heading(entry, style)


def _bs_title_translation_prompt(items: List[Dict[str, Any]]) -> str:
    payload = []
    for item in items:
        payload.append({
            "id": item["chapter_id"],
            "source_title": item.get("title_source") or "",
            "subtitle": item.get("subtitle_source") or "",
            "excerpt": (item.get("body_excerpt") or "")[:220],
        })
    return (
        "你是文学译本的书名/章节标题译者。请只翻译下列正文章节标题，"
        "不要翻译编号（第N章由程序生成），不要添加解释。\n"
        "要求：中文标题简洁、符合作品风格；人名地名沿用既有译名；"
        "若 source_title 只是罗马数字或 Chapter N，则优先翻译 subtitle；"
        "若无法确定，zh 返回空字符串并在 reason 说明。\n"
        "只返回 JSON：{\"titles\":{\"ch01\":{\"zh\":\"...\",\"reason\":\"...\"}}}。\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def _bs_translate_titles_with_llm(entries: List[Dict[str, Any]]) -> Dict[str, str]:
    """Translate missing body-title candidates in bounded batches.

    Failure is deliberately non-fatal: the deterministic contract still exists,
    and the surface audit will fail closed if a body chapter remains English.
    """
    pending = [
        entry for entry in entries
        if entry.get("kind") in ("body", "part")
        and not entry.get("title_zh")
        and (entry.get("subtitle_source") or entry.get("title_source"))
    ]
    if not pending:
        return {}
    try:
        from src.config import config as _config
        from src.utils.llm_adapter import (
            get_llm_client_for_task, get_role_model_name, robust_json_loads,
        )
    except Exception:
        return {}
    try:
        route = "title_translation" if "title_translation" in (_config.task_routing or {}) \
            else "reference_confirmation"
        llm = get_llm_client_for_task(route)
        model_key, params = _config.resolve_task_model(route)
        model_name = get_role_model_name(_config.get_task_role(route)) or model_key
    except Exception:
        return {}
    out: Dict[str, str] = {}

    def _translate_batch(batch: List[Dict[str, Any]]) -> bool:
        """Translate one batch; split on failure so one bad title cannot poison 31."""
        prompt = _bs_title_translation_prompt(batch)
        try:
            raw = llm.generate(prompt, model_name=model_name, **dict(params))
        except Exception:
            return False
        data = robust_json_loads(raw, expected_type=dict)
        titles = data.get("titles") if isinstance(data, dict) else None
        if not isinstance(titles, dict):
            return False
        for cid, item in titles.items():
            if not isinstance(item, dict):
                continue
            zh = _bs_clean_title(item.get("zh") or "")
            zh = zh.strip(" .。:：—-")
            if not zh or not re.search(r"[\u4e00-\u9fff]", zh):
                continue
            if len(zh) > 60 or _bs_looks_like_prose(zh):
                continue
            out[str(cid)] = zh
        expected_ids = {str(entry.get("chapter_id")) for entry in batch}
        return expected_ids.issubset(set(out))

    def _try_batch(batch: List[Dict[str, Any]]) -> None:
        if not batch:
            return
        if _translate_batch(batch) or len(batch) == 1:
            return
        middle = len(batch) // 2
        _try_batch(batch[:middle])
        _try_batch(batch[middle:])

    for start in range(0, len(pending), 32):
        _try_batch(pending[start:start + 32])
    return out


def build_title_contract(project_root: Path, translate: bool = False) -> Dict[str, Any]:
    """Build the authoritative chapter-title contract without rewriting prose."""
    root = Path(project_root)
    rows = _bs_chapter_rows(root)
    entries: List[Dict[str, Any]] = []
    for row in rows:
        chapter_id = str(row.get("chapter_id") or "")
        md_path = root / "input" / f"{chapter_id}.md"
        try:
            markdown = md_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            markdown = f"# {row.get('title') or chapter_id}\n"
        parts = extract_title_parts(markdown)
        source_title = parts.get("source_title") or _bs_clean_title(row.get("title") or "")
        toc_path = [str(x) for x in (row.get("toc_path") or []) if str(x).strip()]
        classification = _bs_classify_title(
            source_title, toc_path, parts.get("body_excerpt") or "")
        entry: Dict[str, Any] = {
            "chapter_id": chapter_id,
            "title_source": source_title,
            "subtitle_source": parts.get("subtitle_source") or "",
            "body_excerpt": parts.get("body_excerpt") or "",
            "toc_path": toc_path,
            **classification,
        }
        # Production explicitly asks for a title pass.  Do not seed body titles
        # from pre-existing finals in that mode: after a book/source replacement
        # with reused chXX ids, those finals may describe the previous book even
        # though the manifest hashes now point at the new source.
        if not entry.get("title_zh") and not translate:
            seeded = _bs_seed_translated_title(root, chapter_id)
            if seeded:
                entry["title_zh"] = seeded
                entry["title_strategy"] = "existing_final_seed"
        entries.append(entry)

    _bs_heading_numbers(entries)
    if translate:
        translated = _bs_translate_titles_with_llm(entries)
        for entry in entries:
            zh = translated.get(entry["chapter_id"])
            if zh and not entry.get("title_zh"):
                entry["title_zh"] = zh
                entry["title_strategy"] = "llm_title_pass"

    for entry in entries:
        entry["heading_auto"] = _bs_render_heading(entry, "auto")
        entry["heading_zh"] = _bs_render_heading(entry, "zh")
        entry["heading_bilingual"] = _bs_render_heading(entry, "bilingual")
        entry["heading_keep"] = _bs_render_heading(entry, "keep")

    source_manifest = _bs_source_manifest(root)
    payload = {
        "schema_version": TITLE_CONTRACT_SCHEMA_VERSION,
        "generated_at": _bs_now_iso(),
        "source_path": str(_bs_chapter_structure(root).get("source_path") or ""),
        "book_title_zh": _bs_book_title_zh(root),
        "source_manifest": source_manifest,
        "source_manifest_sha256": source_manifest.get("sha256"),
        "chapters": {entry["chapter_id"]: entry for entry in entries},
        "chapter_order": [entry["chapter_id"] for entry in entries],
    }
    return payload


def write_title_contract(project_root: Path, contract: Dict[str, Any]) -> Path:
    path = _bs_title_contract_path(project_root)
    _bs_atomic_write_json(path, contract)
    return path


def _bs_requires_body_title(entry: Dict[str, Any]) -> bool:
    """True when a body entry has lexical source text needing a Chinese title."""
    if entry.get("kind") != "body" or _bs_clean_title(entry.get("title_zh") or ""):
        return False
    source = _bs_clean_title(entry.get("title_source") or "")
    subtitle = _bs_clean_title(entry.get("subtitle_source") or "")
    numeric_only = bool(
        _bs_ROMAN_RE.fullmatch(source)
        or re.fullmatch(r"(?:chapter|book|part|volume|section)\s+[0-9ivxlcdm]+",
                        source, re.IGNORECASE)
    )
    return bool(subtitle or not numeric_only)


def rebuild_title_contract(project_root: Path, translate: bool = False,
                           apply: bool = False) -> Dict[str, Any]:
    contract = build_title_contract(project_root, translate=translate)
    path = None
    if apply:
        path = write_title_contract(project_root, contract)
    entries = _bs_contract_entry_map(contract)
    missing = [cid for cid, entry in entries.items()
               if _bs_requires_body_title(entry)]
    english = [
        cid for cid, entry in entries.items()
        if entry.get("kind") == "body" and entry.get("heading_auto")
        and not re.search(r"[\u4e00-\u9fff]", str(entry.get("heading_auto")))
    ]
    return {
        "schema_version": TITLE_CONTRACT_SCHEMA_VERSION,
        "path": str(path or _bs_title_contract_path(project_root)),
        "written": bool(path),
        "chapters": len(entries),
        "body_without_zh": missing,
        "body_english_heading": english,
        "contract": contract,
    }


def _bs_line_starts(text: str) -> List[int]:
    starts = [0]
    for match in re.finditer(r"\n", text):
        starts.append(match.end())
    return starts


def _bs_offset_line(starts: List[int], offset: int) -> int:
    import bisect
    return bisect.bisect_right(starts, offset)


def _bs_headings(text: str) -> List[Dict[str, Any]]:
    starts = _bs_line_starts(text)
    out = []
    for match in re.finditer(r"(?m)^(#{1,3})\s+(.+?)\s*$", text):
        line_end = text.find("\n", match.end())
        if line_end < 0:
            line_end = len(text)
        out.append({
            "level": len(match.group(1)),
            "text": _bs_clean_title(match.group(2)),
            "line": _bs_offset_line(starts, match.start()),
            "start": match.start(),
            "end": match.end(),
            "line_end": line_end,
        })
    return out


def _bs_note_headword(content: str) -> str:
    text = str(content or "").strip()
    m = re.match(r"^\s*(?:\*\*|__)(.+?)(?:\*\*|__)", text)
    if m:
        return _bs_clean_title(m.group(1))
    m = re.match(r"^\s*[“\"「『]([^”\"」』]{1,40})[”\"」』]", text)
    if m:
        return _bs_clean_title(m.group(1))
    m = re.match(r"^\s*([^：:，,。；;\s]{2,24})[：:，,]", text)
    if m:
        return _bs_clean_title(m.group(1))
    return ""


def _bs_topic_terms(content: str) -> List[str]:
    text = str(content or "")
    terms: List[str] = []
    for pattern in (
            r"(?:\*\*|__)(.+?)(?:\*\*|__)",
            r"[“\"「『]([^”\"」』]{2,40})[”\"」』]"):
        for match in re.finditer(pattern, text):
            value = _bs_clean_title(match.group(1))
            if value and value not in terms:
                terms.append(value)
    for run in re.findall(r"[\u4e00-\u9fff]{2,18}", text):
        for size in range(min(8, len(run)), 1, -1):
            for idx in range(0, len(run) - size + 1):
                value = run[idx:idx + size]
                if value in _bs_STOP_TERMS or len(value) < 2:
                    continue
                if value not in terms:
                    terms.append(value)
                if len(terms) >= 80:
                    break
            if len(terms) >= 80:
                break
        if len(terms) >= 80:
            break
    terms.sort(key=len, reverse=True)
    return terms


def _bs_extract_footnotes(text: str) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    defs: Dict[str, str] = {}
    refs: List[Dict[str, Any]] = []
    lines = text.splitlines()
    starts = _bs_line_starts(text)
    for lineno, line in enumerate(lines, 1):
        m = _bs_MD_DEF_RE.match(line)
        if m:
            defs[m.group(1)] = m.group(2).strip()
            continue
        for ref in _bs_MD_REF_RE.finditer(line):
            context_lines = lines[max(0, lineno - 2):min(len(lines), lineno + 1)]
            refs.append({
                "id": ref.group(1),
                "line": lineno,
                "col": ref.start() + 1,
                "offset": starts[lineno - 1] + ref.start(),
                "context": "\n".join(context_lines)[:900],
            })
    return defs, refs


def _bs_audit_footnotes(text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    defs, refs = _bs_extract_footnotes(text)
    findings: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for ref in refs:
        by_id.setdefault(ref["id"], []).append(ref)
    for note_id, occurrences in by_id.items():
        content = defs.get(note_id, "")
        if not content:
            continue
        topics = _bs_topic_terms(content)
        if not topics:
            continue
        matched = []
        for ref in occurrences:
            matched.append(any(term and term in ref["context"] for term in topics[:40]))
        if len(occurrences) > 1 and any(matched) and not all(matched):
            matched_lines = [ref["line"] for ref, ok in zip(occurrences, matched) if ok]
            remove_refs = [
                {"line": ref["line"], "col": ref["col"], "offset": ref["offset"]}
                for ref, ok in zip(occurrences, matched)
                if not ok and all(abs(ref["line"] - line_no) > 4 for line_no in matched_lines)
            ]
            if remove_refs:
                findings.append({
                    "kind": "footnote_anchor_mismatch",
                    "severity": "blocking",
                    "repairable": True,
                    "note_id": note_id,
                    "headword": _bs_note_headword(content),
                    "matched_lines": matched_lines,
                    "remove_refs": remove_refs,
                    "evidence": content[:180],
                })
            else:
                warnings.append({
                    "kind": "footnote_repeated_adjacent_anchor",
                    "severity": "warning",
                    "repairable": False,
                    "note_id": note_id,
                    "lines": [ref["line"] for ref in occurrences],
                    "evidence": content[:160],
                })
        elif len(occurrences) > 1 and not any(matched) and len(topics) >= 3:
            warnings.append({
                "kind": "footnote_anchor_unverified",
                "severity": "warning",
                "repairable": False,
                "note_id": note_id,
                "lines": [ref["line"] for ref in occurrences],
                "evidence": content[:160],
            })
    # Same marker repeated immediately inside one sentence is normally a merge
    # artefact, not a second reference.
    for match in re.finditer(r"\[\^([^\]]+)\]([ \t，,。；;、—\-]{0,8})\[\^\1\]", text):
        findings.append({
            "kind": "footnote_duplicate_marker",
            "severity": "warning",
            "repairable": True,
            "note_id": match.group(1),
            "remove_offset": match.start(2) + len(match.group(2)),
            "evidence": match.group(0)[:120],
        })
    # Near-duplicate definitions are reported, not auto-merged: Orwell's
    # "unperson" and "vaporized" are related concepts but not interchangeable.
    keys = [(note_id, content, _bs_note_headword(content), set(_bs_topic_terms(content)))
            for note_id, content in defs.items() if len(content) >= 40]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            id_i, content_i, head_i, topics_i = keys[i]
            id_j, content_j, head_j, topics_j = keys[j]
            if head_i and head_j and head_i == head_j:
                continue
            if not topics_i or not topics_j:
                continue
            union = topics_i | topics_j
            overlap = len(topics_i & topics_j) / max(1, len(union))
            if overlap >= 0.82:
                warnings.append({
                    "kind": "footnote_near_duplicate",
                    "severity": "warning",
                    "repairable": False,
                    "note_ids": [id_i, id_j],
                    "headwords": [head_i, head_j],
                    "topic_overlap": round(overlap, 3),
                    "evidence": (content_i[:100], content_j[:100]),
                })
    stats = {"definitions": len(defs), "references": len(refs), "multi_ref_ids": sum(
        1 for values in by_id.values() if len(values) > 1)}
    return findings, warnings, stats


def _bs_inline_notes(text: str) -> List[Dict[str, Any]]:
    out = []
    starts = _bs_line_starts(text)
    for lineno, line in enumerate(text.splitlines(), 1):
        for match in _bs_INLINE_NOTE_RE.finditer(line):
            content = match.group(1).strip()
            if content.startswith(_bs_NOTE_META_PREFIXES):
                continue
            if "\n" in content:
                continue
            # Alice's interpolated "later version" stanzas use the same brackets
            # but are quoted verse, not annotations.
            if content.startswith(("后来版本", "另一版本", "续之如下", "后续版本")):
                continue
            out.append({
                "line": lineno,
                "col": match.start() + 1,
                "offset": starts[lineno - 1] + match.start(),
                "end": starts[lineno - 1] + match.end(),
                "match_text": match.group(0),
                "content": content,
            })
    return out


def _bs_audit_headings(text: str, root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    findings: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    headings = _bs_headings(text)
    h1 = [h for h in headings if h["level"] == 1]
    contract = load_title_contract(root)
    entries = _bs_contract_entry_map(contract)
    order = contract.get("chapter_order") if isinstance(contract.get("chapter_order"), list) else list(entries)
    contract_ids = [cid for cid in order if cid in entries]
    expected = [entries[cid].get("heading_auto", "") for cid in contract_ids]
    if contract and not title_contract_is_current(root, contract):
        findings.append({
            "kind": "title_contract_stale",
            "severity": "blocking",
            "repairable": False,
            "message": "章节源文已变化，title_contract.json 必须先用 title-contract --apply 重建",
        })
    incomplete_titles = [cid for cid in contract_ids
                         if _bs_requires_body_title(entries[cid])]
    if incomplete_titles:
        findings.append({
            "kind": "title_contract_incomplete",
            "severity": "blocking",
            "repairable": False,
            "chapter_ids": incomplete_titles,
            "message": "正文章节有英文题名但契约缺中文标题；必须先 title-contract --apply --translate",
        })

    actual = list(h1)
    book_title_heading: Optional[Dict[str, Any]] = None
    if expected and len(actual) == len(expected) + 1:
        book_title_heading = actual.pop(0)
    if expected and len(actual) == len(expected):
        for got, cid in zip(actual, contract_ids):
            exp = entries[cid].get("heading_auto", "")
            if got["text"] != exp:
                findings.append({
                    "kind": "heading_contract_mismatch",
                    "severity": "blocking",
                    "repairable": True,
                    "chapter_id": cid,
                    "line": got["line"],
                    "actual": got["text"],
                    "expected": exp,
                })
    elif expected:
        findings.append({
            "kind": "heading_count_mismatch",
            "severity": "blocking",
            "repairable": True,
            "expected": len(expected),
            "actual": len(actual),
        })

    kind_by_line: Dict[int, str] = {}
    if expected and len(actual) == len(expected):
        for got, cid in zip(actual, contract_ids):
            kind_by_line[got["line"]] = str(entries[cid].get("kind") or "body")
    for item in actual:
        title = item["text"]
        kind = kind_by_line.get(item["line"])
        if kind is None:
            norm = title.casefold().strip(" .:：")
            if norm in _bs_FRONT_MATTER_TITLES or norm in _bs_BACK_MATTER_TITLES:
                kind = "front_matter" if norm in _bs_FRONT_MATTER_TITLES else "back_matter"
            else:
                kind = "body"
        if kind == "body" and _bs_LATIN_HEADING_RE.fullmatch(title):
            findings.append({
                "kind": "heading_body_latin",
                "severity": "blocking",
                "repairable": True,
                "line": item["line"],
                "heading": title,
            })
        body_part = re.sub(r"[（(][^）)]*[）)]", "", title)
        # A heading that exactly matches the authoritative contract keeps the
        # punctuation chosen for the title itself (``午夜。——前甲板舷墙``).
        # This heuristic only catches unbounded source headings such as
        # ``CHAPTER I.`` where the full stop is a separator, not title prose.
        if item["line"] not in kind_by_line and re.search(r"[。．.]", body_part):
            findings.append({
                "kind": "heading_punctuation",
                "severity": "blocking",
                "repairable": True,
                "line": item["line"],
                "heading": title,
            })
    # Adjacent duplicate H1/H2 (e.g. "# XVI" followed by "## XVI").
    for idx, item in enumerate(headings[:-1]):
        nxt = headings[idx + 1]
        if item["level"] == 1 and nxt["level"] == 2 and nxt["line"] <= item["line"] + 4:
            if _bs_clean_title(item["text"]).casefold() == _bs_clean_title(nxt["text"]).casefold():
                findings.append({
                    "kind": "heading_duplicate",
                    "severity": "blocking",
                    "repairable": True,
                    "line": item["line"],
                    "duplicate_line": nxt["line"],
                    "heading": item["text"],
                })
    # A separate leading H1 is the book title.  Do not confuse Moby-Dick's
    # ``# Imprint`` chapter heading with a book-title page.
    title_heading = book_title_heading
    if title_heading is None and not expected and h1:
        first_norm = h1[0]["text"].casefold().strip(" .:：")
        if first_norm not in _bs_FRONT_MATTER_TITLES and first_norm not in _bs_BACK_MATTER_TITLES:
            title_heading = h1[0]
    if title_heading and _bs_LATIN_HEADING_RE.fullmatch(title_heading["text"]):
        followed_by_chinese = any(
            re.search(r"[\u4e00-\u9fff]", line)
            for line in text[title_heading["start"]:title_heading["start"] + 800].splitlines()[1:12])
        if followed_by_chinese:
            findings.append({
                "kind": "book_title_latin",
                "severity": "blocking",
                "repairable": True,
                "line": title_heading["line"],
                "heading": title_heading["text"],
            })

    cn_arabic = sum(1 for h in actual if re.match(r"^第\s*[0-9]+\s*章", h["text"]))
    cn_native = sum(1 for h in actual if re.match(r"^第\s*[一二三四五六七八九十百千零〇]+\s*章", h["text"]))
    if cn_arabic and cn_native:
        findings.append({
            "kind": "heading_numbering_mixed",
            "severity": "blocking",
            "repairable": True,
            "arabic": cn_arabic,
            "native": cn_native,
        })
    if not expected:
        warnings.append({
            "kind": "title_contract_missing",
            "severity": "warning",
            "repairable": False,
            "message": "尚无 input/title_contract.json；命名正文标题只能按启发式审计",
        })
    stats = {"h1": len(h1), "contract_headings": len(expected),
             "book_title_heading": book_title_heading["line"] if book_title_heading else None,
             "arabic_numbered": cn_arabic, "native_numbered": cn_native}
    return findings, warnings, stats


def _bs_resolve_merged_path(project_root: Path, merged_path: Optional[Path] = None,
                            output_dir: Optional[Path] = None) -> Path:
    if merged_path:
        return Path(merged_path)
    root = Path(project_root)
    out_root = Path(output_dir) if output_dir else root / "output"
    try:
        from src.book_lint import resolve_book_output_path
        candidate = Path(resolve_book_output_path(root, out_root))
        if candidate.exists():
            return candidate
    except Exception:
        pass
    legacy = out_root / "translated_full.md"
    if legacy.exists():
        return legacy
    excluded = ("report", "audit", "manifest", "lint", "diff", "cost",
                "qa_", "proofread", "policy", "coverage")
    candidates = [
        p for p in out_root.glob("*.md")
        if p.is_file() and not any(token in p.name.casefold() for token in excluded)
    ]
    return max(candidates, key=lambda p: p.stat().st_size) if candidates else legacy


def _bs_audit_name_variants(text: str, root: Path) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Find separator-loss variants backed by Decision DB canonical names."""
    findings: List[Dict[str, Any]] = []
    db_path = Path(root) / "db" / "decision_db.sqlite"
    stats = {"registry_canonicals": 0, "compact_candidates": 0, "occurrences": 0}
    if not db_path.exists():
        return findings, stats
    try:
        import sqlite3
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT canonical_name FROM entity_registry").fetchall()
        conn.close()
    except Exception:
        return findings, stats
    canonicals = [str(row[0]).strip() for row in rows if row and str(row[0]).strip()]
    starts = _bs_line_starts(text)
    stats["registry_canonicals"] = len(canonicals)
    separators = "·•・.－—–- "
    for canonical in canonicals:
        if not re.fullmatch(r"[\u4e00-\u9fff" + re.escape(separators) + r"]+", canonical):
            continue
        if not any(sep in canonical for sep in separators):
            continue
        compact = re.sub(r"[" + re.escape(separators) + r"]", "", canonical)
        if len(compact) < 5 or compact == canonical:
            continue
        if any(other != canonical and compact in other for other in canonicals):
            continue
        occurrences = [m.start() for m in re.finditer(re.escape(compact), text)]
        if not occurrences:
            continue
        stats["compact_candidates"] += 1
        stats["occurrences"] += len(occurrences)
        findings.append({
            "kind": "name_separator_variant",
            "severity": "blocking",
            "repairable": True,
            "canonical": canonical,
            "compact": compact,
            "count": len(occurrences),
            "lines": [_bs_offset_line(starts, offset) for offset in occurrences],
        })
    return findings, stats


def _bs_parse_glossary_lines(text: str) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    seen = set()
    pending: Optional[Dict[str, str]] = None

    def _flush() -> None:
        nonlocal pending
        if not pending:
            return
        key = pending["term"].casefold()
        if key not in seen and len(pending["definition"]) >= 8:
            seen.add(key)
            entries.append(pending)
        pending = None

    for lineno, raw in enumerate(str(text or "").splitlines(), 1):
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            _flush()
            continue
        if len(line) < 16:
            if pending and pending["definition"].endswith((",", ";", ":", " or", " and")):
                pending["definition"] += " " + line
            continue
        match = re.match(
            r"^([A-Z][A-Z0-9’'\-?. ]{2,90}?)\s*:\s+(.{8,})$", line)
        if not match:
            if pending and len(line) < 500:
                pending["definition"] += " " + line
            continue
        _flush()
        term = re.sub(r"\s+", " ", match.group(1)).strip(" .")
        definition = re.sub(r"\s+", " ", match.group(2)).strip()
        pending = {"term": term, "definition": definition, "line": str(lineno)}
    _flush()
    return entries


def _bs_epub_glossary_entries(path: Path) -> List[Dict[str, str]]:
    import html as _html
    import zipfile
    entries: List[Dict[str, str]] = []
    try:
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                if not member.casefold().endswith((".xhtml", ".html", ".htm")):
                    continue
                raw = archive.read(member).decode("utf-8", errors="replace")
                raw = re.sub(r"(?i)<br\s*/?>", "\n", raw)
                raw = re.sub(r"(?i)</(?:p|li|dt|dd|div|h[1-6])>", "\n", raw)
                raw = re.sub(r"(?s)<[^>]+>", " ", raw)
                text = _html.unescape(raw)
                parsed = _bs_parse_glossary_lines(text)
                if len(parsed) < 6:
                    continue
                for item in parsed:
                    item["source_member"] = member
                entries.extend(parsed)
    except (OSError, zipfile.BadZipFile):
        return []
    dedup: Dict[str, Dict[str, str]] = {}
    for item in entries:
        dedup.setdefault(item["term"].casefold(), item)
    return list(dedup.values())


def build_source_glossary(project_root: Path, source_path: Optional[Path] = None,
                          apply: bool = False) -> Dict[str, Any]:
    """Extract an EPUB's explicit uppercase ``TERM: definition`` glossary.

    This is intentionally narrow: it captures source-authoritative definition
    pages (Dune-style appendices), not every capitalized phrase in prose.
    """
    root = Path(project_root)
    structure = _bs_chapter_structure(root)
    raw_source = str(source_path or structure.get("source_path") or "").strip()
    path = Path(raw_source)
    if raw_source and not path.is_absolute():
        path = root / path
    entries: List[Dict[str, str]] = []
    if path.exists() and path.suffix.casefold() == ".epub":
        entries = _bs_epub_glossary_entries(path)
    elif path.exists() and path.suffix.casefold() in {".txt", ".md", ".markdown"}:
        try:
            entries = _bs_parse_glossary_lines(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            entries = []
    payload = {
        "schema_version": SOURCE_GLOSSARY_SCHEMA_VERSION,
        "generated_at": _bs_now_iso(),
        "source_path": str(path) if raw_source else "",
        "source_sha256": _bs_sha256_file(path) if path.exists() else "",
        "entries": entries,
    }
    out_path = root / "input" / SOURCE_GLOSSARY_NAME
    if apply and entries:
        _bs_atomic_write_json(out_path, payload)
    return {
        "status": "applied" if apply and entries else (
            "ready" if entries else "no_entries"),
        "path": str(out_path),
        "written": bool(apply and entries),
        "entries": len(entries),
        "source_path": str(path) if raw_source else "",
        "terms": [entry["term"] for entry in entries[:20]],
    }


def load_source_glossary(project_root: Path) -> Dict[str, Any]:
    path = Path(project_root) / "input" / SOURCE_GLOSSARY_NAME
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _bs_audit_source_glossary(text: str, root: Path) -> Tuple[
        List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    payload = load_source_glossary(root)
    entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(entries, list) or not entries:
        return [], [], {"entries": 0, "bound": 0, "covered": 0,
                        "status": "source_glossary_missing"}
    decision_map: Dict[str, str] = {}
    registry_map: Dict[str, str] = {}
    db_path = Path(root) / "db" / "decision_db.sqlite"
    if db_path.exists():
        try:
            import sqlite3
            conn = sqlite3.connect(str(db_path))
            for source_key, translation in conn.execute(
                    "SELECT source_key, translation FROM decision_db"):
                key = str(source_key or "").strip().casefold()
                canonical = str(translation or "").strip()
                if key and canonical:
                    decision_map.setdefault(key, canonical)
            for canonical, source_names in conn.execute(
                    "SELECT canonical_name, source_names FROM entity_registry"):
                canonical = str(canonical or "").strip()
                try:
                    names = json.loads(source_names or "[]")
                except (TypeError, json.JSONDecodeError):
                    names = []
                for name in names if isinstance(names, list) else []:
                    key = str(name or "").strip().casefold()
                    if key and canonical:
                        registry_map.setdefault(key, canonical)
            conn.close()
        except Exception:
            decision_map = {}
            registry_map = {}
    findings: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    stats = {"entries": len(entries), "bound": 0, "covered": 0,
             "unbound": 0, "missing_translation": 0}
    unbound_terms: List[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        term = str(entry.get("term") or "").strip()
        key = term.casefold()
        canonical = decision_map.get(key) or registry_map.get(key)
        if not canonical:
            stats["unbound"] += 1
            if len(unbound_terms) < 20:
                unbound_terms.append(term)
            continue
        stats["bound"] += 1
        if canonical in text:
            stats["covered"] += 1
            continue
        stats["missing_translation"] += 1
        findings.append({
            "kind": "source_glossary_translation_missing",
            "severity": "blocking",
            "repairable": False,
            "term": term,
            "canonical": canonical,
            "definition": str(entry.get("definition") or "")[:180],
        })
    if unbound_terms:
        warnings.append({
            "kind": "source_glossary_unbound_terms",
            "severity": "warning",
            "repairable": False,
            "count": stats["unbound"],
            "sample": unbound_terms,
            "message": "源书术语表条目尚未在 Decision DB/实体注册表中绑定中文权威译名",
        })
    stats["status"] = "checked"
    return findings, warnings, stats


def _bs_collect_findings(root: Path, text: str) -> Dict[str, Any]:
    heading_findings, heading_warnings, heading_stats = _bs_audit_headings(text, root)
    fn_findings, fn_warnings, fn_stats = _bs_audit_footnotes(text)
    inline_findings = []
    for note in _bs_inline_notes(text):
        inline_findings.append({
            "kind": "inline_note_carrier",
            "severity": "blocking",
            "repairable": True,
            "line": note["line"],
            "offset": note["offset"],
            "end": note["end"],
            "content": note["content"][:220],
        })
    name_findings, name_stats = _bs_audit_name_variants(text, root)
    glossary_findings, glossary_warnings, glossary_stats = _bs_audit_source_glossary(text, root)
    findings = (heading_findings + fn_findings + inline_findings
                + name_findings + glossary_findings)
    warnings = heading_warnings + fn_warnings + glossary_warnings
    if not heading_stats.get("contract_headings") and os.environ.get(
            "SAGATRANS_REQUIRE_BOOK_SURFACE") == "1":
        findings.append({
            "kind": "title_contract_missing",
            "severity": "blocking",
            "repairable": False,
            "message": "生产交付要求 input/title_contract.json",
        })
    return {
        "findings": findings,
        "warnings": warnings,
        "stats": {
            "headings": heading_stats,
            "footnotes": fn_stats,
            "inline_notes": len(inline_findings),
            "names": name_stats,
            "source_glossary": glossary_stats,
        },
    }


def _bs_render_audit_markdown(report: Dict[str, Any]) -> str:
    findings = report.get("findings") or []
    warnings = report.get("warnings") or []
    stats = report.get("stats") or {}
    lines = [
        "# SagaTrans 成书表层审计",
        "",
        f"- 状态: **{report.get('status')}**",
        f"- 成稿: `{report.get('merged_path', '')}`",
        f"- merged SHA256: `{report.get('merged_sha256', '')}`",
        f"- 标题契约 SHA256: `{report.get('title_contract_sha256', '')}`",
        f"- 源术语表 SHA256: `{report.get('source_glossary_sha256', '')}`",
        f"- 阻断项: {len(findings)}；警告项: {len(warnings)}",
        "",
        "## 统计",
        "",
        "```json",
        json.dumps(stats, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 阻断项",
        "",
    ]
    if findings:
        for item in findings:
            detail = {k: v for k, v in item.items() if k not in {"severity", "repairable"}}
            lines.append(f"- `{item.get('kind')}`: {json.dumps(detail, ensure_ascii=False)[:520]}")
    else:
        lines.append("- 无")
    lines.extend(["", "## 警告项", ""])
    if warnings:
        for item in warnings:
            detail = {k: v for k, v in item.items() if k != "severity"}
            lines.append(f"- `{item.get('kind')}`: {json.dumps(detail, ensure_ascii=False)[:420]}")
    else:
        lines.append("- 无")
    lines.extend(["", "---", "*由 book-surface-audit 自动生成；报告绑定当前成稿字节。*", ""])
    return "\n".join(lines)


def audit_book_surface(project_root: Optional[Path] = None,
                       merged_path: Optional[Path] = None,
                       output_dir: Optional[Path] = None,
                       json_out: Optional[Path] = None,
                       md_out: Optional[Path] = None,
                       write: bool = True) -> Dict[str, Any]:
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_root = Path(output_dir) if output_dir else root / "output"
    merged = _bs_resolve_merged_path(root, merged_path, out_root)
    contract_path = root / "input" / TITLE_CONTRACT_NAME
    glossary_path = root / "input" / SOURCE_GLOSSARY_NAME
    base = {
        "schema_version": BOOK_SURFACE_SCHEMA_VERSION,
        "checked_at": _bs_now_iso(),
        "merged_path": str(merged),
        "title_contract_path": str(contract_path),
        "source_glossary_path": str(glossary_path),
    }
    if not merged.exists():
        report = {
            **base,
            "status": "merged_missing",
            "merged_sha256": "",
            "title_contract_sha256": "",
            "source_glossary_sha256": "",
            "findings": [{"kind": "merged_missing", "severity": "blocking",
                          "repairable": False, "path": str(merged)}],
            "warnings": [],
            "stats": {},
        }
    else:
        try:
            text = merged.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            report = {
                **base,
                "status": "merged_unreadable",
                "merged_sha256": "",
                "title_contract_sha256": "",
                "source_glossary_sha256": "",
                "findings": [{"kind": "merged_unreadable", "severity": "blocking",
                              "repairable": False, "error": str(exc)}],
                "warnings": [],
                "stats": {},
            }
        else:
            collected = _bs_collect_findings(root, text)
            blocking = [item for item in collected["findings"]
                        if item.get("severity") == "blocking"]
            report = {
                **base,
                "status": "verified" if not blocking else "failed",
                "merged_sha256": _bs_sha256_text(text),
                "title_contract_sha256": (
                    _bs_sha256_file(contract_path) if contract_path.exists() else ""),
                "source_glossary_sha256": (
                    _bs_sha256_file(glossary_path) if glossary_path.exists() else ""),
                **collected,
            }
    json_path = Path(json_out) if json_out else out_root / SURFACE_REPORT_JSON
    md_path = Path(md_out) if md_out else out_root / SURFACE_REPORT_MD
    report["json_path"] = str(json_path)
    report["md_path"] = str(md_path)
    if write:
        _bs_atomic_write_json(json_path, report)
        _bs_atomic_write_text(md_path, _bs_render_audit_markdown(report))
    return report


def _bs_line_span(text: str, lineno: int) -> Tuple[int, int]:
    starts = _bs_line_starts(text)
    idx = max(1, int(lineno)) - 1
    if idx >= len(starts):
        return len(text), len(text)
    start = starts[idx]
    end = starts[idx + 1] if idx + 1 < len(starts) else len(text)
    return start, end


def repair_book_surface(project_root: Optional[Path] = None,
                        merged_path: Optional[Path] = None,
                        output_dir: Optional[Path] = None,
                        apply: bool = False,
                        json_out: Optional[Path] = None,
                        md_out: Optional[Path] = None) -> Dict[str, Any]:
    """Apply only deterministic surface edits; never rewrite prose."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_root = Path(output_dir) if output_dir else root / "output"
    merged = _bs_resolve_merged_path(root, merged_path, out_root)
    if not merged.exists():
        report = audit_book_surface(root, merged, out_root, json_out, md_out, write=True)
        return {**report, "apply_requested": apply, "changed": False,
                "repair_ops": 0, "unresolved": ["merged_missing"]}
    try:
        text = merged.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        report = audit_book_surface(root, merged, out_root, json_out, md_out, write=True)
        return {**report, "apply_requested": apply, "changed": False,
                "repair_ops": 0, "unresolved": [f"merged_unreadable:{exc}"]}

    before_sha = _bs_sha256_text(text)
    collected = _bs_collect_findings(root, text)
    findings = collected["findings"]
    ops: List[Dict[str, Any]] = []
    unresolved: List[str] = []
    replaced_heading_lines = set()

    headings = _bs_headings(text)
    h1 = [item for item in headings if item["level"] == 1]
    contract = load_title_contract(root)
    entries = _bs_contract_entry_map(contract)
    order = contract.get("chapter_order") if isinstance(contract.get("chapter_order"), list) else list(entries)
    contract_ids = [cid for cid in order if cid in entries]
    expected = [entries[cid].get("heading_auto", "") for cid in contract_ids]
    actual = list(h1)
    if expected and len(actual) == len(expected) + 1:
        actual.pop(0)
    if expected and len(actual) == len(expected):
        for got, cid in zip(actual, contract_ids):
            exp = str(entries[cid].get("heading_auto") or "").strip()
            if exp and got["text"] != exp:
                ops.append({
                    "start": got["start"], "end": got["line_end"],
                    "replacement": f"# {exp}", "reason": "heading_contract",
                    "chapter_id": cid,
                })
                replaced_heading_lines.add(got["line"])
    elif expected:
        unresolved.append(
            f"heading_count_mismatch: expected={len(expected)} actual={len(actual)}")

    for finding in findings:
        kind = finding.get("kind")
        if kind == "heading_punctuation" and finding.get("line") not in replaced_heading_lines:
            start, end = _bs_line_span(text, int(finding.get("line") or 0))
            line = text[start:end].rstrip("\n")
            fixed = re.sub(r"[。．.]+\s*$", "", line)
            if fixed != line:
                ops.append({"start": start, "end": start + len(line),
                            "replacement": fixed,
                            "reason": "heading_punctuation"})
                replaced_heading_lines.add(int(finding.get("line") or 0))
        elif kind == "heading_duplicate":
            start, end = _bs_line_span(text, int(finding.get("duplicate_line") or 0))
            ops.append({"start": start, "end": end, "replacement": "",
                        "reason": "heading_duplicate"})
        elif kind == "book_title_latin":
            zh_title = _bs_clean_title(contract.get("book_title_zh") or _bs_book_title_zh(root))
            if zh_title:
                start, end = _bs_line_span(text, int(finding.get("line") or 0))
                line_end = text.find("\n", start)
                if line_end < 0:
                    line_end = len(text)
                ops.append({"start": start, "end": line_end,
                            "replacement": f"# {zh_title}",
                            "reason": "book_title_zh"})
            else:
                unresolved.append("book_title_latin_without_zh")
        elif kind == "footnote_anchor_mismatch":
            note_id = str(finding.get("note_id") or "")
            for ref in finding.get("remove_refs") or []:
                offset = int(ref.get("offset") or 0)
                ops.append({"start": offset, "end": offset + len(f"[^{note_id}]"),
                            "replacement": "", "reason": "footnote_wrong_anchor"})
        elif kind == "footnote_duplicate_marker":
            offset = int(finding.get("remove_offset") or 0)
            note_id = str(finding.get("note_id") or "")
            ops.append({"start": offset, "end": offset + len(f"[^{note_id}]"),
                        "replacement": "", "reason": "footnote_duplicate_marker"})
        elif kind == "name_separator_variant":
            compact = str(finding.get("compact") or "")
            canonical = str(finding.get("canonical") or "")
            if compact and canonical:
                for match in re.finditer(re.escape(compact), text):
                    ops.append({"start": match.start(), "end": match.end(),
                                "replacement": canonical,
                                "reason": "name_separator_variant"})
        elif kind == "inline_note_carrier":
            # The deterministic conversion loop below replaces every inline
            # carrier with a numbered reference and appends its definition.
            # Do not also report it as unresolved.
            continue

    inline_notes = _bs_inline_notes(text)
    existing_ids = set(re.findall(r"\[\^([^\]]+)\]", text))
    inline_defs: List[str] = []
    inline_counter = 1
    for note in inline_notes:
        note_id = f"surface_inline_{inline_counter:03d}"
        while note_id in existing_ids:
            inline_counter += 1
            note_id = f"surface_inline_{inline_counter:03d}"
        inline_counter += 1
        existing_ids.add(note_id)
        ops.append({
            "start": note["offset"], "end": note["end"],
            "replacement": f"[^{note_id}]", "reason": "inline_note_to_footnote",
        })
        inline_defs.append(f"[^{note_id}]: {note['content']}")

    # Reject overlapping edits rather than corrupting offsets.  Production
    # findings are independent lines/markers; an overlap signals a parser bug
    # and must remain visible as unresolved.
    ops.sort(key=lambda item: (item["start"], item["end"]))
    accepted: List[Dict[str, Any]] = []
    cursor = -1
    for op in ops:
        if int(op["start"]) < cursor:
            unresolved.append(f"overlapping_op:{op.get('reason')}")
            continue
        accepted.append(op)
        cursor = int(op["end"])

    new_text = text
    for op in sorted(accepted, key=lambda item: (item["start"], item["end"]), reverse=True):
        new_text = new_text[:int(op["start"])] + str(op["replacement"]) + new_text[int(op["end"]):]
    if inline_defs:
        separator = "" if new_text.endswith("\n\n") else (
            "\n" if new_text.endswith("\n") else "\n\n")
        new_text += separator + "\n".join(inline_defs) + "\n"

    changed = new_text != text
    backup_path = merged.with_name(merged.name + ".book-surface.bak")
    if apply and changed:
        shutil.copy2(merged, backup_path)
        _bs_atomic_write_text(merged, new_text)

    report = audit_book_surface(root, merged, out_root, json_out, md_out, write=True)
    blocking = [item for item in report.get("findings") or []
                if item.get("severity") == "blocking"]
    return {
        **report,
        "apply_requested": bool(apply),
        "changed": changed,
        "before_sha256": before_sha,
        "after_sha256": report.get("merged_sha256"),
        "backup_path": str(backup_path) if apply and changed else "",
        "repair_ops": len(accepted),
        "dry_run_remaining_blocking": len(blocking) if not apply else 0,
        "unresolved": sorted(set(unresolved)),
    }


def verify_book_surface_report(project_root: Optional[Path] = None,
                               merged_path: Optional[Path] = None,
                               output_dir: Optional[Path] = None,
                               report_path: Optional[Path] = None) -> Dict[str, Any]:
    """Recompute byte bindings and blocking findings instead of trusting status."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_root = Path(output_dir) if output_dir else root / "output"
    merged = _bs_resolve_merged_path(root, merged_path, out_root)
    report_file = Path(report_path) if report_path else out_root / SURFACE_REPORT_JSON
    failures: List[str] = []
    if not report_file.exists():
        return {"ok": False, "failures": [f"⑲ 成书表层审计报告缺失: {report_file}"],
                "stats": {"report": str(report_file), "applicable": True}}
    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"ok": False, "failures": [f"⑲ 成书表层审计报告不可读: {exc}"],
                "stats": {"report": str(report_file), "applicable": True}}
    if not isinstance(report, dict) or report.get("schema_version") != BOOK_SURFACE_SCHEMA_VERSION:
        failures.append("⑲ 成书表层审计报告 schema 不匹配")
        report = report if isinstance(report, dict) else {}
    if report.get("status") != "verified":
        failures.append(f"⑲ 成书表层审计状态不是 verified: {report.get('status')}")
    if not merged.exists():
        failures.append(f"⑲ 成稿不存在: {merged}")
        current_text = ""
    else:
        try:
            current_text = merged.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            failures.append(f"⑲ 成稿不可读: {exc}")
            current_text = ""
    current_merged_sha = _bs_sha256_text(current_text) if current_text else ""
    if not report.get("merged_sha256") or report.get("merged_sha256") != current_merged_sha:
        failures.append("⑲ 审计报告绑定的 merged SHA256 与当前成稿不一致")
    contract_path = root / "input" / TITLE_CONTRACT_NAME
    glossary_path = root / "input" / SOURCE_GLOSSARY_NAME
    current_contract_sha = _bs_sha256_file(contract_path) if contract_path.exists() else ""
    current_glossary_sha = _bs_sha256_file(glossary_path) if glossary_path.exists() else ""
    if report.get("title_contract_sha256", "") != current_contract_sha:
        failures.append("⑲ 审计报告绑定的标题契约 SHA256 与当前文件不一致")
    if report.get("source_glossary_sha256", "") != current_glossary_sha:
        failures.append("⑲ 审计报告绑定的源术语表 SHA256 与当前文件不一致")
    if contract_path.exists() and not title_contract_is_current(root):
        failures.append("⑲ title_contract.json 已过期（章节源文变化），必须重建")
    if current_text:
        recollected = _bs_collect_findings(root, current_text)
        current_blocking = [item for item in recollected.get("findings") or []
                            if item.get("severity") == "blocking"]
        if current_blocking:
            failures.append(
                f"⑲ 当前成稿仍有 {len(current_blocking)} 个表层阻断项；"
                f"样例={[item.get('kind') for item in current_blocking[:8]]}")
        reported_blocking = [item for item in report.get("findings") or []
                             if isinstance(item, dict)
                             and item.get("severity") == "blocking"]
        if reported_blocking != current_blocking:
            failures.append("⑲ 审计报告的阻断项与当前重算结果不一致")
    else:
        recollected = {}
    stats = {
        "report": str(report_file),
        "applicable": True,
        "status": report.get("status"),
        "merged_sha256": current_merged_sha,
        "blocking": len([item for item in (recollected.get("findings") or [])
                         if item.get("severity") == "blocking"]),
        "warnings": len(recollected.get("warnings") or []),
        "surface_stats": recollected.get("stats") or {},
    }
    return {"ok": not failures, "failures": failures, "stats": stats}
