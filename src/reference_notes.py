"""Deterministic reference-note materializer.

The Reference Agent records ``RETAIN_AND_ANNOTATE`` as a decision: keep the
established translation *and* explain the cultural reference.  The rewriter is
deliberately forbidden from inventing new footnotes, so a separate consumer is
needed after merge.  This module is that consumer.

It is intentionally deterministic:

* only consumes decisions already present in ``db/decision_db.sqlite``;
* requires the source term to still occur in the current book source;
* requires the established translation to occur in the merged manuscript;
* strips process-language from Decision DB ``reason`` fields;
* inserts one Markdown footnote at the term's first occurrence;
* is idempotent and leaves existing notes untouched.

The merged manuscript is the only product artifact written.  ``final.json``
files remain translation-stage artifacts; notes are a book-level editorial
layer and are produced after merge, before ``notes-normalize`` renumbers them.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


REFERENCE_NOTES_SCHEMA_VERSION = 3
REFERENCE_NOTES_MAX_NOTES = 400
REFERENCE_NOTES_JSON = "reference_note_coverage.json"
REFERENCE_NOTES_MD = "reference_note_coverage.md"

_STRATEGY = "RETAIN_AND_ANNOTATE"
_REF_NOTE_MD_DEF_RE = re.compile(r"^\[\^([^\]]+)\]:\s?(.*)$")
_REF_NOTE_MD_REF_RE = re.compile(r"\[\^([^\]]+)\](?!:)")
_H1_SPLIT_RE = re.compile(r"(?m)^(# .*)$")

_META_RE = re.compile(
    r"保留与加注|保留并加注|保留音译|按约束|直译自|策略池|需加注|应加注|"
    r"加注说明|翻译策略|策略为|RETAIN_AND_ANNOTATE",
    re.IGNORECASE,
)
_OCR_NOTE_RE = re.compile(r"OCR|讹字|误拼|拼写错误|疑为.{0,8}(?:误|错|截断)")

_GENERIC_SOURCES = {
    "a", "an", "the", "and", "or", "but", "if", "when", "where", "what",
    "who", "why", "how", "this", "that", "these", "those", "it", "he",
    "she", "they", "we", "you", "i", "my", "his", "her", "their", "our",
    "your", "not", "no", "yes", "god", "o god", "lord", "lady", "sir",
    "m'lord", "m’lord", "sire", "father", "mother", "son", "daughter",
    "man", "woman", "boy", "girl", "people", "person", "water", "body",
    "life", "death", "time", "love", "fear", "power", "hope", "path",
    "reason", "purpose", "way", "thing", "word", "name", "hand", "eye",
    "dart", "wake", "wakeshot", "hyde", "juggernaut", "baron", "duke",
    "guild", "emperor", "princess", "reverend mother", "mahdi", "soor",
    "worm", "spice", "harkonnen", "atreides", "the duke", "the baron",
    "the h", "h", "lad", "blotted out", "serving two masters",
    "pot-?a-?oie", "chukka",
}
_GENERIC_TARGETS = {
    "是的", "不是", "没有", "一个", "一种", "这个", "那个", "他们", "我们",
    "你们", "自己", "什么", "为什么", "怎么", "这里", "那里", "现在", "后来",
    "上帝啊", "天哪", "啊", "哦", "嗯", "好", "不", "是", "的",
}

_REF_NOTE_QUALITY_MARKERS = (
    "《", "语", "称谓", "称号", "尊称", "组织", "修会", "宗教", "神话",
    "历史", "制度", "法律", "地点", "行星", "星球", "乐器", "武器",
    "生物", "药物", "物质", "技术", "仪式", "帝国", "小说", "典故",
    "圣经", "阿拉伯", "伊斯兰", "希腊", "罗马", "拉丁", "希伯来",
    "法国", "英国", "传说", "术语", "军衔", "爵位", "机构", "文明",
    "星系", "部族", "氏族", "民族", "语言", "经", "诗", "引自", "出自",
    "双关", "隐喻", "谐音", "简称", "缩写", "原名", "本名", "意为",
    "指的是", "指代", "一种", "来自于", "源于", "源自",
)

_PERSON_LIKE_TYPES = {"person"}
_VALID_FOOTNOTE_POLICIES = {"none", "inline", "markdown_footnote"}


def _normalize_text(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).casefold().strip()


def _ref_note_sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _ref_note_now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _read_footnote_policy(project_root: Path) -> str:
    """Read the per-book output contract; missing/corrupt profiles are inline."""
    profile_path = Path(project_root) / "input" / "book_profile.json"
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return "inline"
    policy = str(profile.get("footnote_policy") or "inline").strip().lower()
    return policy if policy in _VALID_FOOTNOTE_POLICIES else "inline"


def _connect_reference_decision_db_readonly(
    db_path: Path,
) -> sqlite3.Connection:
    """Open authority input without acquiring write/WAL side effects."""
    resolved = Path(db_path).resolve()
    uri = resolved.as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _ref_note_atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _ref_note_atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    _ref_note_atomic_write_text(
        path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _resolve_merged_path(project_root: Path, output_dir: Path) -> Path:
    """Resolve the canonical merged file, with a small import-free fallback."""
    try:
        from src.book_lint import resolve_book_output_path  # type: ignore

        return Path(resolve_book_output_path(project_root=str(project_root),
                                             output_dir=str(output_dir),
                                             prefer_existing=True))
    except Exception:
        for name in ("translated_full.md",):
            p = output_dir / name
            if p.exists():
                return p
        candidates = sorted(output_dir.glob("*.md"))
        return candidates[0] if candidates else output_dir / "translated_full.md"


def _read_source_corpus(project_root: Path) -> str:
    parts: List[str] = []
    for path in sorted((project_root / "input").glob("ch??.md")):
        try:
            parts.append(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
    return "\n".join(parts)


def _load_entity_type_index(conn: sqlite3.Connection) -> Tuple[Dict[str, set], Dict[str, set], set]:
    """Return source->types, canonical->types, and person canonical names."""
    by_source: Dict[str, set] = defaultdict(set)
    by_canonical: Dict[str, set] = defaultdict(set)
    person_canonicals: set = set()
    try:
        rows = conn.execute(
            "SELECT canonical_name, source_names, entity_type, context_names "
            "FROM entity_registry"
        ).fetchall()
    except sqlite3.DatabaseError:
        return {}, {}, set()
    for canonical, source_names, entity_type, context_names in rows:
        typ = str(entity_type or "other").strip().lower() or "other"
        canon = _normalize_text(str(canonical or ""))
        if canon:
            by_canonical[canon].add(typ)
            if typ in _PERSON_LIKE_TYPES:
                person_canonicals.add(canon)
        for field in (source_names, context_names):
            try:
                vals = json.loads(field or "[]")
            except (TypeError, ValueError, json.JSONDecodeError):
                vals = []
            if not isinstance(vals, list):
                continue
            for value in vals:
                key = _normalize_text(str(value or ""))
                if key:
                    by_source[key].add(typ)
    return dict(by_source), dict(by_canonical), person_canonicals


def _reason_fields(reason: str) -> Tuple[str, str]:
    reason = str(reason or "")
    m = re.search(r"【来源】(.*?)(?:\s*\|\s*【策略】|$)", reason, re.S)
    source_note = re.sub(r"\s+", " ", m.group(1) if m else "").strip()
    m2 = re.search(r"【依据】(.*)$", reason, re.S)
    basis = re.sub(r"\s+", " ", m2.group(1) if m2 else "").strip()
    return source_note, basis


def _sanitize_note(text: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    text = text.strip("“”\"'‘’「」『』 ")
    # A footnote must stay a footnote: no nested Markdown/link syntax.
    text = text.replace("[", "［").replace("]", "］").replace("|", "｜")
    text = re.sub(r"\s*【(?:来源|策略|依据)】\s*", "", text)
    text = re.sub(r"\s*(?:需|应|可)加注说明.*$", "", text)
    text = re.sub(r"\s*按.{0,12}(?:策略|约束).*$", "", text)
    text = text.strip("。； ")
    if not text:
        return ""
    # Keep complete sentences where possible.
    parts = re.split(r"(?<=[。！？；])", text)
    out = ""
    for part in parts:
        if not part.strip():
            continue
        if out and len(out) + len(part) > max_chars:
            break
        out += part
    out = out or text
    if len(out) > max_chars:
        out = out[:max_chars].rstrip("，、；： ")
    if out and out[-1] not in "。！？…":
        out += "。"
    return out


def _quality_score(source: str, translation: str, note: str, types: set) -> int:
    score = 0
    if types and types - _PERSON_LIKE_TYPES:
        score += 2
    if any(marker in note for marker in _REF_NOTE_QUALITY_MARKERS):
        score += 2
    if len(note) >= 45:
        score += 1
    if len(re.findall(r"[\u4e00-\u9fff]", note)) >= 25:
        score += 1
    if "《" in note or "Dune" in note:
        score += 1
    return score


def _translation_is_person_like(translation: str, types: set,
                                person_canonicals: set) -> bool:
    if types and types - _PERSON_LIKE_TYPES:
        return False
    key = _normalize_text(translation)
    if not key:
        return True
    for canon in person_canonicals:
        if not canon:
            continue
        if key == canon:
            return True
        if len(key) >= 3 and len(canon) >= 3:
            shorter, longer = (key, canon) if len(key) <= len(canon) else (canon, key)
            if shorter in longer and len(shorter) / max(1, len(longer)) >= 0.6:
                return True
    return False


def _candidate_eligible(
    *,
    source: str,
    translation: str,
    note: str,
    types: set,
    person_canonicals: set,
    source_norm: str,
    merged_norm: str,
    merged_prose_norm: str,
    min_score: int,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Return a mechanically deliverable annotation decision.

    ``RETAIN_AND_ANNOTATE`` is already the Reference Agent's editorial
    decision.  This layer owns delivery, not a second editorial veto.  Quality
    score is therefore a deterministic ordering signal only; it must not hide
    decisions merely because a slogan has no entity type or because a proper
    name is only one Han character long.
    """
    source = str(source or "").strip()
    translation = str(translation or "").strip()
    note = _sanitize_note(note, 220)
    s = _normalize_text(source)
    t = _normalize_text(translation)
    if not source or not translation or not note:
        return None, "empty"
    if s in _GENERIC_SOURCES or t in _GENERIC_TARGETS:
        return None, "generic"
    if len(source) > 400:
        return None, "source_too_long"
    if len(note) < 8:
        return None, "note_too_short"
    if s not in source_norm:
        return None, "source_absent"
    if t not in merged_norm:
        return None, "translation_absent"
    if t not in merged_prose_norm:
        # Headings and glossary lines intentionally cannot carry prose
        # footnotes.  Treating them as eligible guarantees ``not_found`` later
        # and, before the delivery fix below, prevented every other valid note
        # from being written because one unplaceable candidate made the whole
        # apply pass ``partial``.
        return None, "translation_not_in_prose"
    if _META_RE.search(note):
        return None, "meta_note"
    if re.match(r"^(?:o|oh|ah)\b(?!['’ʼ]\w)", source, re.IGNORECASE):
        return None, "interjection"
    if _OCR_NOTE_RE.search(note) and "?" in source:
        return None, "ocr_noise"
    score = _quality_score(source, translation, note, types)
    if _translation_is_person_like(translation, types, person_canonicals):
        # Pure names remain deliverable, but a concept/title with the same
        # surface form should win when two decisions share one translation.
        score -= 2
    cand = {
        "decision_id": None,
        "source": source,
        "translation": translation,
        "note": _sanitize_note(note, 180),
        "score": score,
        "entity_types": sorted(types),
    }
    return cand, "ok"


def extract_reference_note_candidates(
    decision_db_path: Path,
    *,
    project_root: Path,
    merged_text: str,
    min_score: int = 0,
    max_notes: int = REFERENCE_NOTES_MAX_NOTES,
) -> Dict[str, Any]:
    """Extract every mechanically deliverable annotation decision.

    Quality score is retained as ordering metadata for deterministic selection
    within a duplicate-translation group.  It is not an eligibility gate.
    """
    db_path = Path(decision_db_path)
    if not db_path.exists():
        return {"candidates": [], "stats": {"error": "decision_db_missing"},
                "skipped": {}}
    source_corpus = _read_source_corpus(project_root)
    source_norm = _normalize_text(source_corpus)
    # Definitions are not evidence of a term occurring in prose.
    merged_for_match = re.sub(
        r"(?m)^\[\^[^\]]+\]:.*(?:\n(?!\n).*)*", " ", merged_text
    )
    merged_for_match = _REF_NOTE_MD_REF_RE.sub(" ", merged_for_match)
    merged_norm = _normalize_text(merged_for_match)
    prose_lines = [
        line for line in merged_for_match.splitlines()
        if line.strip()
        and not line.lstrip().startswith("#")
        and not re.match(
            r"^\s*(?:[-*+]\s+)?\*\*[^*\n]{1,90}\*\*\s*[：:]", line)
    ]
    merged_prose_norm = _normalize_text("\n".join(prose_lines))
    con = _connect_reference_decision_db_readonly(db_path)
    try:
        columns = {
            str(row[1]) for row in con.execute(
                "PRAGMA table_info(decision_db)").fetchall()
        }
        required = {"id", "source_key", "translation", "reason"}
        if not required.issubset(columns):
            return {
                "candidates": [],
                "stats": {
                    "error": "decision_db_schema_incomplete",
                    "missing_columns": sorted(required - columns),
                },
                "skipped": {},
            }
        by_source, by_canonical, person_canonicals = _load_entity_type_index(con)
        rows = con.execute(
            "SELECT id, source_key, translation, COALESCE(reason, '') "
            "FROM decision_db ORDER BY id"
        ).fetchall()
    finally:
        con.close()

    skipped: Counter = Counter()
    candidates: List[Dict[str, Any]] = []
    retain_rows = 0
    for decision_id, source_key, translation, reason in rows:
        reason = str(reason or "")
        if _STRATEGY not in reason.upper():
            continue
        retain_rows += 1
        note_text, _basis = _reason_fields(reason)
        s = _normalize_text(str(source_key or ""))
        t = _normalize_text(str(translation or ""))
        types = set(by_source.get(s, set())) or set(by_canonical.get(t, set()))
        cand, why = _candidate_eligible(
            source=str(source_key or ""),
            translation=str(translation or ""),
            note=note_text,
            types=types,
            person_canonicals=person_canonicals,
            source_norm=source_norm,
            merged_norm=merged_norm,
            merged_prose_norm=merged_prose_norm,
            min_score=min_score,
        )
        skipped[why] += 1
        if cand is None:
            continue
        cand["decision_id"] = int(decision_id)
        candidates.append(cand)

    # One note per established translation.  Prefer the strongest, most
    # informative explanation; decision id is only a deterministic tie-breaker.
    by_translation: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for cand in candidates:
        by_translation[_normalize_text(cand["translation"])].append(cand)
    unique: List[Dict[str, Any]] = []
    for values in by_translation.values():
        unique.append(max(
            values,
            key=lambda c: (int(c["score"]), len(c["note"]),
                           -int(c["decision_id"] or 0)),
        ))
    unique.sort(key=lambda c: (-len(c["translation"]), -int(c["score"]),
                               int(c["decision_id"] or 0)))
    # Longest-first selection prevents a shorter substring candidate from
    # stealing the single prose occurrence owned by a more complete quote.
    # Both source and translation must be nested before suppressing a row;
    # unrelated concepts that merely share a short target remain eligible.
    deduped: List[Dict[str, Any]] = []
    kept_keys: List[Tuple[str, str]] = []
    for cand in unique:
        source_key = _normalize_text(cand["source"])
        translation_key = _normalize_text(cand["translation"])
        nested = any(
            translation_key in kept_translation
            and source_key in kept_source
            for kept_source, kept_translation in kept_keys
        )
        if nested:
            skipped["nested_duplicate"] += 1
            continue
        deduped.append(cand)
        kept_keys.append((source_key, translation_key))
    selected = deduped[:max(0, int(max_notes))]
    skipped["over_limit"] = max(0, len(deduped) - len(selected))
    stats = {
        "decision_rows": len(rows),
        "retain_and_annotate_rows": retain_rows,
        "eligible_rows": len(candidates),
        "unique_translations": len(unique),
        "selected": len(selected),
        "min_score": int(min_score),
        "score_role": "ranking_only",
        "max_notes": int(max_notes),
        "source_chars": len(source_corpus),
        "merged_chars": len(merged_text),
    }
    return {"candidates": selected, "stats": stats, "skipped": dict(skipped)}


def _note_definitions(text: str) -> Dict[str, str]:
    """Return footnote id -> definition text, including continuation lines."""
    lines = text.splitlines()
    defs: Dict[str, str] = {}
    for i, line in enumerate(lines):
        m = _REF_NOTE_MD_DEF_RE.match(line)
        if not m:
            continue
        note_id = str(m.group(1))
        content = str(m.group(2) or "").strip()
        j = i + 1
        continuation: List[str] = []
        while j < len(lines) and lines[j].strip():
            if _REF_NOTE_MD_DEF_RE.match(lines[j]):
                break
            continuation.append(lines[j].strip())
            j += 1
        if continuation:
            content = " ".join([content] + continuation).strip()
        defs[note_id] = content
    return defs


def _existing_note_keys(text: str) -> Tuple[set, set]:
    """Return normalized leading headwords and existing footnote ids."""
    keys: set = set()
    defs = _note_definitions(text)
    for content in defs.values():
        content = re.sub(r"^\*{0,2}\s*", "", content)
        # Leading forms: “词条”：… / 词条：… / 词条（原名）：…
        km = re.match(r"^[“\"「『]?([^：:（(\n]{2,48})[”\"」』]?\s*[：:]", content)
        if not km:
            km = re.match(r"^[“\"「『]?([^：:（(\n]{2,48})[”\"」』]?\s*[（(]", content)
        if km:
            key = _normalize_text(km.group(1))
            if key:
                keys.add(key)
    return keys, set(defs)


def _existing_note_contents(text: str) -> List[str]:
    """Collect footnote definitions and translator-note paragraphs."""
    out: List[str] = [
        _normalize_text(content) for content in _note_definitions(text).values()
    ]
    for line in text.splitlines():
        m = re.match(r"^\s*>\s*\*\*译者注：\*\*\s*(.*)$", line)
        if m:
            out.append(_normalize_text(m.group(1)))
    return [x for x in out if x]


def _matching_existing_key(translation: str, existing_keys: set) -> Optional[str]:
    """Return a loose headword collision, used only for an audit warning."""
    t = _normalize_text(translation)
    if not t:
        return None
    for key in sorted(existing_keys, key=lambda value: (-len(value), value)):
        if t == key:
            return key
        if len(t) >= 3 and len(key) >= 3:
            shorter, longer = (t, key) if len(t) <= len(key) else (key, t)
            if shorter in longer and len(shorter) / max(1, len(longer)) >= 0.65:
                return key
    return None


def _is_existing_translation(translation: str, existing_keys: set) -> bool:
    """Backward-compatible boolean view of a loose headword collision."""
    return _matching_existing_key(translation, existing_keys) is not None


def _matching_existing_note(note: str,
                            existing_contents: Sequence[str]) -> Optional[str]:
    """Return a loose note-body collision, used only for an audit warning."""
    needle = _normalize_text(note)
    if len(needle) < 18:
        return None
    for content in existing_contents:
        if needle == content or needle in content or content in needle:
            return content
    return None


def _note_already_present(note: str, existing_contents: Sequence[str]) -> bool:
    """Backward-compatible boolean view of a loose note-body collision."""
    return _matching_existing_note(note, existing_contents) is not None


def _is_glossary_line(text: str, pos: int) -> bool:
    line_start = text.rfind("\n", 0, pos) + 1
    line = text[line_start:pos]
    return bool(re.match(r"^\s*(?:[-*+]\s+)?\*\*[^*\n]{1,90}\*\*\s*[：:]", line))


def _mask_definitions(text: str) -> str:
    def _blank(match: re.Match) -> str:
        return " " * (match.end() - match.start())

    return re.sub(r"(?m)^\[\^[^\]]+\]:.*(?:\n(?!\n).*)*", _blank, text)


def _find_free_occurrence(
    text: str,
    translation: str,
    occupied: Sequence[Tuple[int, int]],
) -> Optional[int]:
    masked = _mask_definitions(text)
    needle = translation
    start = 0
    while True:
        pos = masked.find(needle, start)
        if pos < 0:
            break
        start = pos + max(1, len(needle))
        end = pos + len(needle)
        line_start = masked.rfind("\n", 0, pos) + 1
        if masked[line_start:pos].lstrip().startswith("#"):
            continue
        if _is_glossary_line(masked, pos):
            continue
        tail = masked[end:end + 120]
        if re.match(r"\s*\[\^[^\]]+\]", tail):
            continue
        if any(not (end <= a or pos >= b) for a, b in occupied):
            continue
        return pos
    # NFKC-equivalent punctuation/case differences are common after merge
    # (for example full-width parentheses in a decision versus ASCII
    # parentheses in the manuscript).  Fall back to a folded scan while
    # preserving the original byte offsets used by the caller.
    folded_chars: List[str] = []
    folded_offsets: List[int] = []
    for offset, char in enumerate(masked):
        folded = unicodedata.normalize("NFKC", char).casefold()
        for piece in folded:
            folded_chars.append(piece)
            folded_offsets.append(offset)
    folded_text = "".join(folded_chars)
    folded_needle = _normalize_text(translation)
    if not folded_needle:
        return None
    start = 0
    while True:
        folded_pos = folded_text.find(folded_needle, start)
        if folded_pos < 0:
            return None
        start = folded_pos + max(1, len(folded_needle))
        folded_end = folded_pos + len(folded_needle) - 1
        pos = folded_offsets[folded_pos]
        end = folded_offsets[folded_end] + 1
        if end - pos != len(translation):
            continue
        line_start = masked.rfind("\n", 0, pos) + 1
        if masked[line_start:pos].lstrip().startswith("#"):
            continue
        if _is_glossary_line(masked, pos):
            continue
        tail = masked[end:end + 120]
        if re.match(r"\s*\[\^[^\]]+\]", tail):
            continue
        if any(not (end <= a or pos >= b) for a, b in occupied):
            continue
        return pos


def _annotated_occurrence_in_masked(
    masked: str,
    translation: str,
    valid_ids: set,
) -> Optional[Dict[str, Any]]:
    """Locate a term occurrence in pre-masked text with a defined note."""
    if not valid_ids:
        return None

    def _marker_at(pos: int, end: int) -> Optional[Dict[str, Any]]:
        marker = re.match(r"[ \t]*\[\^([^\]]+)\]", masked[end:end + 160])
        if marker and marker.group(1) in valid_ids:
            return {
                "position": pos,
                "note_id": marker.group(1),
                "marker": marker.group(0).strip(),
            }
        # A canonical headword may carry the marker before its parenthetical
        # alias: ``《泰晤士报》[^42]（The Times）``.  The span itself is still
        # the annotated translation and must not trigger a duplicate note.
        for inner in re.finditer(r"\[\^([^\]]+)\]", masked[pos:end]):
            if inner.group(1) in valid_ids:
                return {
                    "position": pos,
                    "note_id": inner.group(1),
                    "marker": inner.group(0).strip(),
                }
        return None

    start = 0
    while True:
        pos = masked.find(translation, start)
        if pos < 0:
            # Not necessarily an error: NFKC-equivalent punctuation or case
            # differences are common after merge.  Fall through to the folded
            # scan instead of exiting before it can run.
            break
        start = pos + max(1, len(translation))
        end = pos + len(translation)
        line_start = masked.rfind("\n", 0, pos) + 1
        if masked[line_start:pos].lstrip().startswith("#"):
            continue
        if _is_glossary_line(masked, pos):
            continue
        found = _marker_at(pos, end)
        if found is not None:
            return found

    folded_chars: List[str] = []
    folded_offsets: List[int] = []
    for offset, char in enumerate(masked):
        folded = unicodedata.normalize("NFKC", char).casefold()
        for piece in folded:
            folded_chars.append(piece)
            folded_offsets.append(offset)
    folded_mask = "".join(folded_chars)
    folded_needle = _normalize_text(translation)
    if not folded_needle:
        return None
    start = 0
    while True:
        folded_pos = folded_mask.find(folded_needle, start)
        if folded_pos < 0:
            break
        start = folded_pos + max(1, len(folded_needle))
        folded_end = folded_pos + len(folded_needle) - 1
        pos = folded_offsets[folded_pos]
        end = folded_offsets[folded_end] + 1
        line_start = masked.rfind("\n", 0, pos) + 1
        if masked[line_start:pos].lstrip().startswith("#"):
            continue
        if _is_glossary_line(masked, pos):
            continue
        found = _marker_at(pos, end)
        if found is not None:
            return found

    # A canonical headword may carry its marker before a parenthetical alias,
    # e.g. ``《泰晤士报》[^42]（The Times）`` against candidate
    # ``《泰晤士报》（The Times）``.  The marker splits the printable span, so
    # scan a view with valid markers elided while retaining original offsets.
    elided_chars: List[str] = []
    elided_offsets: List[int] = []
    cursor = 0
    for marker_match in re.finditer(r"\[\^([^\]]+)\]", masked):
        if marker_match.group(1) not in valid_ids:
            continue
        for offset in range(cursor, marker_match.start()):
            folded = unicodedata.normalize("NFKC", masked[offset]).casefold()
            for piece in folded:
                elided_chars.append(piece)
                elided_offsets.append(offset)
        cursor = marker_match.end()
    for offset in range(cursor, len(masked)):
        folded = unicodedata.normalize("NFKC", masked[offset]).casefold()
        for piece in folded:
            elided_chars.append(piece)
            elided_offsets.append(offset)
    elided_mask = "".join(elided_chars)
    start = 0
    while True:
        elided_pos = elided_mask.find(folded_needle, start)
        if elided_pos < 0:
            return None
        start = elided_pos + max(1, len(folded_needle))
        elided_end = elided_pos + len(folded_needle) - 1
        pos = elided_offsets[elided_pos]
        end = elided_offsets[elided_end] + 1
        line_start = masked.rfind("\n", 0, pos) + 1
        if masked[line_start:pos].lstrip().startswith("#"):
            continue
        if _is_glossary_line(masked, pos):
            continue
        found = _marker_at(pos, end)
        if found is not None:
            return found


def _annotated_occurrence(
    text: str,
    translation: str,
    note_ids: Optional[set] = None,
) -> Optional[Dict[str, Any]]:
    """Locate a prose term occurrence immediately followed by a real note."""
    definitions = _note_definitions(text)
    valid_ids = {key for key, value in definitions.items() if value.strip()}
    if note_ids is not None:
        valid_ids &= {str(value) for value in note_ids}
    return _annotated_occurrence_in_masked(
        _mask_definitions(text), translation, valid_ids)


def _has_annotated_translation(text: str, translation: str) -> bool:
    """Return True when any prose occurrence carries a defined footnote."""
    return _annotated_occurrence(text, translation) is not None


def verify_reference_note_evidence(text: str,
                                   evidence: Any) -> Dict[str, Any]:
    """Independently verify report evidence against the actual manuscript.

    A claimed delivered note is valid only when the exact translation is
    followed by the recorded Markdown marker in prose and that marker has a
    non-empty definition.  Counts and status fields are never trusted alone.
    """
    if not isinstance(evidence, list):
        return {
            "ok": False,
            "checked": 0,
            "failures": ["evidence 不是列表"],
        }
    definitions = _note_definitions(text)
    masked = _mask_definitions(text)
    failures: List[str] = []
    for index, item in enumerate(evidence):
        if not isinstance(item, dict):
            failures.append(f"evidence[{index}] 不是对象")
            continue
        translation = str(item.get("translation") or "").strip()
        note_id = str(item.get("note_id") or "").strip()
        source = str(item.get("source") or "").strip()
        label = f"evidence[{index}] {source or '?'} → {translation or '?'}"
        if not translation or not note_id:
            failures.append(f"{label}: 缺少 translation/note_id")
            continue
        if not definitions.get(note_id, "").strip():
            failures.append(f"{label}: 注 {note_id} 没有非空定义")
            continue
        occurrence = _annotated_occurrence_in_masked(
            masked, translation, {note_id})
        if occurrence is None:
            failures.append(
                f"{label}: 成稿中该译名后没有 [{note_id}] 脚注标记")
    return {
        "ok": not failures,
        "checked": len(evidence),
        "failures": failures,
    }


def materialize_reference_notes_text(
    merged_text: str,
    candidates: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Insert deterministic footnote markers/definitions into merged text."""
    parts = _H1_SPLIT_RE.split(merged_text)
    existing_keys, existing_ids = _existing_note_keys(merged_text)
    definitions = _note_definitions(merged_text)
    valid_existing_ids = {
        note_id for note_id in existing_ids
        if definitions.get(note_id, "").strip()
    }
    masked_merged = _mask_definitions(merged_text)
    existing_contents = _existing_note_contents(merged_text)
    occupied: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    insertions: List[Dict[str, Any]] = []
    already: List[Dict[str, Any]] = []
    existing_evidence: List[Dict[str, Any]] = []
    soft_collisions: List[Dict[str, Any]] = []
    not_found: List[Dict[str, Any]] = []

    for cand in candidates:
        translation = str(cand.get("translation") or "")
        if not translation:
            continue
        annotated = _annotated_occurrence_in_masked(
            masked_merged, translation, valid_existing_ids)
        if annotated is not None:
            already.append(cand)
            existing_evidence.append({
                "source": cand.get("source"),
                "translation": translation,
                "note_id": annotated["note_id"],
                "position": annotated["position"],
            })
            continue
        key_collision = _matching_existing_key(translation, existing_keys)
        note_collision = _matching_existing_note(
            str(cand.get("note") or ""), existing_contents)
        if key_collision is not None or note_collision is not None:
            reasons: List[Dict[str, Any]] = []
            if key_collision is not None:
                reasons.append({
                    "kind": "translation_key",
                    "matched": key_collision,
                })
            if note_collision is not None:
                reasons.append({
                    "kind": "note_content",
                    "matched": note_collision[:120],
                })
            soft_collisions.append({
                "source": cand.get("source"),
                "translation": translation,
                "reasons": reasons,
            })
        located: Optional[Tuple[int, int]] = None
        for idx in range(0, len(parts), 2):
            segment = parts[idx]
            if not segment:
                continue
            pos = _find_free_occurrence(segment, translation, occupied[idx])
            if pos is not None:
                located = (idx, pos)
                break
        if located is None:
            not_found.append(cand)
            continue
        idx, pos = located
        end = pos + len(translation)
        occupied[idx].append((pos, end))
        insertions.append({
            "candidate": cand,
            "part_index": idx,
            "position": pos,
            "translation": translation,
        })

    if not insertions:
        return {
            "text": merged_text,
            "insertions": [],
            "already": already,
            "existing_evidence": existing_evidence,
            "inserted_evidence": [],
            "soft_collisions": soft_collisions,
            "not_found": not_found,
            "changed": False,
            "existing_note_ids": sorted(existing_ids),
        }

    numbered: List[Dict[str, Any]] = []
    for n, item in enumerate(insertions, 1):
        item = dict(item)
        item["note_id"] = f"ref-{n:04d}"
        numbered.append(item)
    defs_by_part: Dict[int, List[str]] = defaultdict(list)
    for item in sorted(numbered, key=lambda x: (x["part_index"], x["position"])):
        cand = item["candidate"]
        defs_by_part[item["part_index"]].append(
            f"[^{item['note_id']}]: {cand['note']}"
        )

    new_parts = list(parts)
    for idx in sorted({x["part_index"] for x in numbered}):
        segment = new_parts[idx]
        items = [x for x in numbered if x["part_index"] == idx]
        for item in sorted(items, key=lambda x: x["position"], reverse=True):
            pos = item["position"]
            end = pos + len(item["translation"])
            segment = segment[:end] + f"[^{item['note_id']}]" + segment[end:]
        defs = defs_by_part.get(idx) or []
        if defs:
            segment = segment.rstrip("\n") + "\n\n---\n\n" + "\n".join(defs) + "\n\n"
        new_parts[idx] = segment

    return {
        "text": "".join(new_parts),
        "insertions": numbered,
        "already": already,
        "existing_evidence": existing_evidence,
        "inserted_evidence": [
            {
                "source": item["candidate"].get("source"),
                "translation": item["translation"],
                "note_id": item["note_id"],
                "position": item["position"],
            }
            for item in numbered
        ],
        "soft_collisions": soft_collisions,
        "not_found": not_found,
        "changed": True,
        "existing_note_ids": sorted(existing_ids),
    }


def _report_markdown(report: Dict[str, Any]) -> str:
    stats = report.get("stats") or {}
    skipped = report.get("skipped") or {}
    lines = [
        "# 考据注覆盖报告 (reference notes)",
        "",
        f"- 模式: {'APPLY' if report.get('applied') else 'DRY RUN'}",
        f"- 状态: {report.get('status', '')}",
        f"- 合并稿: {report.get('merged_path', '')}",
        f"- 合并稿字符: {stats.get('merged_chars', 0)}",
        f"- 决策总数: {stats.get('decision_rows', 0)}；"
        f"保留并加注: {stats.get('retain_and_annotate_rows', 0)}；"
        f"通过筛选: {stats.get('eligible_rows', 0)}；"
        f"去重后: {stats.get('unique_translations', 0)}；"
        f"候选上限: {stats.get('selected', 0)}",
        f"- 新增脚注: {report.get('inserted', 0)}；"
        f"已有真实脚注: {report.get('existing', 0)}；"
        f"未定位: {report.get('not_found', 0)}",
        f"- 宽松撞词（仅告警，不抑制落注）: "
        f"{len(report.get('soft_collisions') or [])}",
        "",
    ]
    if skipped:
        lines.append("## 筛选淘汰")
        lines.append("")
        for key, value in sorted(skipped.items()):
            lines.append(f"- {key}: {value}")
        lines.append("")
    existing_evidence = report.get("existing_evidence") or []
    if existing_evidence:
        lines.append("## 已有真实脚注（逐条证据）")
        lines.append("")
        for item in existing_evidence:
            lines.append(
                f"- `{item.get('source', '')}` → `{item.get('translation', '')}`"
                f"：`[^{item.get('note_id', '')}]` @ {item.get('position', '-')}"
            )
        lines.append("")
    soft_collisions = report.get("soft_collisions") or []
    if soft_collisions:
        lines.append("## 宽松撞词告警（未抑制落注）")
        lines.append("")
        for item in soft_collisions:
            reasons = ", ".join(
                f"{r.get('kind')}={r.get('matched', '')}"
                for r in (item.get("reasons") or [])
            )
            lines.append(
                f"- `{item.get('source', '')}` → `{item.get('translation', '')}`"
                f"：{reasons}"
            )
        lines.append("")
    sample = report.get("samples") or []
    if sample:
        lines.append("## 新增样例")
        lines.append("")
        for item in sample:
            lines.append(
                f"- `{item.get('source', '')}` → `{item.get('translation', '')}`："
                f"{item.get('note', '')}"
            )
        lines.append("")
    lines += ["---", "*由 reference-notes 子命令自动生成*", ""]
    return "\n".join(lines)


def materialize_reference_notes_outputs(
    project_root: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    *,
    apply: bool = False,
    verify_only: bool = False,
    min_score: int = 0,
    max_notes: int = REFERENCE_NOTES_MAX_NOTES,
    json_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Materialize reference notes into the merged manuscript."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_root = Path(output_dir) if output_dir else root / "output"
    merged_path = _resolve_merged_path(root, out_root)
    db_path = root / "db" / "decision_db.sqlite"
    footnote_policy = _read_footnote_policy(root)
    report: Dict[str, Any] = {
        "schema_version": REFERENCE_NOTES_SCHEMA_VERSION,
        "generated_at": _ref_note_now_iso(),
        "merged_path": str(merged_path),
        "decision_db": str(db_path),
        "policy": footnote_policy,
        "applied": bool(apply),
        "status": "noop",
        "inserted": 0,
        "existing": 0,
        "not_found": 0,
        "existing_evidence": [],
        "inserted_evidence": [],
        "soft_collisions": [],
        "not_found_details": [],
        "stats": {},
        "skipped": {},
        "samples": [],
    }
    if not merged_path.exists():
        report["status"] = "merged_missing"
        report["error"] = f"merged manuscript not found: {merged_path}"
    elif footnote_policy != "markdown_footnote":
        report["status"] = "skipped_by_policy"
        report["error"] = f"footnote_policy={footnote_policy}"
    elif not db_path.exists():
        report["status"] = "decision_db_missing"
        report["error"] = f"decision DB not found: {db_path}"
    else:
        original = merged_path.read_text(encoding="utf-8")
        extraction = extract_reference_note_candidates(
            db_path,
            project_root=root,
            merged_text=original,
            min_score=min_score,
            max_notes=max_notes,
        )
        candidates = extraction.get("candidates") or []
        report["stats"] = extraction.get("stats") or {}
        report["skipped"] = extraction.get("skipped") or {}
        if not candidates:
            report["status"] = "no_candidates"
        else:
            result = materialize_reference_notes_text(original, candidates)
            report["inserted"] = len(result.get("insertions") or [])
            report["existing"] = len(result.get("already") or [])
            report["not_found"] = len(result.get("not_found") or [])
            report["existing_evidence"] = result.get("existing_evidence") or []
            report["inserted_evidence"] = result.get("inserted_evidence") or []
            report["soft_collisions"] = result.get("soft_collisions") or []
            report["not_found_details"] = [
                {
                    "source": x.get("source"),
                    "translation": x.get("translation"),
                }
                for x in (result.get("not_found") or [])
            ]
            report["samples"] = [
                {
                    "source": x["candidate"].get("source"),
                    "translation": x["candidate"].get("translation"),
                    "note": x["candidate"].get("note"),
                }
                for x in (result.get("insertions") or [])[:20]
            ]
            report["merged_sha256_before"] = _ref_note_sha256_text(original)
            report["merged_sha256_after"] = _ref_note_sha256_text(result["text"])
            delivered_unique = len({
                _normalize_text(str(item.get("translation") or ""))
                for item in (report["inserted_evidence"]
                             + report["existing_evidence"])
                if str(item.get("translation") or "").strip()
            })
            selected = int(report["stats"].get("selected") or 0)
            not_found = int(report.get("not_found") or 0)
            report["stats"].update({
                "delivered_unique": delivered_unique,
                "missing_unmaterialized": max(
                    0, selected - delivered_unique - not_found),
                "coverage_ratio": (
                    round(delivered_unique / selected, 6) if selected else 1.0),
            })
            if verify_only:
                # Post-normalization evidence refresh: never write prose here.
                # A non-empty insertion set means notes-normalize exposed a gap;
                # the gate must fail rather than silently reinsert after the
                # normalization pass has already finished.
                evidence_check = verify_reference_note_evidence(
                    result["text"], report["existing_evidence"])
                report["evidence_verification"] = evidence_check
                report["status"] = (
                    "verified"
                    if (not result.get("changed") and evidence_check["ok"]
                        and not_found == 0)
                    else "coverage_incomplete"
                )
            else:
                if apply and result.get("changed"):
                    # A few unplaceable candidates must not suppress delivery
                    # of every note that was located successfully.  The
                    # remaining ``partial`` status keeps the gate fail-closed,
                    # while the merged manuscript contains all valid inserts.
                    _ref_note_atomic_write_text(merged_path, result["text"])
                if not_found > 0:
                    report["status"] = "partial"
                elif not result.get("changed"):
                    report["status"] = "up_to_date"
                elif apply:
                    report["status"] = "applied"
                else:
                    report["status"] = "dry_run"

    json_path = Path(json_out) if json_out else out_root / REFERENCE_NOTES_JSON
    md_path = out_root / REFERENCE_NOTES_MD
    _ref_note_atomic_write_json(json_path, report)
    _ref_note_atomic_write_text(md_path, _report_markdown(report))
    report["report_json"] = str(json_path)
    report["report_md"] = str(md_path)
    return report


__all__ = [
    "REFERENCE_NOTES_SCHEMA_VERSION",
    "REFERENCE_NOTES_MAX_NOTES",
    "REFERENCE_NOTES_JSON",
    "REFERENCE_NOTES_MD",
    "extract_reference_note_candidates",
    "materialize_reference_notes_text",
    "materialize_reference_notes_outputs",
    "verify_reference_note_evidence",
]
