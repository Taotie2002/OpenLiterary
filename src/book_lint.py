"""成书样式单源化 + lint（Round 119 T5）。

事实源：本文件；整合副本：src/translator_agent.py（逐字镜像，见
tests/test_round119_mirror_parity.py）。

职责:
  - normalize_final_style  引号统一（“”）/ 脚注制式统一（[^n]）/
    注释区块标题行与策略元语清除 / 悬空定义转章末译者注（报告留痕）；
  - finalize_outputs       对 output/ch*/*_final.json 批量执行（dry-run/apply）；
  - lint_texts / lint_book 成书级 lint（finals + merged 双跑）；
  - postprocess_chunk_text merge 前处理（页眉/版本行/内嵌章节标题剥离）；
  - chapter_heading        merge 层章节标题（auto|bilingual|zh|keep 四制式）。
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

_SUPER = "¹²³⁴⁵⁶⁷⁸⁹"

# 注释区块标题行（"**脚注：**" / "**【脚注】**" / "**脚注（…策略）**" /
# "**脚注**（典故保留并加注）：" 等）。仅匹配"整行即标题"的形态。
_FOOTNOTE_HEADER_RE = re.compile(
    r'^\s*\*{0,2}\s*【?脚注】?\s*\*{0,2}'
    r'(?:\s*[（(][^）)\n]{0,48}[）)])?'
    r'\s*\*{0,2}\s*[：:]?\s*\*{0,2}\s*$'
)
_SUP_DEF_RE = re.compile(r'^\s*([¹²³⁴⁵⁶⁷⁸⁹]+)\s+(\S.*)$')
_MD_DEF_RE = re.compile(r'^\s*\[\^([^\]]+)\]:\s?(.*)$')
_NUM_DEF_RE = re.compile(r'^\s*(\d+)\.\s+(\S.*)$')
_NUM_DEF_START_RE = re.compile(r'^[“”‘’「『（【*\u4e00-\u9fffA-Za-z]')
_SUP_REF_RE = re.compile(r'[¹²³⁴⁵⁶⁷⁸⁹]+')
_MD_REF_RE = re.compile(r'\[\^([^\]]+)\](?!:)')

# 策略元语禁用表（T5/D5）
_META_TOKENS = ["保留与加注策略", "保留并加注", "策略池", "RETAIN_AND_ANNOTATE",
                "加注策略", "保留音译", "按约束", "直译自"]

# merge 前处理：页眉/版本行（对齐真实字符串，含中英两制式）
_FRONTMATTER_LINE_RE = re.compile(
    r'^\s*#?\s*(?:The Project Gutenberg eBook\b.*|THE MILLENNIUM FULCRUM EDITION\b.*'
    r'|古腾堡计划.*|千[禧年]*年支点版.*|目录|Contents)\s*$')
_CHAPTER_HEAD_RE = re.compile(r'^\s*#{0,6}\s*第[一二三四五六七八九十百千零〇\d]+\s*[章.。．]')
# 部/卷/篇/节标题只在带 `#` 时全局剥离：避免误删正文里的“第一部 山间小屋”
# 这类普通行。裸行只在 chunk 0 的前导标题块内、且整行仅为编号标题时才剥离。
_PART_HEAD_RE = re.compile(r'^\s*#\s*第[一二三四五六七八九十百千零〇\d]+\s*[部卷篇节]')

# merged 章节标题制式：第N章 / 第N部 / 第N卷 / 第N篇 / 第N节，标题文字可省略。
_HEADING_STYLE_RE = re.compile(
    r'^#\s*第[一二三四五六七八九十百千零〇\d]+\s*(?:章|部|卷|篇|节)(?:\s|$|[（(])')

# merged 页眉残留（lint）。古腾堡中文只认页眉形态，不能把正文里
# “基于古腾堡计划的一份转录文本”这类正常译文当成未清理页眉。
_FRONTMATTER_RESIDUE_RES = [
    ("Gutenberg 英文残留", re.compile(r'The Project Gutenberg eBook')),
    ("Gutenberg 中文残留", re.compile(
        r'(?m)^[ \t]*#?[ \t]*古腾堡计划(?:电子书)?[ \t]*(?:\r?$|\n)')),
    ("版本行残留", re.compile(r'MILLENNIUM FULCRUM|千[禧年]*年支点版')),
    ("标题粘连残留", re.compile(r'ofAlice')),
    ("章节标题缺空格", re.compile(r'CHAPTER\s+[IVXLCDM]+\.(?=[A-Z])')),
]
# 悬空承诺（D9 类，先报不修）
_DANGLING_RE = re.compile(r'[：:]\s*——\s*$')

# 成品文件名（Round 141）：书名提取/清洗。
_BOOK_GENERIC_TITLE_RE = re.compile(
    r'^(?:第[一二三四五六七八九十百千零〇\d]+\s*[部卷篇章节]'
    r'|(?:book|part|chapter|volume|section)\s+[\divxlcdm]+)(?:\s|$|[（(])',
    re.IGNORECASE)
_BOOK_NON_TITLE_RE = re.compile(
    r'^(?:目录|contents|前言|序言|序|后记|附录|书名页|版权页|译者序|译后记)$',
    re.IGNORECASE)
_BOOK_FILENAME_MAX = 80


def sup_run_to_int(run: str) -> int:
    """上标数字串 → 整数（"¹²" → 12）。"""
    return int(''.join(str(_SUPER.index(c) + 1) for c in run))


def _scan_lines(text: str):
    """一次扫描：行分类 + 注释定义 + 引用集合。

    Returns:
        (items, defs, refs)
        items: [('header', None) | ('def', def_dict) | ('body', line)]
        defs:  [{'style': 'sup'|'md'|'num', 'id': str, 'content': str}]
        refs:  set[str]（正文中的 [^id] 与上标引用，统一为字符串 id）
    """
    items = []
    defs = []
    header_seen = False
    for line in text.split('\n'):
        if _FOOTNOTE_HEADER_RE.match(line):
            header_seen = True
            items.append(('header', None))
            continue
        m = _SUP_DEF_RE.match(line)
        if m:
            d = {'style': 'sup', 'id': str(sup_run_to_int(m.group(1))), 'content': m.group(2)}
            defs.append(d)
            items.append(('def', d))
            continue
        m = _MD_DEF_RE.match(line)
        if m:
            d = {'style': 'md', 'id': m.group(1), 'content': m.group(2)}
            defs.append(d)
            items.append(('def', d))
            continue
        if header_seen:
            m = _NUM_DEF_RE.match(line)
            if m and _NUM_DEF_START_RE.match(m.group(2)):
                d = {'style': 'num', 'id': m.group(1), 'content': m.group(2)}
                defs.append(d)
                items.append(('def', d))
                continue
        items.append(('body', line))
    body_text = '\n'.join(p for k, p in items if k == 'body')
    refs = set()
    for mm in _SUP_REF_RE.finditer(body_text):
        refs.add(str(sup_run_to_int(mm.group(0))))
    for mm in _MD_REF_RE.finditer(body_text):
        refs.add(mm.group(1))
    return items, defs, refs


def normalize_final_style(text: str):
    """T5 规范化 pass（幂等）。Returns: (new_text, changes dict)。"""
    changes = {"headers_removed": 0, "sup_defs_converted": 0, "md_defs_kept": 0,
               "orphans_relocated": 0, "cjk_quotes": 0, "straight_quotes": 0}
    items, defs, refs = _scan_lines(text)
    out = []
    relocated = []
    for kind, payload in items:
        if kind == 'header':
            changes["headers_removed"] += 1
            continue
        if kind == 'def':
            d = payload
            if d['style'] == 'num':
                relocated.append(d['content'])
                continue
            if d['id'] in refs:
                out.append("[^" + str(d['id']) + "]: " + d['content'])
                if d['style'] == 'sup':
                    changes["sup_defs_converted"] += 1
                else:
                    changes["md_defs_kept"] += 1
            else:
                relocated.append(d['content'])
            continue
        line = payload
        line = _SUP_REF_RE.sub(lambda m: "[^" + str(sup_run_to_int(m.group(0))) + "]", line)
        out.append(line)
    if relocated:
        changes["orphans_relocated"] = len(relocated)
        while out and out[-1].strip() == '':
            out.pop()
        if out and out[-1].strip() == '---':
            out.pop()
        out.append('')
        for content in relocated:
            out.append('> **译者注：** ' + content)
    t = '\n'.join(out)
    if '「' in t or '」' in t:
        changes["cjk_quotes"] += t.count('「') + t.count('」')
        t = t.replace('「', '“').replace('」', '”')
    if '『' in t or '』' in t:
        changes["cjk_quotes"] += t.count('『') + t.count('』')
        t = t.replace('『', '‘').replace('』', '’')
    if '"' in t:
        changes["straight_quotes"] = t.count('"')
        parts = t.split('"')
        rebuilt = parts[0]
        for k, p in enumerate(parts[1:]):
            rebuilt += ('“' if k % 2 == 0 else '”') + p
        t = rebuilt
    return t, changes


def _find_finals(out_root: Path):
    return sorted(out_root.glob("ch*/*_final.json"))


def finalize_outputs(project_root=None, output_dir=None, apply: bool = False) -> dict:
    """对全部 final.json 执行 normalize（默认 dry-run），写 output/finalize_diff.md。"""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_root = Path(output_dir) if output_dir else root / "output"
    finals = _find_finals(out_root)
    stats = {"files": len(finals), "changed": 0, "headers_removed": 0,
             "sup_defs_converted": 0, "md_defs_kept": 0, "orphans_relocated": 0,
             "cjk_quotes": 0, "straight_quotes": 0}
    details = []
    for fp in finals:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            print(f"  ⚠️ [Finalize] 跳过损坏 JSON: {fp}")
            continue
        text = data.get("text", "") if isinstance(data, dict) else str(data)
        new_text, ch = normalize_final_style(text)
        if new_text == text:
            continue
        stats["changed"] += 1
        for k in ("headers_removed", "sup_defs_converted", "md_defs_kept",
                  "orphans_relocated", "cjk_quotes", "straight_quotes"):
            stats[k] += ch[k]
        details.append((str(fp.relative_to(root)), ch))
        if apply and isinstance(data, dict):
            data["text"] = new_text
            meta = data.get("metadata", {})
            if not isinstance(meta, dict):
                meta = {}
            meta["style_normalized"] = True
            data["metadata"] = meta
            fp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 成书样式规范化报告 (finalize_diff)", ""]
    lines.append(f"- 模式: {'APPLY (已写入)' if apply else 'DRY RUN (仅报告)'}")
    lines.append(f"- 扫描 final.json: {stats['files']} 个；需要变更: {stats['changed']} 个")
    lines.append(f"- 注释标题行清除: {stats['headers_removed']}；上标定义转 [^n]: {stats['sup_defs_converted']}")
    lines.append(f"- 悬空定义转译者注: {stats['orphans_relocated']}；「」引号: {stats['cjk_quotes']}；直引号: {stats['straight_quotes']}")
    lines.append("")
    if details:
        lines.append("## 明细")
        lines.append("")
        for path, ch in details:
            lines.append(f"- `{path}`: " + ", ".join(f"{k}={v}" for k, v in ch.items() if v))
    else:
        lines.append("（无需变更，样式已统一）")
    lines.append("")
    lines.append("---")
    lines.append("*由 finalize 子命令自动生成*")
    lines.append("")
    out_root.mkdir(parents=True, exist_ok=True)
    report_path = out_root / "finalize_diff.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {"stats": stats, "report": str(report_path), "applied": bool(apply)}


def _def_key(content: str) -> str:
    m = re.match(r'^\s*\*\*(.+?)\*\*', content)
    if m:
        return m.group(1).strip()
    m = re.match(r'^\s*[“「](.+?)[”」]', content)
    if m:
        return m.group(1).strip()
    return content.strip()[:12]


def _audit_text(text: str, check_same_key: bool = True) -> dict:
    """单文本 lint 审计（返回 problems 与统计）。"""
    problems = []
    straight = text.count('"')
    if straight:
        problems.append(f"直引号 {straight} 处")
    cjk_q = sum(text.count(c) for c in '「」『』')
    if cjk_q:
        problems.append(f"「」/『』引号 {cjk_q} 处")
    items, defs, refs = _scan_lines(text)
    sup_defs = [d for d in defs if d['style'] == 'sup']
    if sup_defs:
        problems.append(f"上标脚注定义 {len(sup_defs)} 行（未转 [^n]）")
    def_ids = {d['id'] for d in defs}
    orphans = [d for d in defs if d['id'] not in refs]
    if orphans:
        problems.append(f"悬空脚注定义 {len(orphans)} 条: {[d['id'] for d in orphans]}")
    dangling_refs = sorted(refs - def_ids)
    meta = sum(text.count(t) for t in _META_TOKENS)
    if meta:
        problems.append(f"策略元语 {meta} 处")
    if check_same_key:
        keys = {}
        dups = []
        for d in defs:
            k = _def_key(d['content'])
            if k in keys and keys[k] != d['content']:
                dups.append(k)
            keys[k] = d['content']
        if dups:
            problems.append(f"同键重复注释: {dups}")
    return {"problems": problems, "defs": defs, "orphan_count": len(orphans),
            "dangling_refs": dangling_refs, "meta_count": meta}


def lint_texts(items) -> dict:
    """items: [(label, text), ...] → {'ok': bool, 'failures': [...], 'warnings': [...]}"""
    failures = []
    warnings = []
    for label, text in items:
        a = _audit_text(text)
        for p in a["problems"]:
            failures.append(f"{label}: {p}")
        if a["dangling_refs"]:
            warnings.append(f"{label}: 无定义引用 {a['dangling_refs']}")
    return {"ok": not failures, "failures": failures, "warnings": warnings}


def _chapter_dup_notes(entries, cross_chunk_failure: bool = True) -> list:
    """entries: [(label, text)]（同章）。返回重复注 failures/warnings。

    同一 chunk 内重复是真正的生成缺陷，始终 failure。跨 chunk 同词条注释是分块
    翻译的正常产物：merged 存在时 notes-normalize 会按章合并，故只作 warning；
    merged 缺失时没有合并层兜底，仍按 failure 处理。
    """
    failures, warnings = [], []
    seen = {}
    for label, text in entries:
        _items, defs, _refs = _scan_lines(text)
        for d in defs:
            k = _def_key(d['content'])
            if not k:
                continue
            if k in seen:
                prev_label, prev_content = seen[k]
                same_file = prev_label == label
                if prev_content == d['content']:
                    msg = f"重复注（同键同文）: {k} @ {prev_label} / {label}"
                    (failures if (same_file or cross_chunk_failure) else warnings).append(msg)
                else:
                    import difflib as _dl
                    r = _dl.SequenceMatcher(None, prev_content, d['content']).ratio()
                    if r >= 0.8:
                        msg = (f"重复注（同键近似 r={r:.2f}）: {k} @ "
                               f"{prev_label} / {label}")
                        (failures if (same_file or cross_chunk_failure) else warnings).append(msg)
                    else:
                        warnings.append(f"同键不同注: {k} @ {prev_label} / {label}")
            else:
                seen[k] = (label, d['content'])
    return failures, warnings


def _book_style_config() -> dict:
    try:
        from src.config import config as _cfg
        data = _cfg.get("book", {}) if hasattr(_cfg, "get") else {}
        if data:
            return data
    except Exception:
        pass
    try:
        from src.config import get_config as _get_config
        return _get_config().get("book", {}) or {}
    except Exception:
        return {}


def _natural_name_key(path: Path):
    """章节/分块文件名自然排序键（ch2 < ch10）。"""
    return [(0, int(p)) if p.isdigit() else (1, p.lower())
            for p in re.split(r'(\d+)', Path(path).name)]


def _clean_book_title(value) -> str:
    """把标题候选归一为可用的中文书名；不像书名时返回空串。"""
    import unicodedata
    s = unicodedata.normalize('NFC', os.path.expandvars(str(value or ''))).strip()
    if not s:
        return ''
    s = re.sub(r'^\s*#+\s*', '', s)
    s = s.strip().strip('*_`"\'“”‘’「」『』《》 \t')
    s = re.sub(r'[（(]\s*[A-Za-z][^）)]*[）)]', '', s)
    s = re.sub(r'\s+', ' ', s).strip(' .-_—–·:：;；,，')
    if not s or _BOOK_NON_TITLE_RE.match(s) or _BOOK_GENERIC_TITLE_RE.match(s):
        return ''
    if len(s) > _BOOK_FILENAME_MAX:
        return ''
    cjk = re.findall(r'[\u4e00-\u9fff]', s)
    if len(cjk) < 2:
        return ''
    return s


def _safe_book_filename(title: str) -> str:
    """标题 → 跨平台安全文件名主体（不含 .md）；失败返回空串。"""
    import unicodedata
    s = unicodedata.normalize('NFC', str(title or ''))
    s = re.sub(r'[\x00-\x1f\x7f]+', ' ', s)
    s = re.sub(r'[/\\:*?"<>|／＼：＊？＂＜＞｜]+', '', s)
    s = re.sub(r'\.(?:markdown|md)$', '', s.strip(), flags=re.IGNORECASE)
    s = re.sub(r'\s+', ' ', s).strip(' .-_—–·')
    s = s.replace('..', '')
    s = s[:_BOOK_FILENAME_MAX].strip(' .-_—–·')
    return s


def _book_config_for_root(root: Path) -> dict:
    """读取指定项目根的 book 配置；不借用当前仓库配置污染临时项目。"""
    path = Path(root) / 'config.yaml'
    if not path.exists():
        return {}
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
        book = data.get('book') if isinstance(data, dict) else None
        return book if isinstance(book, dict) else {}
    except Exception:
        return {}


def _profile_title_zh(root: Path) -> str:
    path = Path(root) / 'input' / 'book_profile.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return ''
    if not isinstance(data, dict):
        return ''
    wg = data.get('work_guess') if isinstance(data.get('work_guess'), dict) else {}
    for value in (data.get('title_zh'), data.get('book_title_zh'),
                  data.get('book_title'), wg.get('title_zh'), wg.get('title')):
        title = _clean_book_title(value)
        if title:
            return title
    return ''


def _title_from_headings(path: Path, limit_lines: int = 80) -> str:
    """从 Markdown 前若干行 H1 提取中文书名（跳过部/卷/章标题）。"""
    try:
        lines = path.read_text(encoding='utf-8').splitlines()[:limit_lines]
    except OSError:
        return ''
    for line in lines:
        m = re.match(r'^\s*#\s+(.+?)\s*$', line)
        if not m:
            continue
        title = _clean_book_title(m.group(1))
        if title:
            return title
    return ''


def _infer_title_zh(root: Path, out_root: Path) -> str:
    """按 final.json → merged → input 的顺序寻找首个可信中文书名。"""
    dirs = sorted((p for p in out_root.glob('ch*') if p.is_dir()),
                  key=_natural_name_key)[:2]
    for ch_dir in dirs:
        finals = sorted(ch_dir.glob('*_final.json'), key=_natural_name_key)[:3]
        for fp in finals:
            try:
                data = json.loads(fp.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError):
                continue
            text = data.get('text', '') if isinstance(data, dict) else str(data)
            if not text:
                continue
            for line in text.splitlines()[:80]:
                m = re.match(r'^\s*#\s+(.+?)\s*$', line)
                if not m:
                    continue
                title = _clean_book_title(m.group(1))
                if title:
                    return title

    for candidate in (out_root / 'translated_full.md',):
        if candidate.exists():
            title = _title_from_headings(candidate, limit_lines=120)
            if title:
                return title

    inputs = sorted((root / 'input').glob('ch*.md'), key=_natural_name_key)[:3]
    for fp in inputs:
        title = _title_from_headings(fp, limit_lines=30)
        if title:
            return title
    return ''


def book_title_zh(project_root=None, output_dir=None) -> str:
    """解析成书中文题名（config > 剖面 > 首块译文 H1 > merged/input H1）。"""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_root = Path(output_dir) if output_dir else root / 'output'
    book_cfg = _book_config_for_root(root)
    env_values = [
        os.environ.get('SAGATRANS__BOOK__TITLE_ZH'),
        os.environ.get('SAGATRANS_BOOK_TITLE_ZH'),
        os.environ.get('SAGATRANS_BOOK_OUTPUT_NAME'),
    ]
    candidates = env_values + [
        book_cfg.get('title_zh') if isinstance(book_cfg, dict) else None,
        book_cfg.get('book_title_zh') if isinstance(book_cfg, dict) else None,
        book_cfg.get('output_name') if isinstance(book_cfg, dict) else None,
    ]
    for value in candidates:
        title = _clean_book_title(value)
        if title:
            return title
    title = _profile_title_zh(root)
    if title:
        return title
    return _infer_title_zh(root, out_root)


def resolve_book_output_path(project_root=None, output_dir=None,
                             prefer_existing: bool = True) -> Path:
    """成品译稿路径：中文书名.md；无中文题名时兼容旧名 translated_full.md。

    prefer_existing=True 时，若中文名尚未生成而旧名已存在，读命令继续使用旧文件，
    避免升级后首次 lint/notes-normalize 找不到既有成品；merge 写入时传 False。
    """
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_root = Path(output_dir) if output_dir else root / 'output'
    legacy = out_root / 'translated_full.md'
    safe = _safe_book_filename(book_title_zh(root, out_root))
    target = out_root / (safe + '.md') if safe else legacy
    if prefer_existing:
        if target.exists():
            return target
        if legacy.exists():
            return legacy
    return target


def lint_book(project_root=None, output_dir=None, merged_path=None) -> dict:
    """成书级 lint：finals（逐 chunk）+ merged（整书）双跑；写 output/book_lint.md。"""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_root = Path(output_dir) if output_dir else root / "output"
    default_merged = resolve_book_output_path(root, out_root)
    merged = Path(merged_path) if merged_path else default_merged
    failures, warnings = [], []
    stats = {"finals": 0}

    by_chapter = {}
    for fp in _find_finals(out_root):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            failures.append(f"{fp.name}: JSON 解析失败")
            continue
        text = data.get("text", "") if isinstance(data, dict) else str(data)
        label = f"{fp.parent.name}/{fp.name}"
        stats["finals"] += 1
        by_chapter.setdefault(fp.parent.name, []).append((label, text))
        a = _audit_text(text)
        for p in a["problems"]:
            failures.append(f"{label}: {p}")
        if a["dangling_refs"]:
            warnings.append(f"{label}: 无定义引用 {a['dangling_refs']}")
    for ch, entries in sorted(by_chapter.items()):
        df, dw = _chapter_dup_notes(entries, cross_chunk_failure=not merged.exists())
        failures.extend(f"{ch}: {x}" for x in df)
        warnings.extend(f"{ch}: {x}" for x in dw)

    if merged.exists():
        mtext = merged.read_text(encoding="utf-8")
        for name, pat in _FRONTMATTER_RESIDUE_RES:
            n = len(pat.findall(mtext))
            if n:
                failures.append(f"merged: {name} {n} 处")
        style = str((_book_config_for_root(root) or _book_style_config())
                    .get("chapter_titles", "auto"))
        headings = [ln.strip() for ln in mtext.split('\n') if ln.startswith('# ')]
        stats["headings"] = len(headings)
        chapter_ids = [
            p.stem for p in sorted((root / "input").glob("ch*.md"),
                                   key=_natural_name_key)]
        expected_headings = []
        actual_headings = headings[1:]
        if chapter_ids:
            expected_headings = [
                chapter_heading(root, cid, style=style) for cid in chapter_ids]
            # merge 可能写书名 H1，也可能直接从第一章开始；按数量选择
            # 偏移，不能无条件丢掉第一个 H1（否则 ch01 会漏检）。
            if len(headings) == len(expected_headings):
                actual_headings = headings
            elif len(headings) == len(expected_headings) + 1:
                actual_headings = headings[1:]
        if style == "auto" and expected_headings:
            if len(actual_headings) != len(expected_headings):
                failures.append(
                    f"merged: auto 章节标题数不符（期望 {len(expected_headings)}，"
                    f"实际 {len(actual_headings)}）")
            else:
                for got, exp in zip(actual_headings, expected_headings):
                    if got != f"# {exp}":
                        failures.append(
                            f"merged: 章节标题与逐章期望不符: {got[:40]} != # {exp[:40]}")
            fallback_ids = [
                cid for cid, exp in zip(chapter_ids, expected_headings)
                if not _HEADING_STYLE_RE.match(f"# {exp}")]
            if fallback_ids:
                shown = ",".join(fallback_ids[:8])
                more = f" 等 {len(fallback_ids)} 章" if len(fallback_ids) > 8 else ""
                warnings.append(
                    f"merged: auto 命名标题无可靠中译，保留源 H1（{shown}{more}）")
        elif style in ("bilingual", "zh") or style == "auto":
            if expected_headings and len(actual_headings) != len(expected_headings):
                failures.append(
                    f"merged: 章节标题数不符（期望 {len(expected_headings)}，"
                    f"实际 {len(actual_headings)}）")
            for h in actual_headings:
                if not _HEADING_STYLE_RE.match(h):
                    failures.append(f"merged: 章节标题不符合制式({style}): {h[:40]}")
        for h in headings:
            for name, pat in _FRONTMATTER_RESIDUE_RES:
                if pat.search(h):
                    failures.append(f"merged: 标题含残留（{name}）: {h[:40]}")
        dangling = [ln.strip()[:60] for ln in mtext.split('\n') if _DANGLING_RE.search(ln)]
        for d in dangling:
            warnings.append(f"merged: 疑似悬空承诺: {d}")
        # 同键注释按章判定（跨章各留一条是成书体例）；全局只查其它制式问题。
        a = _audit_text(mtext, check_same_key=False)
        for p in a["problems"]:
            failures.append(f"merged: {p}")
        machine_ids = _MACHINE_FN_ID_RE.findall(mtext)
        if machine_ids:
            failures.append(
                f"merged: 机器脚注 id 残留 {len(machine_ids)} 处（应先跑 notes-normalize）")
        for label, body in _split_h1_sections(mtext):
            dups = _chapter_note_dupes(body)
            for d in dups[:5]:
                failures.append(f"merged/{label}: {d}")
            if len(dups) > 5:
                failures.append(f"merged/{label}: 另有 {len(dups) - 5} 组重复注未列出")
    else:
        warnings.append("merged 未生成（{0} 缺失），跳过整书级检查".format(default_merged.name))

    clean = not failures and not warnings
    result = {"ok": not failures, "clean": clean,
              "failures": failures, "warnings": warnings, "stats": stats}
    lines = ["# 成书 lint 报告 (book_lint)", ""]
    if result["ok"]:
        conclusion = ("✅ 全绿" if clean
                      else f"✅ 通过（有 {len(warnings)} 条非阻断警告）")
    else:
        conclusion = "❌ 未通过"
    lines.append(f"- 结论: {conclusion}")
    lines.append(f"- 扫描 final.json: {stats['finals']} 个")
    lines.append("")
    if failures:
        lines.append(f"## 失败项 ({len(failures)})")
        lines.append("")
        for f in failures:
            lines.append(f"- {f}")
        lines.append("")
    if warnings:
        lines.append(f"## 警告项 ({len(warnings)})")
        lines.append("")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")
    lines.append("---")
    lines.append("*由 lint 子命令自动生成*")
    lines.append("")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "book_lint.md").write_text("\n".join(lines), encoding="utf-8")
    return result


_LEADING_TITLE_SEP_RE = re.compile(
    r'^\s*(?:(?:=\s*){3,}|(?:\*\s*){3,}|-{3,})\s*$')


def postprocess_chunk_text(text: str, chapter_id: str, chunk_idx: int) -> str:
    """merge 前处理：剥离页眉/版本行残留 + chunk 内嵌章节标题行。

    EPUB part-opening pages often repeat the part title twice (heading image
    alt text plus the visible title) and add a decorative ``= = = =`` rule.
    The merge layer already writes one canonical H1 via ``chapter_heading``;
    keeping the rest produces a visible duplicate heading block.  A short
    leading line is therefore retained once and dropped on repetition.  The
    block closes at the first real body line, so ordinary prose is untouched.
    """
    try:
        chunk_idx = int(chunk_idx)
    except (TypeError, ValueError):
        chunk_idx = 0
    out = []
    # Only chunk 0 can carry the duplicated chapter/part title block.  Later
    # chunks may legitimately *start* with a section heading (``## 帝国术语``
    # or a glossary ``### 人物``); stripping those silently deleted appendix
    # headings from the merged book (Round 166 regression caught by comparing
    # H2/H3 counts before and after merge).
    leading_heading_block = (chunk_idx == 0)
    leading_titles = set()
    leading_short: list = []
    for line in text.split('\n'):
        s = line.strip()
        if _FRONTMATTER_LINE_RE.match(s):
            continue
        if _CHAPTER_HEAD_RE.match(s):
            continue
        if _PART_HEAD_RE.match(s) and leading_heading_block:
            # 部/卷/篇/节标题：首次出现保留一次，重复块才剥离。EPUB 开篇页
            # 常把同一部标题重复成“# 第一卷 / 第一卷”；如果无条件按
            # _PART_HEAD_RE 剥离，会把正文里的“第一部 山间小屋”也误删。
            candidate = s.lstrip('#').strip()
            if candidate in leading_titles or candidate in leading_short:
                continue
        # chunk 0 常带译者自行补的部/卷副标题（如 "# 沙丘"）。merge 层
        # 已用 chapter_heading() 生成唯一规范 H1；正文开始前的自由 H1
        # 一律剥离，避免成书出现第二个无编号章节标题。正文开始后的行
        # 保持原样，不把合法正文误当作标题块。
        if leading_heading_block:
            if not s:
                out.append(line)
                continue
            if s.startswith('#'):
                m = re.match(r'^(#{1,6})\s+(.+?)\s*$', s)
                if m:
                    level = len(m.group(1))
                    title = m.group(2).strip()
                    if level == 1 or title in leading_titles:
                        leading_titles.add(title)
                        continue
                # A real H2/H3 section heading is content, not a title block.
                leading_heading_block = False
                out.append(line)
                continue
            if _LEADING_TITLE_SEP_RE.match(s):
                continue
            # A bare numbered part heading ("第一卷") is only safe to drop
            # inside chunk 0's title block.  Headings with title text
            # ("第一部 山间小屋") are retained once as ``leading_short``;
            # ordinary body lines are preserved.
            if re.match(
                    r'^第[一二三四五六七八九十百千零〇\d]+\s*[章部卷篇节]\s*$',
                    s):
                continue
            m = re.match(r'^##\s+(.+?)\s*$', s)
            candidate = m.group(1).strip() if m else s
            if candidate in leading_titles or candidate in leading_short:
                continue
            if (len(candidate) <= 30
                    and not re.search(r'[。！？；：，,.!?;:]', candidate)):
                leading_short.append(candidate)
                out.append(line)
                continue
            leading_heading_block = False
        out.append(line)
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(out)).lstrip('\n')


def chapter_heading(project_root, chapter_id: str, style: str = None) -> str:
    """merge 层章节标题。默认 config.book.chapter_titles（auto）。

    auto:      编号章节有中文标题时用双语；命名标题无可靠中文标题时保留原文 H1
    bilingual: "第一章 掉进兔子洞（Down the Rabbit-Hole）"
    zh:        "第一章 掉进兔子洞"
    keep:      input/<ch>.md 原始 H1（清理 Gutenberg 前缀）

    当 EPUB 的多个 Part 各自从 Chapter 1 重新编号时，叶子标题本身必然重复。
    切分器保存的 ``input/chapter_structure.json`` 给出原始父级目录；merge 只在
    标题重复时前置父级（如“第一部 第一章（Chapter 1）”）。旧输入没有结构清单
    时，按章节编号重置点确定性推断分部，保证成书 H1 仍唯一。
    """
    from collections import Counter

    root = Path(project_root)

    requested_style = style
    if requested_style is None:
        cfg = _book_config_for_root(root)
        if not cfg:
            cfg = _book_style_config()
        requested_style = str(cfg.get("chapter_titles", "auto"))

    # The title contract is the authoritative source once produced.  A absent
    # contract keeps backward compatibility for old projects; a stale contract
    # never leaks old titles into a new build.
    try:
        from src.book_surface import heading_from_contract, load_title_contract
        contract = load_title_contract(root)
        if contract:
            contract_heading = heading_from_contract(root, chapter_id, requested_style)
            if contract_heading:
                return contract_heading
            if os.environ.get("SAGATRANS_REQUIRE_BOOK_SURFACE") == "1":
                raise RuntimeError(
                    f"title_contract 过期或缺少章节 {chapter_id}；"
                    "请先运行 title-contract --apply")
    except ImportError:
        pass

    def _base_heading(cid: str) -> str:
        orig = ""
        md = root / "input" / f"{cid}.md"
        if md.exists():
            try:
                lines = md.read_text(encoding="utf-8").split('\n')[:10]
            except (OSError, UnicodeDecodeError):
                lines = []
            for line in lines:
                s = line.strip()
                if s.startswith('# '):
                    orig = s[2:].strip()
                    break
        orig_clean = re.sub(r'^The Project Gutenberg eBook of\s*', '', orig)
        zh = ""
        out_dir = root / "output" / cid
        firsts = sorted(out_dir.glob("*_final.json"))
        if firsts:
            try:
                data = json.loads(firsts[0].read_text(encoding="utf-8"))
                text = data.get("text", "") if isinstance(data, dict) else str(data)
            except Exception:
                text = ""
            for line in text.split('\n')[:20]:
                m = re.match(
                    r'^#{0,6}\s*(第[一二三四五六七八九十百千零〇\d]+\s*'
                    r'[章部卷篇节](?:\s+[^\n]{1,50})?)\s*$',
                    line.strip())
                if m and len(m.group(1)) <= 60:
                    zh = re.sub(r'\[\^[^\]]+\]', '', m.group(1)).strip()
                    zh = zh.rstrip('。．.')
                    break
        effective_style = requested_style
        if effective_style == "auto":
            effective_style = "bilingual" if zh else "keep"
        if effective_style == "keep":
            return orig_clean or cid
        if effective_style == "zh":
            return zh or orig_clean or cid
        orig_short = re.sub(r'^CHAPTER\s+[IVXLCDM]+\.\s*', '', orig_clean)
        if zh and orig_short and orig_short not in zh:
            return f"{zh}（{orig_short}）"
        return zh or orig_short or cid

    ids = sorted(
        (p.stem for p in (root / "input").glob("ch*.md")
         if re.fullmatch(r"ch\d+", p.stem)),
        key=lambda x: int(x[2:]),
    )
    if chapter_id not in ids:
        ids.append(chapter_id)
    base = {cid: _base_heading(cid) for cid in ids}
    current = base.get(chapter_id) or chapter_id
    dup_counts = Counter(base.values())
    if not any(count > 1 for count in dup_counts.values()):
        return current

    structure_paths = {}
    try:
        payload = json.loads(
            (root / "input" / "chapter_structure.json").read_text(encoding="utf-8"))
        raw_paths = payload.get("chapter_paths") if isinstance(payload, dict) else {}
        if isinstance(raw_paths, dict):
            for cid, path in raw_paths.items():
                if isinstance(path, list):
                    vals = [str(v).strip() for v in path if str(v).strip()]
                    if vals:
                        structure_paths[str(cid)] = vals
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
        structure_paths = {}

    cn_digits = {"0": "零", "1": "一", "2": "二", "3": "三", "4": "四",
                 "5": "五", "6": "六", "7": "七", "8": "八", "9": "九",
                 "10": "十", "11": "十一", "12": "十二"}
    en_num = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12,
    }

    def _localize_part(title: str) -> str:
        value = str(title or "").strip()
        m = re.fullmatch(
            r"(Part|Book|Volume)\s+(One|Two|Three|Four|Five|Six|Seven|Eight|"
            r"Nine|Ten|Eleven|Twelve|\d+)", value, re.IGNORECASE)
        if not m:
            return value
        token = m.group(2).lower()
        number = int(token) if token.isdigit() else en_num.get(token)
        if not number:
            return value
        numeral = cn_digits.get(str(number), str(number))
        suffix = "部" if m.group(1).lower() == "part" else "卷"
        return f"第{numeral}{suffix}"

    def _infer_part_indices() -> dict:
        groups = {}
        group = 1
        seen_in_group = set()
        previous_number = None
        for cid in ids:
            title = base.get(cid) or cid
            m = re.search(
                r"第([一二三四五六七八九十百千零〇\d]+)\s*[章部卷篇节]",
                title)
            number = None
            if m:
                token = m.group(1)
                if token.isdigit():
                    number = int(token)
                else:
                    cn_map = {
                        "零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
                        "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
                        "十": 10,
                    }
                    if token in cn_map:
                        number = cn_map[token]
            reset = title in seen_in_group or (
                number is not None and previous_number is not None
                and number <= previous_number)
            if reset and seen_in_group:
                group += 1
                seen_in_group = set()
            groups[cid] = group
            seen_in_group.add(title)
            if number is not None:
                previous_number = number
        return groups

    inferred = _infer_part_indices()
    part_path = structure_paths.get(chapter_id)
    if part_path:
        label = " ".join(_localize_part(p) for p in part_path)
    else:
        idx = inferred.get(chapter_id, 1)
        numeral = cn_digits.get(str(idx), str(idx))
        label = f"第{numeral}部"

    decorated = f"{label} {current}".strip()
    if dup_counts.get(current, 0) > 1:
        decorated_values = Counter()
        for cid in ids:
            if (base.get(cid) or cid) != current:
                continue
            path = structure_paths.get(cid)
            if path:
                lab = " ".join(_localize_part(p) for p in path)
            else:
                idx = inferred.get(cid, 1)
                numeral = cn_digits.get(str(idx), str(idx))
                lab = f"第{numeral}部"
            decorated_values[f"{lab} {base[cid]}"] += 1
        if decorated_values.get(decorated, 0) > 1:
            idx = inferred.get(chapter_id, 1)
            numeral = cn_digits.get(str(idx), str(idx))
            decorated = f"第{numeral}部 {current}"
    return decorated


# ── Round 121 L5: 章级注释统一（去重 / 孤儿改锚 / 顺编号）──────────────
# 交付文本注释载体：md 脚注 [^id] / 编号注 [n]·（n）（含【译注】块内）/
# 悬块 > **译者注：** / 段落式 **词条**：释义 / 标题块 【章末注释】。
# 目标：无重复注、无孤儿注、脚注编号全书唯一且顺序稳定。
_NOTE_TITLE_RE = re.compile(r'^\s*\*{0,2}\s*【([^】]{1,12})】\s*\*{0,2}\s*$')
_NOTE_TITLE_END_RE = re.compile(
    r'^\s*\*{0,2}\s*【(?:章末注释|本章注释|章末注|尾注|文末注)】\s*\*{0,2}\s*$')
_TR_BLOCK_RE = re.compile(r'^\s*>\s*\*\*译者注[:：]\*\*\s*(.*)$')
_BRACKET_DEF_RE = re.compile(r'^\s*[\[［](\d{1,3})[\]］]\s*(\S.*)$')
_PAREN_DEF_RE = re.compile(r'^\s*[（(](\d{1,3})[）)]\s*(\S.*)$')
_BOLD_LEAD_RE = re.compile(r'^\s*\*\*([^*]{1,40})\*\*\s*[：:]\s*\S')
_SEP_LINE_RE = re.compile(r'^\s*-{3,}\s*$')
_MACHINE_FN_ID_RE = re.compile(r'\[\^[^\]]*_c\d+_[^\]]*\]')
_NOTE_LABEL_RE = re.compile(r'^\s*(?:\*+\s*)?(?:译者注|译注|脚注|注释)\s*[:：]?\s*')
_QUOTED_TERM_RE = re.compile(r'[“「『]([^”」』]{2,36})[”」』]')
# 去重比率：通用统计兜底，校准自一本真实书的注释样本
# （重复组 r≈0.31~0.39、对照组 r≤0.21）；换书若观察到误合并/漏合并，
# 用新样本重校准这两个比率即可——非任何作品专属规则。
# 拉丁锚点停用改为章内频率动态派生（Round 130 审计④：不再硬编码任何作品
# 专属词——历史初始样本中每注都含作者/书名词，曾致高频词误合并；
# 现由 _note_anchor_stop() 按章自动识别）。
_NOTE_DUP_RATIO = 0.28
_NOTE_DUP_RATIO_HARD = 0.75


def _note_norm(content: str) -> str:
    """注释内容归一化（去重比较用）：剥 markdown/标签/空白。"""
    t = re.sub(r'[*`>]', '', content)
    t = re.sub(r'^\s*\[\^[^\]]+\]:\s*', '', t)
    t = _NOTE_LABEL_RE.sub('', t)
    return re.sub(r'\s+', '', t)


def _note_key(content: str) -> str:
    """注释主键：粗体词条 / 引号词条 / 归一化前 12 字。"""
    m = re.match(r'^\s*\*\*(.+?)\*\*', content)
    if m:
        return m.group(1).strip()
    m = re.match(r'^\s*[“「『](.+?)[”」』]', content)
    if m:
        return m.group(1).strip()
    return _note_norm(content)[:12]


_NOTE_MERGE_STOP = {
    "这", "那", "它", "他", "她", "本文", "本章", "此处", "这里",
    "上述", "以下", "其中", "因此", "所以", "但是", "不过", "同时", "另外",
}


def _note_merge_key(content: str) -> str:
    """同词条合并键：从注释开头提取术语（不依赖作品先验）。

    覆盖 `**牙鳕**：…`、`“门泰特”：…`、`门泰特指…`、`贝尼·杰瑟里特姐妹会是一…`
    等常见写法；过短/泛指开头返回空串（不参与同键合并）。
    """
    t = _note_norm(content)
    t = re.sub(r'^(?:译者注|译注|脚注|注释)[:：]?', '', t)
    t = re.sub(r'[“”"「」『』]', '', t)
    t = t.strip('“”"「」『』*`> ')
    if not t:
        return ""
    cut = min((m.start() for m in re.finditer(r'[：:，,。；;（(]', t)), default=len(t))
    for marker in ('是指', '指', '即', '是'):
        pos = t.find(marker, 1)
        if pos > 0:
            cut = min(cut, pos)
    key = t[:cut] if cut > 0 else t[:24]
    key = re.sub(r'^[《【\[（(]+|[》】\]）)]+$', '', key)
    key = key.strip(' ·・.-')
    key = re.sub(r'\s+', '', key)
    if len(key) < 2 or key in _NOTE_MERGE_STOP:
        return ""
    return key


def _note_key_parts(key: str) -> list:
    """Split a compound headword into independently meaningful labels."""
    return [part.strip() for part in re.split(
        r'[/／|｜、,，;；:：()（）]+', key)
        if len(part.strip()) >= 2]


def _note_mentions_alias(content: str, term: str) -> bool:
    """Whether ``term`` is introduced as an alias, not merely mentioned.

    A parenthetical gloss (``牙鳕（whiting）``) and the common explanatory
    markers (``指``/``即``/``英文``/``原文``/``缩写`` …) count as evidence.
    A bare co-occurrence in the same sentence does not: an explanation of one
    concept often mentions another concept without defining it as a synonym.
    """
    for match in re.finditer(re.escape(term), content):
        prefix = content[max(0, match.start() - 32):match.start()]
        if re.search(r'[（(]\s*$', prefix):
            return True
        if content[match.end():match.end() + 1] in ('（', '('):
            return True
        if re.search(
                r'(?:指|即|又称|亦称|英文|原文|缩写|全称|称为|是)'
                r'[^。！？；;\n]{0,18}[“「『]?\s*$', prefix):
            return True
    return False


def _note_keys_compatible(a: str, b: str, ka: str, kb: str) -> bool:
    """Whether two headwords may denote the same note entry.

    Exact/nested labels (``CHOAM`` / ``CHOAM公司``) are compatible.  A
    cross-label merge also needs mutual evidence and a bilingual anchor: a
    label (or one of its slash-separated parts) from each definition must occur
    in the other definition, and at least one of those labels must contain a
    Latin-script token on exactly one side.  This keeps ``牙鳕`` and
    ``whiting`` together while refusing to collapse two distinct Chinese
    concepts that merely explain one another (for example
    ``贝尼·杰瑟里特姐妹会`` and ``尊母``).  The conditions are intentionally
    conservative: a missed synonym merge leaves two readable notes, while a
    false merge corrupts every reference in the chapter.
    """
    if ka == kb:
        return True
    if not ka or not kb:
        return True
    if ka in kb or kb in ka:
        return True
    a_parts = _note_key_parts(ka)
    b_parts = _note_key_parts(kb)
    mutual_alias = (
        any(_note_mentions_alias(b, part) for part in a_parts)
        and any(_note_mentions_alias(a, part) for part in b_parts)
    )
    if not mutual_alias:
        return False
    a_latin = any(re.search(r'[A-Za-z]', part) for part in a_parts)
    b_latin = any(re.search(r'[A-Za-z]', part) for part in b_parts)
    return a_latin != b_latin


def _note_anchor_stop(contents) -> set:
    """章内频率派生的停用锚点（纯统计，零作品先验，Round 130 审计④）。

    在 ≥60%（且 ≥2 条）注释中都出现的拉丁词（≥4 字母）不构成"两注同源"
    的证据——某词若高频遍布全章注释（典型：作者名/书名/时代词），它对区分
    不同注释没有信息量。初始样本中 Carroll 类词即由此机制自然覆盖，不再
    硬编码任何作品专属停用表。
    """
    import math
    from collections import Counter
    texts = [str(c) for c in contents if c]
    n = len(texts)
    if n < 2:
        return set()
    cnt: Counter = Counter()
    for c in texts:
        cnt.update({w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]{3,}", c)})
    threshold = max(2, math.ceil(n * 0.6))
    return {w for w, k in cnt.items() if k >= threshold}


def _note_is_dup(a: str, b: str, stop=frozenset()) -> bool:
    """内容级重复判定（保守，校准值见上方注释）。

    stop: 章内频率派生的停用锚点（_note_anchor_stop()）；生产调用方须显式传入，
    缺省空集 = 不做停用（仅供单测/直调）。
    """
    import difflib
    na, nb = _note_norm(a), _note_norm(b)
    if not na or not nb or min(len(na), len(nb)) < 30:
        return False
    r = difflib.SequenceMatcher(None, na, nb).ratio()
    if r >= _NOTE_DUP_RATIO_HARD:
        return True
    if r < _NOTE_DUP_RATIO:
        return False
    la = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]{3,}", a)} - stop
    lb = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]{3,}", b)} - stop
    if la & lb:
        return True
    ca, cb = set(), set()
    for run in re.findall(r'[\u4e00-\u9fff]{3,}', na):
        ca.update(run[i:i + 4] for i in range(len(run) - 3))
    for run in re.findall(r'[\u4e00-\u9fff]{3,}', nb):
        cb.update(run[i:i + 4] for i in range(len(run) - 3))
    return len(ca & cb) >= 4


def _note_terms(content: str) -> list:
    """孤儿注改锚候选词（长词优先，只从词条头部提取）。"""
    cands = []
    m = re.match(r'^\s*\*\*([^*]{1,40})\*\*', content)
    if m:
        cands.append(m.group(1))
    for m in _QUOTED_TERM_RE.finditer(content):
        cands.append(m.group(1))
    m = re.match(r'^\s*([^：:]{2,24})[：:]', content)
    if m:
        cands.append(m.group(1))
    seen, out = set(), []
    for t in cands:
        t = re.sub(r'^\s*\[[^\]]*\]\s*', '', t).strip(' *“”"「」『』\u3000')
        pieces = [t, t.split('（')[0], t.split('(')[0]]
        pieces += re.findall(r'[\u4e00-\u9fff]{2,}', t)
        pieces += re.findall(r"[A-Za-z][A-Za-z'-]{3,}", t)
        for p in pieces:
            p = p.strip(' *“”"「」『』：「:」（()）')
            if len(p) >= 2 and p not in seen:
                seen.add(p)
                out.append(p)
    out.sort(key=len, reverse=True)
    return out


def _note_candidates(text: str):
    """注释单元扫描。→ (blocks, units)；blocks 含字符偏移，units 含 kind/id/content。"""
    raw_blocks = [{'start': m.start(), 'end': m.end(), 'seg': m.group(0)}
                  for m in re.finditer(r'(?m)(?:^[ \t]*\S.*(?:\n|$))+', text)]
    blocks = []
    for _b in raw_blocks:
        _ls = _b['seg'].split('\n')
        _body_ls = [l for l in _ls if l.strip()]
        if (len(_body_ls) > 1
                and sum(1 for l in _body_ls if _MD_DEF_RE.match(l)) > 1):
            # 章末脚注定义常被连续堆叠（无空行）。每行 [^n]: 必须独立成单元，
            # 否则整段会被当成一条 md 注释，同键去重/重编号全部失效。
            _pos = _b['start']
            for _l in _ls:
                if _l.strip():
                    blocks.append({'start': _pos, 'end': _pos + len(_l), 'seg': _l})
                _pos += len(_l) + 1
        elif (len(_body_ls) > 1
                and all(_TR_BLOCK_RE.match(l) for l in _body_ls)):
            _pos = _b['start']
            for _l in _ls:
                if _l.strip():
                    blocks.append({'start': _pos, 'end': _pos + len(_l), 'seg': _l})
                _pos += len(_l) + 1
        else:
            blocks.append(_b)
    units = []
    prev = None
    for bi, b in enumerate(blocks):
        seg = b['seg']
        first = seg.split('\n', 1)[0]
        m_md = _MD_DEF_RE.match(first)
        m_tr = _TR_BLOCK_RE.match(first)
        m_title = _NOTE_TITLE_RE.match(first)
        m_br = _BRACKET_DEF_RE.match(first)
        m_pa = _PAREN_DEF_RE.match(first)
        if m_md:
            u = {'kind': 'md', 'id': m_md.group(1), 'content': m_md.group(2), 'block': bi}
        elif m_tr:
            rest = [re.sub(r'^\s*>\s?', '', l) for l in seg.split('\n')[1:]]
            u = {'kind': 'tr', 'id': None,
                 'content': ' '.join([m_tr.group(1)] + rest).strip(), 'block': bi}
        elif m_title and len(seg.rstrip('\n').split('\n')) == 1:
            u = {'kind': 'title', 'id': None, 'content': m_title.group(1), 'block': bi,
                 'title_end': bool(_NOTE_TITLE_END_RE.match(first))}
        elif (m_br or m_pa) and prev in ('sep', 'num', 'title'):
            g = m_br or m_pa
            u = {'kind': 'num', 'id': g.group(1), 'content': g.group(2), 'block': bi}
        elif _SEP_LINE_RE.match(first):
            u = {'kind': 'sep', 'id': None, 'content': '', 'block': bi}
        elif (_BOLD_LEAD_RE.match(first) and len(seg.strip()) <= 800):
            u = {'kind': 'para', 'id': None, 'content': seg.strip(), 'block': bi}
        else:
            u = {'kind': 'body', 'id': None, 'content': seg, 'block': bi}
        units.append(u)
        prev = u['kind']
    return blocks, units


def _group_title_units(units) -> None:
    """标题块打组：title 及紧随其后的连续 num 单元。"""
    i, n = 0, len(units)
    while i < n:
        if units[i]['kind'] == 'title':
            j = i + 1
            while j < n and units[j]['kind'] == 'num':
                j += 1
            if j - i > 1:
                for k in range(i, j):
                    units[k]['group'] = i
            i = j
        else:
            i += 1


def _split_h1_sections(text: str):
    """按 H1 切章 → [(章标题, 正文)]（前置段标题为 '(前置)'）。"""
    parts = re.split(r'(?m)^(# .*)$', text)
    out = [('(前置)', parts[0])]
    for k in range(1, len(parts), 2):
        out.append((parts[k].strip(), parts[k + 1] if k + 1 < len(parts) else ''))
    return out


def _normalize_chapter_notes_once(text: str, start_num: int = 1):
    """单轮章级注释统一：去重 → 孤儿改锚/章末归位 → 顺序重编号。

    孤儿归位可能把 md 定义改写成译者注，从而形成新的重复组；调用方
    不应假设单轮即可达到固定点。公开入口 normalize_chapter_notes()
    负责有限轮稳定化。
    """
    blocks, units = _note_candidates(text)
    _group_title_units(units)
    changes = {"merged_dups": 0, "same_key_merges": 0,
               "dangling_refs_removed": 0, "orphans_attached": 0, "md_relocated": 0,
               "num_relocated": 0, "title_blocks_moved": 0, "renumbered": 0,
               "title_shells_dropped": 0,
               "machine_ids": len(_MACHINE_FN_ID_RE.findall(text))}

    # 1) 去重（标题块/分隔行/正文豁免）
    cand = [u for u in units if u['kind'] in ('md', 'num', 'tr', 'para')
            and 'group' not in u]
    parent = list(range(len(cand)))

    def _root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Each cluster carries every explicit headword seen inside it.  A union is
    # legal only when *all* cross-cluster headword pairs are compatible; thus a
    # bridge note cannot gradually collapse A--B--C when A and C are distinct.
    # Empty keys contribute no identity evidence and therefore cannot make a
    # conflict disappear.
    cluster_keys = {}
    for i, u in enumerate(cand):
        key = _note_merge_key(u['content'])
        cluster_keys[i] = ({key: u['content']} if key else {})

    def _clusters_compatible(ri, rj):
        for key_i, content_i in cluster_keys.get(ri, {}).items():
            for key_j, content_j in cluster_keys.get(rj, {}).items():
                if not _note_keys_compatible(
                        content_i, content_j, key_i, key_j):
                    return False
        return True

    def _union(ri, rj):
        if ri == rj or not _clusters_compatible(ri, rj):
            return False
        parent[rj] = ri
        merged = dict(cluster_keys.get(ri, {}))
        merged.update(cluster_keys.get(rj, {}))
        cluster_keys[ri] = merged
        cluster_keys.pop(rj, None)
        return True

    def _force_union(ri, rj):
        # A shared explicit headword is stronger evidence than the narrower
        # merge-key bridge check below.  Without this, three paraphrases such
        # as ``“穆阿迪布”…`` can be pairwise duplicates while the middle pair
        # prevents any transitive merge, leaving lint failures after
        # notes-normalize.
        if ri == rj:
            return False
        parent[rj] = ri
        merged = dict(cluster_keys.get(ri, {}))
        merged.update(cluster_keys.get(rj, {}))
        cluster_keys[ri] = merged
        cluster_keys.pop(rj, None)
        return True

    # 1a) 同词条合并：同一章内同一术语的多种注释写法只保留一条。
    # 分块翻译会在不同 chunk 各自加注；merge 后再按章归并，避免成书出现
    # "门泰特 ×17" 这类重复条目。跨章各留一条，保持章内自包含。
    key_groups = {}
    for i, u in enumerate(cand):
        k = _note_merge_key(u['content'])
        if k:
            key_groups.setdefault(k, []).append(i)
    for members in key_groups.values():
        if len(members) < 2:
            continue
        base = _root(members[0])
        for mi in members[1:]:
            ri = _root(mi)
            if _union(_root(base), ri):
                base = _root(base)
                changes["same_key_merges"] += 1

    _stop = _note_anchor_stop([c['content'] for c in cand])
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            # Different explicit headwords are distinct entries even when their
            # definitions share context (for example, a note about a person and
            # a note about the order she belongs to).  Content-level matching is
            # still allowed across a prose/tr note and an md definition, where
            # the same explanation may have been emitted in two carriers.
            ki = _note_merge_key(cand[i]['content'])
            kj = _note_merge_key(cand[j]['content'])
            same_headword = (
                _note_key(cand[i]['content'])
                and _note_key(cand[i]['content']) == _note_key(cand[j]['content'])
            )
            if not _note_keys_compatible(
                    cand[i]['content'], cand[j]['content'], ki, kj):
                if not same_headword:
                    continue
            if _note_is_dup(cand[i]['content'], cand[j]['content'], stop=_stop):
                ri, rj = _root(i), _root(j)
                if same_headword:
                    _force_union(ri, rj)
                else:
                    _union(ri, rj)
    clusters = {}
    for i in range(len(cand)):
        clusters.setdefault(_root(i), []).append(i)
    dropped = set()
    remap = {}

    def _rank(u):
        score = 2 if u['kind'] == 'md' else (1 if u['kind'] == 'num' else 0)
        return (score, len(_note_norm(u['content'])))

    for members in clusters.values():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda i: _rank(cand[i]), reverse=True)
        surv = cand[members[0]]
        for mi in members[1:]:
            u = cand[mi]
            dropped.add(u['block'])
            changes["merged_dups"] += 1
            if (u['kind'] == 'md' and surv['kind'] == 'md'
                    and u['id'] != surv['id']):
                remap[u['id']] = surv['id']

    # 2) 保留区（去重删除块置空以稳定偏移）内统计引用
    kept = text
    for bi in dropped:
        b = blocks[bi]
        kept = kept[:b['start']] + (' ' * (b['end'] - b['start'])) + kept[b['end']:]
    body_spans = [(u['block'], blocks[u['block']]) for u in units
                  if u['kind'] == 'body' and u['block'] not in dropped]

    def _count_refs(uid, md=True):
        pat = (re.compile(r'\[\^' + re.escape(uid) + r'\](?!:)') if md
               else re.compile(r'[\[［]' + re.escape(uid) + r'[\]］](?!\s*[:：])'))
        cnt, pos = 0, None
        for bi, b in body_spans:
            seg = kept[b['start']:b['end']]
            for m in pat.finditer(seg):
                cnt += 1
                if pos is None:
                    pos = b['start'] + m.start()
        return cnt, pos

    ref_info = {}
    for u in cand:
        if u['kind'] in ('md', 'num') and u['block'] not in dropped:
            ref_info[u['block']] = _count_refs(u['id'], md=(u['kind'] == 'md'))
    for old, new in remap.items():
        for u in cand:
            if u['kind'] == 'md' and u['id'] == new and u['block'] in ref_info:
                c, p = _count_refs(old, md=True)
                cc, pp = ref_info[u['block']]
                ref_info[u['block']] = (cc + c, pp if pp is not None else p)
                break

    # 3) 孤儿处理：改锚（正文词条）或章末归位
    seg_override = {}
    md_fail, num_fail = [], []

    def _block_text(bi):
        return seg_override.get(bi, blocks[bi]['seg'])

    # 编号注列表内交叉引用：同一连续列表内 {编号 → 临时 uid}
    run_map = {}
    runs, cur_run = [], []
    for u in units:
        if u['kind'] == 'num' and 'group' not in u:
            cur_run.append(u)
        else:
            if len(cur_run) > 1:
                runs.append(cur_run)
            cur_run = []
    if len(cur_run) > 1:
        runs.append(cur_run)
    for run in runs:
        m = {}
        for u in run:
            m[str(int(u['id']))] = ('n{0}'.format(u['block'])
                                    if u['kind'] == 'num' else u['id'])
        run_map[id(run)] = m
    uid_run = {}
    for run in runs:
        for u in run:
            uid_run[u['block']] = run_map[id(run)]

    def _rewrite_cross(content, block):
        m = uid_run.get(block)
        if not m:
            return content
        return re.sub(r'\[(\d+)\](?![\]:])',
                      lambda mm: '[^' + m.get(mm.group(1), mm.group(1)) + ']'
                      if mm.group(1) in m else mm.group(0), content)

    for u in cand:
        if u['kind'] not in ('md', 'num', 'tr') or u['block'] in dropped:
            continue
        cnt, _p = ref_info.get(u['block'], (0, None))
        if u['kind'] == 'tr':
            cnt = 0
        if cnt:
            continue
        hit = None
        for term in _note_terms(u['content']):
            for bi, b in body_spans:
                seg = kept[b['start']:b['end']]
                if term in seg:
                    hit = bi
                    break
            if hit is not None:
                break
        uid = u['id'] if u['kind'] == 'md' else 'n{0}'.format(u['block'])
        if hit is not None:
            cur = _block_text(hit)
            cur = cur.rstrip('\n')
            nl = '\n' if blocks[hit]['seg'].endswith('\n') else ''
            seg_override[hit] = cur + '[^' + uid + ']' + nl
            if u['kind'] in ('num', 'tr'):
                seg_override[u['block']] = '[^{0}]: {1}\n'.format(
                    uid, _rewrite_cross(u['content'], u['block']))
            changes["orphans_attached"] += 1
        elif u['kind'] == 'tr':
            continue
        else:
            dropped.add(u['block'])
            if u['kind'] == 'md':
                md_fail.append(u['content'])
                changes["md_relocated"] += 1
            else:
                num_fail.append('[{0}] {1}'.format(
                    u['id'], _rewrite_cross(u['content'], u['block'])))
                changes["num_relocated"] += 1

    # 3b) 章末注释块条目：尽力改锚（编辑器要求"有注无引"→角标；失败者留在块内）
    for tu in units:
        if not (tu['kind'] == 'title' and tu.get('title_end') and 'group' in tu):
            continue
        members = [u for u in units
                   if u.get('group') == tu['group'] and u['kind'] == 'num']
        attached = 0
        for u in members:
            terms = _note_terms(u['content'])
            extra = []
            for _run in re.findall(r'[\u4e00-\u9fff]{4,}', u['content']):
                if _run not in extra:
                    extra.append(_run)
                for _i in range(len(_run) - 3):
                    _w = _run[_i:_i + 4]
                    if _w not in extra:
                        extra.append(_w)
            extra = [r for r in extra if r not in terms]
            terms = terms + extra
            terms.sort(key=len, reverse=True)
            hit = None
            for term in terms:
                if len(term) < 4 and term not in _note_terms(u['content']):
                    continue
                for bi, b in body_spans:
                    seg = kept[b['start']:b['end']]
                    if term in seg:
                        hit = bi
                        break
                if hit is not None:
                    break
            if hit is None:
                continue
            uid = 'n{0}'.format(u['block'])
            cur = _block_text(hit).rstrip('\n')
            nl = '\n' if blocks[hit]['seg'].endswith('\n') else ''
            seg_override[hit] = cur + '[^' + uid + ']' + nl
            seg_override[u['block']] = '[^{0}]: {1}\n'.format(uid, u['content'])
            attached += 1
            changes["orphans_attached"] += 1
        if members and attached == len(members):
            dropped.add(tu['block'])

    # 3c) 空壳注释标题（无任何条目的【注释】块）：删除
    # 仅限"【注释】"制式（结构化编号注的标准标题）；【译注】等可承载
    # 纯段落说明文字，标题存在即合理，不做清理.
    _shell_re = re.compile(r'^\s*\*{0,2}\s*【注释】\s*\*{0,2}\s*$')
    for u in units:
        if u['kind'] != 'title' or 'group' in u or u['block'] in dropped:
            continue
        if _shell_re.match(blocks[u['block']]['seg'].split('\n', 1)[0]):
            dropped.add(u['block'])
            changes["title_shells_dropped"] += 1

    # 4) 章末标题块归位（【章末注释】等；已在章末者不动）
    end_blocks = []
    for u in units:
        if u['kind'] != 'title' or not u.get('title_end') or 'group' not in u:
            continue
        if u['block'] in dropped:
            continue
        grp = [x for x in units if x.get('group') == u['group']]
        last = max(x['block'] for x in grp)
        if not any(x['kind'] == 'body' and x['block'] > last for x in units):
            continue
        movers = [x for x in grp
                  if x['block'] not in dropped and x['block'] not in seg_override]
        movers.sort(key=lambda x: x['block'])
        for x in movers:
            dropped.add(x['block'])
            end_blocks.append(blocks[x['block']]['seg'].rstrip('\n'))
        if movers:
            changes["title_blocks_moved"] += 1

    # 5) 组装
    out_parts, cur = [], 0
    for bi, b in enumerate(blocks):
        out_parts.append(text[cur:b['start']])
        if bi in dropped:
            seg = ''
        elif bi in seg_override:
            seg = seg_override[bi]
        else:
            seg = b['seg']
        out_parts.append(seg)
        cur = b['end']
    out_parts.append(text[cur:])
    assembled = ''.join(out_parts)
    tail = []
    if end_blocks:
        tail.append('---\n\n' + '\n\n'.join(end_blocks))
    if num_fail:
        tail.append('---\n\n**【译注】**\n\n' + '\n\n'.join(num_fail))
    if md_fail:
        tail.append('---\n\n' + '\n\n'.join('> **译者注：** ' + c for c in md_fail))
    if tail:
        assembled = assembled.rstrip('\n') + '\n\n' + '\n\n'.join(tail) + '\n'

    # 6) 顺序重编号（全书连续；被去重旧 id 的引用先并入幸存者）
    if remap:
        assembled = re.sub(
            r'\[\^([^\]]+)\](?!:)',
            lambda m: '[^' + remap.get(m.group(1), m.group(1)) + ']', assembled)
    order = []
    for m in re.finditer(r'\[\^([^\]]+)\](?!:)', assembled):
        if m.group(1) not in order:
            order.append(m.group(1))
    for m in re.finditer(r'\[\^([^\]]+)\]:', assembled):
        if m.group(1) not in order:
            order.append(m.group(1))
    mapping = {old: str(start_num + i) for i, old in enumerate(order)}

    def _sub_ref(m):
        return '[^' + mapping.get(m.group(1), m.group(1)) + ']'

    assembled = re.sub(r'\[\^([^\]]+)\](?!:)', _sub_ref, assembled)
    assembled = re.sub(r'\[\^([^\]]+)\]:',
                       lambda m: '[^' + mapping.get(m.group(1), m.group(1)) + ']:',
                       assembled)
    changes["renumbered"] = len(order)

    # 6.5) 脚注定义章末集中（raw md 可读性；编辑器多次建议"集中至章末"）
    def_lines = {}
    kept_lines = []
    for line in assembled.split('\n'):
        m = re.match(r'^\[\^(\d+)\]:\s(.*)$', line)
        if m:
            def_lines[int(m.group(1))] = line
        else:
            kept_lines.append(line)
    if def_lines:
        while kept_lines and kept_lines[-1].strip() == '':
            kept_lines.pop()
        if kept_lines and kept_lines[-1].strip() == '---':
            kept_lines.pop()
        while kept_lines and kept_lines[-1].strip() == '':
            kept_lines.pop()
        assembled = ('\n'.join(kept_lines).rstrip('\n') + '\n\n---\n\n'
                     + '\n'.join(def_lines[k] for k in sorted(def_lines)) + '\n')

    # 6.6) 悬空引用清理：引用存在但定义已被合并/搬走 → 去掉断链标记。
    # 不静默保留坏链接；数量写进报告，便于回溯是哪一步产生的。
    def_ids = set(re.findall(r'^\[\^([^\]]+)\]:', assembled, re.M))
    ref_ids = {m.group(1) for m in re.finditer(r'\[\^([^\]]+)\](?!:)', assembled)}
    dangling = sorted(ref_ids - def_ids)
    if dangling:
        for uid in dangling:
            assembled = re.sub(r'\[\^' + re.escape(uid) + r'\](?!:)', '', assembled)
        changes["dangling_refs_removed"] = len(dangling)

    # 6.7) 孤儿定义（有定义无引用）→ 章末译者注；复用 finalize 的同一判定。
    assembled, _style_changes = normalize_final_style(assembled)
    if _style_changes.get("orphans_relocated"):
        changes["md_relocated"] += _style_changes["orphans_relocated"]
    return assembled, changes, start_num + len(order)


def normalize_chapter_notes(text: str, start_num: int = 1):
    """章级注释统一至固定点（最多 3 轮实际变更），保证重复执行幂等。

    Returns: (new_text, changes: dict, next_num: int)
    """
    current = text
    totals = None
    next_num = start_num
    for pass_idx in range(3):
        new_text, changes, next_num = _normalize_chapter_notes_once(current, start_num)
        if new_text == current:
            if pass_idx == 0:
                return new_text, changes, next_num
            return new_text, totals or changes, next_num
        if totals is None:
            totals = {k: int(v) for k, v in changes.items()}
        else:
            for key, value in changes.items():
                totals[key] = totals.get(key, 0) + int(value)
        current = new_text
    return current, totals or {}, next_num


def normalize_notes_document(text: str):
    """全书：按 H1 切章逐章统一（编号全书连续）。→ (new_text, report)"""
    parts = re.split(r'(?m)^(# .*)$', text)
    agg = {"merged_dups": 0, "same_key_merges": 0, "dangling_refs_removed": 0,
           "orphans_attached": 0, "md_relocated": 0,
           "num_relocated": 0, "title_blocks_moved": 0, "renumbered": 0,
           "title_shells_dropped": 0,
           "machine_ids": 0}
    details = []
    counter = 1
    pre_new, ch0, counter = normalize_chapter_notes(parts[0], counter)
    for key in agg:
        agg[key] += ch0.get(key, 0)
    if any(ch0.values()):
        details.append(('(前置)', ch0))
    out_txt = [pre_new]
    for k in range(1, len(parts), 2):
        head = parts[k]
        body = parts[k + 1] if k + 1 < len(parts) else ''
        body_new, ch, counter = normalize_chapter_notes(body, counter)
        for key in agg:
            agg[key] += ch.get(key, 0)
        if any(ch.values()):
            details.append((head.strip(), ch))
        out_txt.append(head)
        out_txt.append(body_new)
    report = {"stats": agg, "chapters": details, "next_num": counter}
    return ''.join(out_txt), report


def notes_normalize_outputs(project_root=None, output_dir=None, apply: bool = False) -> dict:
    """对成品译稿执行章级注释统一；默认 dry-run，写 output/note_policy_diff.md。"""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_root = Path(output_dir) if output_dir else root / "output"
    merged = resolve_book_output_path(root, out_root)
    stats = {"files": 0, "changed": 0, "merged_dups": 0, "same_key_merges": 0,
             "dangling_refs_removed": 0, "orphans_attached": 0,
             "md_relocated": 0, "num_relocated": 0, "title_blocks_moved": 0,
             "renumbered": 0, "title_shells_dropped": 0, "machine_ids": 0}
    details = []
    if merged.exists():
        stats["files"] = 1
        text = merged.read_text(encoding="utf-8")
        new_text, rep = normalize_notes_document(text)
        if new_text != text:
            stats["changed"] = 1
            for key in ("merged_dups", "same_key_merges", "dangling_refs_removed",
                        "orphans_attached", "md_relocated",
                        "num_relocated", "title_blocks_moved", "renumbered",
                        "title_shells_dropped", "machine_ids"):
                stats[key] = rep["stats"].get(key, 0)
            details = rep["chapters"]
            if apply:
                merged.write_text(new_text, encoding="utf-8")
    lines = ["# 章级注释统一报告 (note_policy_diff)", "",
             "- 模式: {0}".format('APPLY (已写入)' if apply else 'DRY RUN (仅报告)'),
             "- 处理 file: {0} 个；需要变更: {1} 个".format(stats['files'], stats['changed']),
             "- 去重合并: {0}（同词条 {1}）；孤儿改锚: {2}；md 转译者注: {3}；"
             "编号注转译注块: {4}；悬空引用清理: {5}".format(
                 stats['merged_dups'], stats['same_key_merges'],
                 stats['orphans_attached'],
                 stats['md_relocated'], stats['num_relocated'],
                 stats['dangling_refs_removed']),
             "- 标题块搬移: {0}；空壳标题清理: {1}；顺编号: {2}；机器 id 清除: {3}".format(
                 stats['title_blocks_moved'], stats['title_shells_dropped'],
                 stats['renumbered'], stats['machine_ids']),
             ""]
    if details:
        lines.append("## 明细")
        lines.append("")
        for label, ch in details:
            lines.append("- `{0}`: {1}".format(
                label, ", ".join("{0}={1}".format(k, v) for k, v in ch.items() if v)))
    else:
        lines.append("（无需变更）")
    lines += ["", "---", "*由 notes-normalize 子命令自动生成*", ""]
    out_root.mkdir(parents=True, exist_ok=True)
    report_path = out_root / "note_policy_diff.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {"stats": stats, "report": str(report_path), "applied": bool(apply)}


def _chapter_note_dupes(text: str) -> list:
    """章切片的注释重复检测（供 lint；与 normalize 同判据）。"""
    _blocks, units = _note_candidates(text)
    _group_title_units(units)
    cand = [u for u in units if u['kind'] in ('md', 'num', 'tr', 'para')
            and 'group' not in u]
    out = []
    _stop = _note_anchor_stop([c['content'] for c in cand])
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            ki = _note_merge_key(cand[i]['content'])
            kj = _note_merge_key(cand[j]['content'])
            if ki and ki == kj:
                out.append("同键重复注: {0} ~ {1}".format(
                    ki[:18], kj[:18]))
            elif (_note_keys_compatible(
                    cand[i]['content'], cand[j]['content'], ki, kj)
                  and _note_is_dup(
                      cand[i]['content'], cand[j]['content'], stop=_stop)):
                out.append("重复注: {0} ~ {1}".format(
                    _note_key(cand[i]['content'])[:18],
                    _note_key(cand[j]['content'])[:18]))
    return out
