#!/usr/bin/env python3
"""
SagaTrans 整合脚本自动构建器

功能：
  从散装模块（src/）按 Section 顺序拼装，生成 src/translator_agent.py
  （即单文件评审快照）。

用法：
  python scripts/build_integrated.py            # 生成到 src/translator_agent.py
  python scripts/build_integrated.py --check    # 只检查是否一致，不写入
  python scripts/build_integrated.py --output   # 输出到 stdout 而非文件

设计目标：
  - 散装 = 事实源，所有业务逻辑先改散装
  - 整合 = 评审快照，每次优化后跑此脚本重新生成
  - 保证两者字节级一致（去除 docstring/Section header 后）

拼装顺序（与原整合脚本 Section 一一对应）：
  文件头              imports + _config 适配 + robust_json_loads
  Section 1            枚举（TaskState, DecisionLevel）→ 分散到 core/scheduler.py + core/decision_engine.py
  Section 2            LLM 适配层（utils/llm_adapter.py）
  Section 3            Scheduler（core/scheduler.py）
  Section 4            Decision Engine（core/decision_engine.py）
  Section 5            SmartChunker（utils/chunker.py）
  Section 6            Agents（4 个 agents/*.py）
  Section 7            Pipeline（pipeline.py）
  Section 8            测试工具（test_golden_set.py + test_memory_pressure.py）
  Section 9            辅助入口（main.py: init_project, debug_db）
  Section 10           统一入口（main.py: print_banner, main）
  Section 11           输入格式适配器（splitters.py）
  Section 11.5         一致性校正（consistency.py）
  Section 12           统一入口点（main.py: detect_input_format, split_input_to_chapters）
"""
from __future__ import annotations

import argparse
import ast
import builtins
import os
import re
import symtable
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SRC = PROJECT / "src"
OUTPUT = SRC / "translator_agent.py"


# ========================================
# 头部：imports + _config 适配 + robust_json_loads
# ========================================
HEADER = '''#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║        SagaTrans — AI 文学语义编译系统 (单体聚合版)           ║
║                                                                ║
║  此文件由 src/ 下所有模块拼接生成；构建器拒绝同名不同实现。        ║
║  用途：供会话式 AI 或外部审计者读取的全量快照；独立运行仍需 src/、 ║
║  config.yaml 与依赖（不接受静默 builtin-mock 降级）。                ║
║                                                                ║
║  生成方式：python scripts/build_integrated.py                  ║
║  事实源：  src/ 下散装模块（不含本生成文件）                      ║
╚══════════════════════════════════════════════════════════════════╝

目录：
  Section 1 — 枚举与类型定义        (TaskState, DecisionLevel)
  Section 2 — LLM 适配层            (LLMAdapter, MockLLMAdapter, OpenAICompatibleAdapter, get_llm_client)
  Section 3 — Scheduler 任务调度器   (TaskScheduler)
  Section 4 — Decision Engine 决策引擎 (DecisionEngine)
  Section 5 — SmartChunker 文本切分器 (SmartChunker)
  Section 6 — Agents                (ReferenceAgent, LiteraryRewriterAgent, CriticAgent, JudgeAgent)
  Section 7 — Pipeline 主流程        (TranslationPipeline)
  Section 8 — 测试工具               (GoldenSetEvaluator, MemoryPressureTests)
  Section 9 — 辅助入口               (init_project, debug_db)
  Section 10 — __main__ 统一入口
  Section 11 — 输入格式适配器         (EpubSplitter, TextSplitter, MdSplitter)
  Section 11.5 — 译后命名一致性校正   (run_consistency_check, 子命令 consistency)
  Section 11.6 — typesafe-ai judges   (多原子原语 + verdict 合成 + 三级 fallback)
  Section 12 — 统一入口点            (split_input_to_chapters, 暴露 CLI 参数)
  Section 13 — 镜像补全区            (book_lint / verse / 拆分器与判据辅助)
  Section 13.6 — 判断层与图谱        (judgment_layer / story_graph / 深读剖面 / 全书修复)
"""

import os
import sys
import re
import json
import time
import random
import gc
import hashlib
import difflib
import importlib.util
import tempfile
import unicodedata
import datetime as _dt
import logging  # P4-1: 引入 logging 框架
from bisect import bisect_right
from datetime import datetime
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import sqlite3
import builtins
import psutil
import requests
import threading
import shutil
from collections import Counter, OrderedDict, defaultdict
from abc import ABC, abstractmethod
from enum import Enum, IntEnum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Callable
from urllib.parse import urlparse
import argparse
import traceback
import math

# P4-1: 模块级 logger；通过 SAGATRANS__LOG_LEVEL 环境变量控制
logger = logging.getLogger("sagatrans")
_log_level = os.environ.get("SAGATRANS__LOG_LEVEL", "INFO").upper()
if _log_level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
    logger.setLevel(getattr(logging, _log_level))
else:
    logger.setLevel(logging.INFO)
if not logger.handlers:
    _h = logging.StreamHandler(sys.stderr)
    _h.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_h)


# Module-level mirrors of src/config.py's effort table.  Keeping them in the
# snapshot lets the src.config shim serve function-local imports even when the
# real package is unavailable (explicit builtin/audit mode).  Unknown providers
# deliberately remain unvalidated, matching Config.resolve_task_model().
EFFORT_LEVELS_BY_PROVIDER: Dict[str, tuple] = {
    "minimax": ("low", "medium", "high", "xhigh", "max"),
    "deepseek": ("none", "low", "high", "xhigh", "max"),
    "qwen": ("none", "low", "medium", "xhigh"),
}


def effort_provider_of(model_name: str, api_base: str = "") -> Optional[str]:
    target = f"{model_name or ''} {api_base or ''}".lower()
    for provider in EFFORT_LEVELS_BY_PROVIDER:
        if provider in target:
            return provider
    return None


# 第三方依赖（用 try/except 包装，避免硬依赖）
# ────────────────────────────────────────────────────────────────────
try:
    import yaml
except ImportError:
    yaml = None

try:
    from json_repair import repair_json as _rj
except ImportError:
    _rj = None

# EPUB 工具（可选）
try:
    import ebooklib
    from ebooklib import epub as _epub_lib
    from bs4 import BeautifulSoup
except ImportError:
    ebooklib = None
    _epub_lib = None
    BeautifulSoup = None

def print_banner():
    """横幅输出到 stderr，避免污染 stdout（stdout 留给机器可解析的输出，如章节路径）"""
    print(r"""
   _____                  ______
  / ___/____ _____ _____ /_  __/________ _____  _____
  \\__ \\/ __ `/ __ `/ __ `// / / ___/ __ `/ __ \\/ ___/
 ___/ / /_/ / /_/ / /_/ // / / /  / /_/ / / / (__  )
/____/\\__,_/\\__, /\\__,_//_/ /_/   \\__,_/_/ /_/____/
           /____/

  SagaTrans — AI 文学语义编译系统  (单体聚合版)
  散装 src/ 聚合 | 全量代码审计快照（独立运行需 src/ 与 config.yaml）
""", file=sys.stderr)


# P4-9: 配置加载适配层（向后兼容旧版 _config 全局）
class ConfigBootstrapError(RuntimeError):
    """Import-time configuration failure that must not terminate the host."""


_config = None
_config_source = "builtin"
_config_load_error = None
try:
    import os as _os_cfg
    _ext_mod = _os_cfg.environ.get("SAGATRANS__CONFIG_MODULE", "").strip()
    if _ext_mod:
        # 1. 显式环境变量指定的外部配置（最优先）
        import importlib as _il
        _ext = _il.import_module(_ext_mod)
        if hasattr(_ext, "get_config"):
            _config = _ext.get_config()
        elif hasattr(_ext, "config"):
            _config = _ext.config
        else:
            raise RuntimeError(f"模块 {_ext_mod} 未提供 get_config() 或 config")
        _config_source = f"env:{_ext_mod}"
    else:
        # 2. 探测 src 包上下文（python -m src.translator_agent）
        try:
            from src.config import get_config as _get_config_external
            _config = _get_config_external()
            _config_source = "src.config"
        except ImportError:
            # 3. 无 src 包时不得静默进入内建 mock；下方显式契约再决定。
            raise
except Exception as _cfg_err:
    _config_load_error = f"{type(_cfg_err).__name__}: {_cfg_err}"

if _config is None:
    _strict_config = os.environ.get("SAGATRANS__STRICT") == "1"
    _allow_builtin = os.environ.get("SAGATRANS_ALLOW_BUILTIN") == "1"
    if _config_load_error:
        print(f"[ERROR] 外部配置加载失败（source={_config_source}）: "
              f"{_config_load_error}", file=sys.stderr)
    if _strict_config or not _allow_builtin:
        _cfg_message = ("[ERROR] 未加载到真实配置；拒绝用 builtin-mock 跑生产。"
                        "仓库模式请从项目根运行并确保 src.config 可导入；"
                        "仅审计/演示快照可显式设 SAGATRANS_ALLOW_BUILTIN=1。")
        if __name__ == "__main__":
            print(_cfg_message, file=sys.stderr)
            sys.exit(2)
        raise ConfigBootstrapError(_cfg_message)
    print("[WARN] 已按 SAGATRANS_ALLOW_BUILTIN=1 使用内建 mock 配置；"
          "该模式不得作为翻译或交付依据。", file=sys.stderr)

    class _BuiltinConfig:
        """显式允许的审计快照配置；不是生产配置来源。"""
        llm_backend = "mock"
        task_routing = {
            "reference_extraction": {"model": "literal_translator", "params_override": {}},
            "literal_translation": {"model": "literal_translator", "params_override": {}},
            "literary_rewrite": {"model": "primary", "params_override": {}},
            "critic_scoring": {"model": "primary", "params_override": {"temperature": 0.1}},
            "judge_decision": {"model": "primary", "params_override": {}},
        }
        # 与 config.yaml / README 的角色表保持一致；仅用于静态审计。
        models = {
            "literal_translator": {"model_name": "Qwen3.8-Flash-Next-SS",
                                   "fallback_role": "secondary"},
            "primary": {"model_name": "MiniMax-M3.1-Flash",
                        "fallback_role": "secondary"},
            "secondary": {"model_name": "Deepseek-V4.1-Flash-1017-SS"},
        }
        openai_api = {"api_base": "http://127.0.0.1:1234/v1", "api_key": "lm-studio",
                      "max_retries": 3, "retry_delay": 2.0, "request_timeout": 300}
        pipeline = {"batch_size": 50, "max_retries": 3, "max_quality_retries": 6, "judge_safety_net_avg_min": 5.5,
                    "poll_interval": 0.5, "entity_hard_fail": True,
                    "version_merit": {"enabled": True, "tolerance": 0.0},
                    "early_stop": {"enabled": True, "max_low_dims": 3, "low_score_threshold": 3.0}}
        chunker = {"soft_limit": 1000, "hard_limit": 2500}
        decision_engine = {"terminology_triggers_backtrack": True,
                           "reference_triggers_backtrack": True,
                           "style_triggers_backtrack": False,
                           "max_affected_chunks_per_decision": 50,
                           "backtrack_scope": "book",
                           "backtrack_mode": "deferred",
                           "max_backtrack_sweeps_per_chapter": 1,
                           "max_backtrack_rounds_per_chunk": 2,
                           "context_max_terminology": 40,
                           "context_max_reference": 20,
                           "context_max_style": 10,
                           "context_max_entities": 30}
        judgment_injection = {"enabled": False, "max_chars": 300,
                              "min_confidence": 0.55, "max_notes": 6,
                              "prompt_version": "r131"}
        review_fix = {"structural_p0_bypass_merit": True}
        critic_thresholds = {"fluency": 7.0, "readability": 7.0, "style_compliance": 6.5,
                            "voice_consistency": 7.0, "semantic_preservation": 7.0,
                            "literal_residue": 7.0}

        def get(self, key, default=None):
            """Minimal dotted-key access used by pipeline/judgment code."""
            cur = self
            for part in str(key or "").split("."):
                if isinstance(cur, dict):
                    cur = cur.get(part)
                else:
                    cur = getattr(cur, part, None)
                if cur is None:
                    return default
            return cur

        def critic_thresholds_for_book(self, project_root=None):
            """通用默认 + book_profile 可选覆盖（与 src/config.py::Config 方法同语义；
            单文件部署兜底不读缓存，直接合并）。"""
            merged = dict(self.critic_thresholds or {})
            try:
                root = Path(project_root) if project_root else Path.cwd()
                pp = root / "input" / "book_profile.json"
                if pp.exists():
                    data = json.loads(pp.read_text(encoding="utf-8"))
                    blk = data.get("critic_thresholds") if isinstance(data, dict) else None
                    if isinstance(blk, dict):
                        for k, v in blk.items():
                            if (isinstance(v, (int, float)) and not isinstance(v, bool)
                                    and 0.0 <= float(v) <= 10.0):
                                merged[str(k)] = float(v)
            except Exception:
                pass
            return merged
        style_guide = {"avg_sentence_length": "适中、口语化",
                       "lexicon_preference": "平实、克制、英式幽默",
                       "author_priority_ratio": 0.7,
                       "genre": "儿童文学",
                       "work_type": "长篇童话"}

        def resolve_task_model(self, task_name):
            EFFORT_LEVELS_BY_PROVIDER = {
                "minimax": ("low", "medium", "high", "xhigh", "max"),
                "deepseek": ("none", "low", "high", "xhigh", "max"),
                "qwen": ("none", "low", "medium", "xhigh"),
            }
            model_key = self.get_task_role(task_name)
            role_cfg = self.models.get(model_key, {}) or {}
            params = dict(role_cfg.get("default_params", {}) or {})
            if "thinking" in role_cfg or "thinking" in params:
                raise ValueError(f"{task_name}: `thinking` 已废弃（Round 128）——改用任务级 effort")
            routing = dict(self.task_routing.get(task_name, {}) or {})
            override = dict(routing.get("params_override", {}) or {})
            if "thinking" in override:
                raise ValueError(f"{task_name}: `thinking` 已废弃（Round 128）——改用任务级 effort")
            nested_effort = override.pop("effort", None)
            merged = {**params, **override}
            merged.pop("effort", None)
            effort = routing.get("effort")
            if effort is None:
                effort = nested_effort
            if effort is not None:
                if isinstance(effort, bool):  # YAML 1.1: 裸 off/on/no/yes 会被解析为布尔
                    if effort is True:
                        raise ValueError(
                            f"{task_name}: effort 为布尔 true（应出自裸 on/yes）——"
                            f"需要思考请写具体档位；关闭思考写 none"
                        )
                    effort = "none"
                effort = str(effort).strip().lower()
                target = f"{role_cfg.get('model_name', '')} {role_cfg.get('api_base', '')}".lower()
                for provider, levels in EFFORT_LEVELS_BY_PROVIDER.items():
                    if provider in target:
                        if effort not in levels:
                            raise ValueError(
                                f"{task_name}: effort '{effort}' 对 {provider} 非法；"
                                f"合法档位: {'/'.join(levels)}"
                            )
                        break
                merged["effort"] = effort
            nested_extra = merged.pop("extra_body", None)
            task_extra = routing.get("extra_body")
            if task_extra is None:
                task_extra = nested_extra
            merged["extra_body"] = dict(task_extra) if isinstance(task_extra, dict) else {}
            return model_key, merged

        def get_task_role(self, task_name):
            return self.task_routing.get(task_name, {}).get("model", "primary")

        def has_role_models(self):
            return bool(self.models)

        def role_models(self):
            return self.models

        def get_role_config(self, role):
            if self.llm_backend == "mock":
                return {"backend": "mock", "default_params": {}}
            cfg = dict(self.models.get(role, {}) or {})
            section = self.openai_api
            cfg.setdefault("backend", "openai_api")
            cfg.setdefault("api_base", section.get("api_base", "http://127.0.0.1:1234/v1"))
            cfg.setdefault("api_key", section.get("api_key", "lm-studio"))
            cfg.setdefault("model_name", "deepseek-v4-flash")
            return cfg

    _config = _BuiltinConfig()


# ────────────────────────────────────────────────────────────────────
'''


# ========================================
# Section 分隔注释
# ========================================
def section_comment(num: str, title: str) -> str:
    return f'''

# Section {num} — {title}
# ────────────────────────────────────────────────────────────────────

'''


# ========================================
# 模块提取（去除散装的 docstring + 散装模块自身的 imports）
# ========================================
def strip_module_extras(src: str) -> str:
    """Remove top decorations from modular source.

    Strips: shebang, module docstring, full imports block (incl. multiline),
            Section markers, dividers, source-origin comments.
    Keeps: all class and function definitions and their body code.
    """
    lines = src.splitlines()
    out_lines = []
    in_docstring = False
    docstring_quote = None
    in_multiline_import = False
    past_header = False
    Q = chr(34)

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("#!"):
            continue

        if not past_header:
            triple_q = Q * 3
            if not in_docstring and not in_multiline_import:
                if stripped.startswith(triple_q) or stripped.startswith(chr(39)*3):
                    in_docstring = True
                    docstring_quote = stripped[:3]
                    if stripped.endswith(docstring_quote) and len(stripped) > 3:
                        in_docstring = False
                        # Stay in header mode: the module import block follows the
                        # docstring and must be stripped as a whole.
                    continue
                if in_docstring:
                    if docstring_quote in stripped:
                        in_docstring = False
                        # Do not mark past_header here; imports come next.
                    continue
                if stripped.startswith("from __future__ import "):
                    continue
                if (stripped.startswith("from ") or stripped.startswith("import ")) and stripped.endswith("("):
                    in_multiline_import = True
                    continue
                if stripped.startswith("from ") or stripped.startswith("import "):
                    continue
                if stripped == "":
                    continue
                past_header = True
                in_multiline_import = False
            elif in_docstring:
                if docstring_quote in stripped:
                    in_docstring = False
                continue
            elif in_multiline_import:
                if stripped == ")" or stripped == "),":
                    in_multiline_import = False
                continue
            else:
                past_header = True

        if line.startswith("# Section "):
            continue
        if line.startswith("# " + chr(0x2500)):
            continue
        if line.startswith("# 源"):
            continue

        out_lines.append(line)

    return chr(10).join(out_lines)


def load_module(rel_path: str) -> str:
    """加载散装模块，剥离 module docstring"""
    p = SRC / rel_path
    return strip_module_extras(p.read_text(encoding="utf-8"))


def extract_class(src: str, class_name: str) -> str:
    """从模块源码中提取指定 class 的完整定义（AST 精确定位）

    包含前导装饰器（@dataclass / @runtime_checkable 等）和缩进（如果是嵌套类）
    """
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""
    lines = src.splitlines()
    for n in tree.body:
        if isinstance(n, ast.ClassDef) and n.name == class_name:
            # 装饰器是 class 上方的 @xxx 行（连续）
            start_lineno = n.lineno  # 1-based
            # 找最近的装饰器（可能不连续，但 ast 把它们存进 decorator_list）
            if n.decorator_list:
                first_dec_lineno = min(d.lineno for d in n.decorator_list)
                # 取装饰器行到 class 末行
                end_lineno = n.end_lineno or start_lineno
                return "\n".join(lines[first_dec_lineno - 1:end_lineno]) + "\n"
            # 无装饰器
            end_lineno = n.end_lineno or start_lineno
            return "\n".join(lines[start_lineno - 1:end_lineno]) + "\n"
    return ""


def extract_function(src: str, func_name: str) -> str:
    """从模块源码中提取指定顶层函数的完整定义（含前导装饰器）"""
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""
    lines = src.splitlines()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            start_lineno = node.lineno
            if node.decorator_list:
                start_lineno = min(d.lineno for d in node.decorator_list)
            end_lineno = node.end_lineno or node.lineno
            return "\n".join(lines[start_lineno - 1:end_lineno]) + "\n"
    return ""


def extract_constant(src: str, name: str) -> str:
    """从模块源码中提取指定顶层变量赋值（含类型注解 / 多行 dict / list）"""
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == name:
            return ast.get_source_segment(src, node) or ""
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if getattr(tgt, "id", None) == name:
                    return ast.get_source_segment(src, node) or ""
    return ""


def build_section_1() -> str:
    """枚举：TaskState（来自 scheduler.py）+ DecisionLevel（来自 decision_engine.py）"""
    sched_src = load_module("core/scheduler.py")
    de_src = load_module("core/decision_engine.py")
    task_state = extract_class(sched_src, "TaskState")
    decision_level = extract_class(de_src, "DecisionLevel")
    return section_comment("1", "枚举与类型定义") + task_state + "\n\n\n" + decision_level


def build_section_2() -> str:
    """LLM 适配层（utils/llm_adapter.py）+ robust_json_loads + 全局缓存"""
    src = load_module("utils/llm_adapter.py")
    # robust_json_loads 必须在最前（头部有定义）
    robust = extract_function(src, "robust_json_loads")
    # 全局客户端缓存（被 get_llm_client 引用）
    cache = extract_constant(src, "_client_instances")
    # Round 163: requests 本地代理/URL 配置错误分类常量
    local_request_errors = extract_constant(src, "_LOCAL_REQUEST_CONFIG_ERRORS")
    # 然后是 class 和 helper 函数（Round 129: 增加配额降级包装器与拆分后的构建函数）
    classes = [extract_class(src, c) for c in [
        "QuotaExhaustedError", "UpstreamUnavailableError",
        "ContentSensitiveError", "CompletionBudgetExhaustedError",
        "ReasoningExhaustedError", "LLMAdapter", "MockLLMAdapter",
        "OpenAICompatibleAdapter", "FallbackRoleAdapter",
    ]]
    helpers = [extract_function(src, f) for f in [
        "_is_local_request_config_error", "_local_request_config_message",
        "_is_upstream_unavailable_error",
        "_map_effort_for_fallback", "_fallback_levels_for",
        "_build_single_client", "_build_role_client",
        "get_llm_client", "get_llm_client_for_task", "get_role_model_name", "get_task_extra_body",
    ]]
    
    body = (robust + "\n\n\n" + cache + "\n\n\n" + local_request_errors
            + "\n\n\n" + "\n\n\n".join(classes) + "\n\n\n" + "\n\n\n".join(helpers))
    return section_comment("2", "LLM 适配层") + body


def build_section_3() -> str:
    """TaskScheduler（scheduler.py 中除 TaskState 外的部分）"""
    src = load_module("core/scheduler.py")
    scheduler = extract_class(src, "TaskScheduler")
    # 加全局 VALID_TRANSITIONS（紧跟 TaskState）
    # 这里直接从源里抓取
    lines = src.splitlines()
    out = []
    capture = False
    for line in lines:
        if line.strip().startswith("VALID_TRANSITIONS"):
            capture = True
        if capture:
            out.append(line)
            if line.strip() == "}" or (capture and line.strip().startswith("class DecisionLevel")):
                break
    valid_trans = "\n".join(out)
    return section_comment("3", "Scheduler 任务调度器") + valid_trans + "\n\n\n" + scheduler


def build_section_4() -> str:
    """DecisionEngine（decision_engine.py 除 DecisionLevel 外）"""
    src = load_module("core/decision_engine.py")
    de = extract_class(src, "DecisionEngine")
    # Round 71: 跨人物冲突 sibling 查找 + 冲突诊断
    helpers = [extract_function(src, f) for f in [
        "_shadowed_hard_alias_pairs",
        "query_high_confidence_entities",
        "query_reviewable_entities",
        "get_sibling_canonicals_by_source",
        "detect_cross_person_conflicts",
    ]]
    seed_data = extract_function(src, "seed_entity_variants")
    # SEED_ENTITY_VARIANTS 常量
    seed_const_match = re.search(r"^SEED_ENTITY_VARIANTS = \{.*?^\}", src, flags=re.MULTILINE | re.DOTALL)
    seed_const = seed_const_match.group(0) if seed_const_match else ""
    
    body = seed_const + "\n\n\n" + de + "\n\n\n" + "\n\n\n".join(helpers) + "\n\n\n" + seed_data
    return section_comment("4", "Decision Engine 决策引擎") + body


def build_section_5() -> str:
    """SmartChunker + 引号常量（QUOTE_CHARS_*）"""
    src = load_module("utils/chunker.py")
    chunker = extract_class(src, "SmartChunker")
    # 提取模块级常量供 SmartChunker.split_markdown 引用（line 91-93）
    # extract_constant 返回值不带尾部换行，需手动 join
    quote_consts = "\n".join(
        extract_constant(src, name).rstrip("\n")
        for name in ("QUOTE_CHARS_OPEN", "QUOTE_CHARS_CLOSE")
    ) + "\n\n"
    return section_comment("5", "SmartChunker 文本切分器") + quote_consts + chunker


def build_section_5b() -> str:
    """Round 70+71: utils/text_match.py 中的 reject category helpers + case_insensitive_find.

    Round 70 修复: 整合脚本未打包 utils/text_match.py，导致 LiteraryRewriterAgent.
        _extract_reject_categories 和 TranslationPipeline._extract_reject_categories 触发 NameError.
        导出 _CATEGORY_SYNONYMS / _normalize_category / extract_reject_categories.

    Round 71 修复: 同样问题 — TranslationPipeline._case_insensitive_find 引用
        _text_match_case_insensitive_find (case_insensitive_find 的别名), 触发 NameError.
        导出 case_insensitive_find 并通过别名赋值兼容 pipeline 中的下划线前缀名.
    """
    src = load_module("utils/text_match.py")
    parts = []
    import ast as _ast
    tree = _ast.parse(src)
    # 顶层常量 + 函数定义
    for name in ("_CATEGORY_SYNONYMS", "_normalize_category", "extract_reject_categories",
                 "case_insensitive_find", "_DEHYPHEN_MARK_RE", "strip_dehyphen_marks"):
        snippet = extract_constant(src, name).rstrip("\n")
        if not snippet:
            for node in tree.body:
                if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)) and node.name == name:
                    snippet = (_ast.get_source_segment(src, node) or "").rstrip("\n")
                    break
        if snippet:
            parts.append(snippet)
    # Round 71: 把 case_insensitive_find 别名为 _text_match_case_insensitive_find (pipeline 引用此名)
    parts.append("# Round 71: alias 与 pipeline.py:30 import 保持一致")
    parts.append("_text_match_case_insensitive_find = case_insensitive_find")
    return section_comment("5b", "Reject Category 归一化与提取 (Round 70) + 文本匹配 helpers (Round 71)") + "\n\n\n".join(parts) + "\n\n\n"


def build_section_6() -> str:
    """4 个 Agent"""
    out = section_comment("6", "Agents")
    for cls, mod in [("ReferenceAgent", "agents/reference_agent.py"),
                       ("LiteraryRewriterAgent", "agents/rewriter_agent.py"),
                       ("CriticAgent", "agents/critic_agent.py"),
                       ("JudgeAgent", "agents/judge_agent.py")]:
        src = load_module(mod)
        out += extract_class(src, cls) + "\n\n\n"
    return out


def build_section_7() -> str:
    """TranslationPipeline"""
    src = load_module("pipeline.py")
    pipeline = extract_class(src, "TranslationPipeline")
    return section_comment("7", "Pipeline 主流程") + pipeline


def build_section_6b() -> str:
    """Round 147: failure rescue / QA evidence helpers（须先于 Pipeline 内联）。"""
    body = load_module("rescue.py").strip("\n")
    if not body:
        raise SystemExit("❌ Section 6b 空模块: rescue.py")
    return section_comment("6b", "失败块救援 / QA 证据 / 失败账本") + body + "\n\n\n"


def build_section_8() -> str:
    """测试工具"""
    gs_src = load_module("test_golden_set.py")
    mp_src = load_module("test_memory_pressure.py")
    
    gs_const = extract_constant(gs_src, "GOLDEN_AB_MATRIX")
    gs_class = extract_class(gs_src, "GoldenSetEvaluator")
    gs_fns = [extract_function(gs_src, f) for f in [
        "_levenshtein_distance", "run_golden_test",
        "_extract_confidence_source", "summarize_golden_results",
        "recommend_golden_combo", "run_golden_ab",
        "compare_injection_arms", "_snapshot_sqlite_database",
        "run_injection_ab",
    ]]
    # run_golden_gate 实际定义在 test_memory_pressure.py（散装历史：原 §8.2 拆出去时迁过去的）
    mp_fns = [extract_function(mp_src, f) for f in ["get_system_memory", "get_process_memory", "simulate_memory_load", "run_golden_gate", "test_memory_pressure"]]
    
    prefix = (gs_const + "\n\n\n") if gs_const else ""
    body = prefix + gs_class + "\n\n\n" + "\n\n\n".join(gs_fns) + "\n\n\n" + "\n\n\n".join(mp_fns)
    return section_comment("8", "测试工具") + body


def build_section_9() -> str:
    """init_project, debug_db（main.py 中）"""
    src = load_module("main.py")
    body = extract_function(src, "init_project") + "\n\n\n" + extract_function(src, "debug_db")
    return section_comment("9", "辅助入口") + body


def build_section_10() -> str:
    """main（main.py 中；print_banner 已在 HEADER 定义）"""
    src = load_module("main.py")
    body = extract_function(src, "main")
    return section_comment("10", "统一入口") + body


def build_section_11() -> str:
    """splitters.py：3 个 Splitter class + 全部 module-level helper + 常量"""
    src = load_module("splitters.py")
    out = section_comment("11", "输入格式适配器 (EpubSplitter / TextSplitter / MdSplitter)")
    # 先提取模块级常量（_SCORE_KEY_NORMALIZATION 给 critic 评分归一化用；_GUTENBERG_* 给 EpubSplitter 用）
    for name in ("CHAPTER_STRUCTURE_FILENAME", "_SCORE_KEY_NORMALIZATION",
                 "_GUTENBERG_HEADER_PATTERNS",
                 "_GUTENBERG_TOC_TITLE_PATTERN", "_GUTENBERG_TOC_ITEM_PATTERN"):
        const_text = extract_constant(src, name).rstrip("\n")
        if const_text:
            out += const_text + "\n\n\n"
    # 再 helper（避免 method 引用未定义名字）
    for fn in ['_splitter_log_info', '_splitter_log_ok', '_splitter_log_warn', '_splitter_log_err', '_normalize_chapter_title', '_normalize_scores', '_epub_clean_html_text', '_strip_epub_front_matter', '_epub_split_large_doc_by_toc', '_epub_extract_chapters', '_text_detect_chapter_title']:
        out += extract_function(src, fn) + "\n\n\n"
    for cls in ["EpubSplitter", "TextSplitter", "MdSplitter"]:
        out += extract_class(src, cls) + "\n\n\n"
    return out


def build_section_11_5() -> str:
    """consistency.py：run_consistency_check + 依赖 helper（docstring 与 imports 已剥离）"""
    src = load_module("consistency.py")
    fns = ["_load_glossary", "_load_decisions", "_scan_finals",
           "_chunk_id_from_final", "_load_dirty_chunk_ids", "_find_slash_aliases",
           "_in_quote_or_note", "_detect_issues", "_generate_report", "_apply_issues",
           # Round 134: 名称统一 pass（同人归一 + 别名白名单 + 音译漂移全文统一）
           "_load_name_unification_cfg", "_vet_name_drift_candidates",
           "_apply_name_unification_pass",
           "run_consistency_check", "run_consistency_check_for_chapter"]
    out = section_comment("11.5", "译后命名一致性校正")
    for fn in fns:
        out += extract_function(src, fn) + "\n\n\n"
    return out


def build_section_11_6() -> str:
    """typesafe-ai judges 模块（src/judges/）

    typesafe-spec 兼容的判断原语层：
      - typesafe_spec      Noul/Choice/Score/CompositeVerdict 数据类
      - primitives         6 个原子判断（voice_drift/entity_consistency/literal_residue/...）
      - typesafe_backend   Jev/OpenAICompat/Mock 三级 fallback
      - verdict            code-side 合成器
      - judge              对外入口 evaluate_chunk + to_legacy_scores

    重构要点：原 critic/judge 双 LLM 调用 → 多 atomic primitives 并行评估 +
              code-side verdict 合成，零 LLM 成本做最终判断。
    """
    out = section_comment("11.6", "typesafe-ai judges（多原子原语 + verdict 合成）")
    # typesafe_spec 用了 dataclass + field + asdict，整合脚本头部已有 dataclass 但 field/asdict 没有
    out += "from dataclasses import dataclass, field, asdict\n\n\n"

    # 1) typesafe_spec — 所有 dataclass（NoulAnswer/ChoiceAnswer/ScoreAnswer/CompositeVerdict）
    src_spec = load_module("judges/typesafe_spec.py")
    for cls in ["NoulAnswer", "ChoiceAnswer", "ScoreAnswer", "CompositeVerdict"]:
        out += extract_class(src_spec, cls) + "\n\n\n"

    # 1.5) 类型别名（必须在 dataclass 之后，因为 Answer = Union[NoulAnswer, ...]）
    # typesafe_backend.py 用 typing.Union，原 spec 文件里有 from typing import Union
    # 但整合后 dataclass 被单独提取，import 没了，故显式注入
    out += "from typing import Union\n"
    out += "Answer = Union[NoulAnswer, ChoiceAnswer, ScoreAnswer]\n\n\n"

    # 2) primitives — 6 个 dict + ALL_PRIMITIVES + build_question_set()
    # Round 87 修复：primitives.py 第 35 行有 `import copy`, 用于 build_question_set 的
    # deepcopy. AST 提取只挑 target_names + build_question_set 函数体, 不会自动复制顶部
    # imports, 故 build_question_set 跑时会触发 NameError. 这里显式注入.
    out += "import copy\n\n\n"
    src_prim = load_module("judges/primitives.py")
    # dict 字面量不需要 extract，直接通过 AST 取其赋值文本
    import ast
    target_names = ("VOICE_DRIFT", "REGISTER_MATCH", "ENTITY_CONSISTENCY",
                    "LITERAL_RESIDUE", "SEMANTIC_LOSS", "STYLE_COMPLIANCE_SCORE",
                    "ALL_PRIMITIVES")
    try:
        tree = ast.parse(src_prim)
        for node in tree.body:
            # AnnAssign = 带类型注解的赋值（如 `X: Dict = {...}`）
            if isinstance(node, ast.AnnAssign):
                name = getattr(node.target, "id", None)
                if name in target_names:
                    out += ast.get_source_segment(src_prim, node) + "\n\n\n"
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    name = getattr(tgt, "id", None)
                    if name in target_names:
                        out += ast.get_source_segment(src_prim, node) + "\n\n\n"
            elif isinstance(node, ast.FunctionDef) and node.name == "build_question_set":
                out += ast.get_source_segment(src_prim, node) + "\n\n\n"
    except SyntaxError:
        pass

    # 3) typesafe_backend — 3 个 backend + get_backend()
    src_be = load_module("judges/typesafe_backend.py")
    # 注入 _DEFAULT_BACKEND 模块级状态（get_backend 用到）
    out += "from typing import Optional\n"
    out += "_DEFAULT_BACKEND: Optional[\"SystemOneBackend\"] = None\n\n\n"
    # Round 145: module-level constants/helpers used by the MoArk d3 wiring and
    # 64-question batching.  AST class extraction does not copy these.
    for _const in ("DEFAULT_API_BASE", "DEFAULT_MODEL",
                   "DEFAULT_MAX_QUESTIONS_PER_BATCH"):
        out += extract_constant(src_be, _const) + "\n\n\n"
    for _fn in ("_config_text", "normalize_api_root", "_api_base_host",
                "_typesafe_sdk_module", "classify_backend_error",
                "_typesafe_sdk_available", "batch_questions"):
        out += extract_function(src_be, _fn) + "\n\n\n"
    for cls in ["SystemOneBackend", "JevBackend", "OpenAICompatBackend", "MockBackend", "FallbackBackend"]:
        out += extract_class(src_be, cls) + "\n\n\n"
    # Round 87 修复：_confidence_from_probs 是 Mock/OpenAICompat backend 内部使用的 helper,
    # OpenAICompatBackend / MockBackend evaluate 方法都调用它. AST 提取只挑 class 和
    # get_backend, 不会自动复制模块级 helper, 故整合脚本运行时触发 NameError.
    out += extract_function(src_be, "_confidence_from_probs") + "\n\n\n"
    # get_backend 内部引用 _load_typesafe_config，须一并提取（否则 NameError）
    out += extract_function(src_be, "_load_typesafe_config") + "\n\n\n"
    out += extract_function(src_be, "get_backend") + "\n\n\n"

    # 4) verdict — DEFAULT_THRESHOLDS + synthesize_verdict
    src_v = load_module("judges/verdict.py")
    import ast as _ast
    try:
        tree = _ast.parse(src_v)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if getattr(tgt, "id", None) == "DEFAULT_THRESHOLDS":
                        out += _ast.get_source_segment(src_v, node) + "\n\n\n"
            elif isinstance(node, ast.FunctionDef) and node.name == "synthesize_verdict":
                out += _ast.get_source_segment(src_v, node) + "\n\n\n"
    except SyntaxError:
        pass

    # 5) judge — backend_confidence_source / build_state / evaluate_chunk / to_legacy_scores
    src_j = load_module("judges/judge.py")
    for fn in ["backend_confidence_source", "build_state", "evaluate_chunk",
               "to_legacy_scores"]:
        out += extract_function(src_j, fn) + "\n\n\n"

    # Round 72 修复: synthesize_verdict 调用 aggregate_per_entity_nouls / PER_ENTITY_KEY_PREFIX,
    # 这两个定义在 primitives.py 而非 verdict.py. 必须单独打包到整合脚本顶层.
    # Round 87 修复: MockBackend (typesafe_backend.py:449) 和 critic_agent / judge 都引用
    # build_per_entity_questions, 旧版 build_integrated.py 只挑 aggregate_* + 常量, 漏掉了
    # 这个函数及其私有依赖 _sanitize_key, 整合脚本运行时会 ImportError / NameError.
    out += "# Round 72/87: synthesize_verdict / MockBackend 调用的 primitives.py 依赖\n\n"
    src_prim = load_module("judges/primitives.py")
    import ast as _ast2
    tree_p = _ast2.parse(src_prim)
    for node in tree_p.body:
        # 提取 PER_ENTITY_KEY_PREFIX 和 ALL_PRIMITIVES 常量
        if isinstance(node, _ast2.Assign):
            for tgt in node.targets:
                tname = getattr(tgt, "id", None)
                if tname in ("PER_ENTITY_KEY_PREFIX", "ALL_PRIMITIVES"):
                    out += _ast2.get_source_segment(src_prim, node) + "\n\n"
        elif isinstance(node, _ast2.FunctionDef) and node.name in (
            "aggregate_per_entity_nouls",
            "build_per_entity_questions",
            "build_entity_question_key_map",
            "triage_entity_presence",
            "_sanitize_key",
        ):
            out += _ast2.get_source_segment(src_prim, node) + "\n\n\n"

    # 6) src.judges.* 兼容 shim（让整合脚本内部 `from src.judges.X import Y` 也能用）
    # 真实 src.judges 模块并不存在（散装时被拍扁），故用 sys.modules 注入虚拟模块
    out += '''
# ───── src.judges.* 兼容 shim（单文件部署模式） ─────

# Round 102 P1: compute_cjk_ratio 按 id(text) 缓存. 与散装 src/utils/text_match.py 同步.
# 简化版: cache 直接持有 str 强引用 (key=id(text)). 见散装版注释了解 id 复用 trade-off.
_cjk_ratio_cache: "dict[int, float]" = {}
_cjk_ratio_cache_refs: "dict[int, str]" = {}
_CJK_RATIO_CACHE_MAX = 512


def _cjk_ratio_cache_get(text):
    ratio = _cjk_ratio_cache.get(id(text))
    if ratio is None:
        return None
    cached_text = _cjk_ratio_cache_refs.get(id(text))
    if cached_text is not text:
        _cjk_ratio_cache.pop(id(text), None)
        _cjk_ratio_cache_refs.pop(id(text), None)
        return None
    return ratio


def _cjk_ratio_cache_put(text, ratio):
    if len(_cjk_ratio_cache) >= _CJK_RATIO_CACHE_MAX:
        try:
            oldest_key = next(iter(_cjk_ratio_cache))
            _cjk_ratio_cache.pop(oldest_key, None)
            _cjk_ratio_cache_refs.pop(oldest_key, None)
        except StopIteration:
            pass
    _cjk_ratio_cache[id(text)] = ratio
    _cjk_ratio_cache_refs[id(text)] = text


def reset_cjk_ratio_cache() -> None:
    """Chapter 切换时清空 cjk_ratio 缓存 (整合模式 shim 入口)."""
    _cjk_ratio_cache.clear()
    _cjk_ratio_cache_refs.clear()


def compute_cjk_ratio(text: str) -> float:
    """计算 CJK 字符占非空白字符的比例.

    Round 96: 复制到 translator_agent.py 内联 (避免虚拟 src.utils.text_match 包找不到).
    Round 102 P1: 加 id(text) 缓存. 散装 src.utils.text_match.compute_cjk_ratio 仍是事实源.
    """
    if not text:
        return 0.0
    cached = _cjk_ratio_cache_get(text)
    if cached is not None:
        return cached
    import re as _re
    stripped = _re.sub(r"\\s+", "", text)
    if not stripped:
        _cjk_ratio_cache_put(text, 0.0)
        return 0.0
    cjk_count = 0
    for ch in stripped:
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
            cjk_count += 1
    ratio = cjk_count / len(stripped)
    _cjk_ratio_cache_put(text, ratio)
    return ratio


_GLOSSARY_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z'’\\-]*$")


def is_non_cjk_glossary_list(text: str, *, min_lines: int = 4) -> bool:
    """Compact ``word  Language.`` lexical lists are inherently non-CJK."""
    if not text or compute_cjk_ratio(text) > 0.02:
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < max(4, int(min_lines)):
        return False
    matched = 0
    for line in lines:
        words = line.rstrip("。.!?;；").split()
        if not 2 <= len(words) <= 5:
            continue
        if not all(_GLOSSARY_TOKEN_RE.match(word) for word in words):
            continue
        if not words[-1][:1].isupper():
            continue
        matched += 1
    return matched / len(lines) >= 0.8


def low_cjk_glossary_translation_ok(
    source_text: str,
    raw_text: str,
    threshold: float,
) -> bool:
    """Narrow exemption: glossary source plus real CJK label mass."""
    if not raw_text or threshold <= 0:
        return False
    if not is_non_cjk_glossary_list(source_text):
        return False
    lines = [line.strip() for line in source_text.splitlines() if line.strip()]
    raw_cjk = compute_cjk_ratio(raw_text)
    if raw_cjk < float(threshold) * 0.4:
        return False
    stripped = re.sub(r"\\s+", "", raw_text)
    cjk_chars = raw_cjk * len(stripped)
    return cjk_chars >= max(8, len(lines) * 2)


def raw_cjk_gate_passes(source_text: str, raw_text: str, threshold: float) -> bool:
    """Raw-translation CJK gate with the lexical-glossary exemption."""
    if threshold <= 0:
        return True
    if compute_cjk_ratio(raw_text or "") >= threshold:
        return True
    return low_cjk_glossary_translation_ok(source_text, raw_text, threshold)


# ───── Round 105: 实体变体普通词护栏 (镜像 src/utils/entity_stopwords.py) ─────
# 单文件部署时虚拟 src.utils.entity_stopwords 包找不到, 这里内联定义供 shim 填入.
# 散装 src/utils/entity_stopwords.py 仍是事实源; 修改时两处需同步.
_ENTITY_COMMON_CHARS: frozenset = frozenset(
    "的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感"
    "尔意条状点再做外孩声西果将头把分还认问由什每没口体全机重明力理信马步听真话别打走叫见远近深浅宽窄厚薄粗细长短高低大小多少新旧好坏美丑真假对错是非黑白红黄蓝绿金银铜铁石木水火土风雨雪云雷电光明暗冷热温凉干湿软硬轻重快慢早晚今明昨昼夜晨昏朝夕春夏秋冬东南西北中央"
    "警察官方司督已去过来回到达至向往朝向对面前后左右上下里外内中间旁边侧邻远近深浅"
    "东西南北上下左右前后里外中间旁边侧近远深浅宽窄厚薄粗细长短高低大小多少新旧好坏美丑真假对错是非"
    "谁啥哪咋吗呢吧啊呀嘛啦哇哟呐哦噢嗯嘿喂哎唉喔"
    "金来最时可可高可时警金来最时"
)
_ENTITY_COMMON_WORDS: frozenset = frozenset({
    "东西", "卡特", "警察", "警督", "警已", "警方", "警惕", "警司", "警官",
    "材敦", "普敦", "伦次",
    "伦敦金", "伦敦来", "伦敦最", "伦敦高", "伦敦时", "伦敦警", "伦敦可",
    "我们", "你们", "他们", "她们", "它们", "自己", "什么", "怎么", "这样",
    "那样", "这个", "那个", "这些", "那些", "没有", "不是", "可以", "已经",
    "因为", "所以", "但是", "如果", "虽然", "然而", "于是", "然后", "接着",
    "突然", "忽然", "渐渐", "慢慢", "轻轻", "重重", "深深", "浅浅",
    "时候", "时间", "地方", "事情", "问题", "办法", "意思", "感觉",
    "声音", "光线", "空气", "天气", "日子", "年月", "世界", "国家", "人民",
    "生活", "工作", "学习", "学校", "家庭", "朋友", "老师", "学生", "孩子",
    "大人", "老人", "青年", "少年", "男人", "女人", "丈夫", "妻子", "父亲",
    "母亲", "哥哥", "姐姐", "弟弟", "妹妹", "叔叔", "阿姨", "舅舅", "姨妈",
    "警卫", "警局", "警长", "警方", "警官", "警司", "警督", "警惕",
})
# 与散装 src/utils/entity_stopwords.py 的公开名对齐 (shim 按此名暴露)
COMMON_CHARS = _ENTITY_COMMON_CHARS
COMMON_WORDS = _ENTITY_COMMON_WORDS


def is_likely_common_word(word: str) -> bool:
    """Round 105: 判定中文词是否为已确认普通词 (仅依赖黑名单, 不用高频字占比)."""
    if not word:
        return True
    return word in _ENTITY_COMMON_WORDS


def differing_char(canonical: str, candidate: str):
    """Round 105: 返回 canonical 与 candidate 唯一不同字符; 非一字之差返回 None."""
    if not canonical or not candidate or len(canonical) != len(candidate):
        return None
    diff_pos = -1
    diff_count = 0
    for i, (a, b) in enumerate(zip(canonical, candidate)):
        if a != b:
            diff_count += 1
            diff_pos = i
    if diff_count != 1:
        return None
    return candidate[diff_pos]


def is_plausible_name_variant(canonical: str, candidate: str):
    """Round 105: 判定 candidate 是否可能是 canonical 的人名/地名异体 (一字之差).

    返回 (是否可信, 原因). 可信: 恰好一字之差 + 不在普通词黑名单 + 差异字非高频字.
    """
    if not canonical or not candidate:
        return False, "empty"
    if candidate == canonical:
        return False, "same_as_canonical"
    dchar = differing_char(canonical, candidate)
    if dchar is None:
        return False, "not_one_char_diff"
    if is_likely_common_word(candidate):
        return False, f"candidate_is_common_word({candidate})"
    if dchar in _ENTITY_COMMON_CHARS:
        return False, f"differing_char_is_common({dchar})"
    return True, "ok"


def flagged_entity_labels(answers, noul_threshold, entity_registry_full=None):
    """Round 105 P2-3: 列出 per-entity 违规实体标签（镜像 src/judges/verdict.py）。

    供 synthesize_verdict 把违规实体映射到规范主名，生成可执行拒因。
    """
    from src.judges.primitives import PER_ENTITY_KEY_PREFIX as _PEP
    labels = []
    bar = max(float(noul_threshold), 0.5)
    key_to_src = {}
    if entity_registry_full:
        from src.judges.primitives import _sanitize_key, PER_ENTITY_KEY_PREFIX as _PEP
        used = set()
        for sn in entity_registry_full:
            if sn:
                # Round 108: _sanitize_key 返回带 entity_per_ 前缀的 key，而查表侧用
                # 去前缀的 base_key — 修前多词 source_name 的规范名映射永远失效
                # （ch07 chunk016 根因：拒因只剩不可执行的 sanitized key）。
                key_to_src[_sanitize_key(sn, used)[len(_PEP):]] = sn
    for qid, ans in answers.items():
        if not qid.startswith(_PEP):
            continue
        if not hasattr(ans, "noul"):
            continue
        noul = float(ans.noul)
        if (1.0 - noul) < bar:
            continue
        sanitized = qid[len(_PEP):]
        base_key = sanitized.rsplit("_", 1)[0] if sanitized.rsplit("_", 1)[-1].isdigit() else sanitized
        src_name = key_to_src.get(base_key, sanitized)
        if entity_registry_full and src_name in entity_registry_full:
            info = entity_registry_full[src_name]
            canonical = info.get("canonical", "") if isinstance(info, dict) else str(info)
            if canonical:
                labels.append(f"{src_name}→{canonical}(noul={noul:.2f})")
                continue
        labels.append(f"{src_name}(noul={noul:.2f})")
    labels.sort(key=lambda s: float(s.rsplit("noul=", 1)[-1].rstrip(")")))
    return labels[:8]


# R104 P6: shim 创建假模块时从 globals() 取属性, 之前这两个 const 未在 monolith
# 内联定义, 导致 fake.src.main 没有 _INPUT_FORMAT_TABLE, fake.src.splitters 没有
# _EPUB_DEPS_OK, CLI split 报 "无法识别输入格式 / 缺少依赖". 这里显式定义,
# 与 src/main.py 和 src/splitters.py 同步, 让 shim block 填入.
_INPUT_FORMAT_TABLE = {'.epub': 'epub', '.txt': 'txt', '.md': 'md', '.markdown': 'md'}
_EPUB_DEPS_OK = True
_EPUB_DEPS_ERROR = ''

import sys as _sys_j
import types as _types_j
# 先注册父包「src」为 package（需要 __path__ 才能 import 子模块）
# Round 103 P4: 只在 sys.modules 完全缺失时创建假 ModuleType. 若已有
# 真实 package 加载（__path__ 含子目录）, 不要再覆盖 — 否则后续
# `from src.core.decision_engine import X` 会返回 __file__=None 的
# 空模块 (Round 71 fixture cleanup 后导致 test_round70→test_round71 连锁失败).
# 单文件部署场景 (standalone 运行本文件, sys.modules 完全干净) 走
# "if not in sys.modules" 分支创建假包, 与旧行为一致.
if "src" not in _sys_j.modules:
    _src_pkg = _types_j.ModuleType("src")
    _src_pkg.__path__ = []
    _sys_j.modules["src"] = _src_pkg
# Round 117 P1: 优先加载真实包/模块，仅在磁盘上确实不存在时才创建假模块。
# 旧行为：只要目标尚未 import，就先塞一个 __path__=[] 的假包进 sys.modules；
# 此后 `from src.judges.pairwise import X`（任何新增子模块）都会报
# "No module named 'src.judges.pairwise'; 'src.judges' is not a package"（新模块地雷）。
# 单文件部署（磁盘无 src 包）时 import 失败 → 仍走假模块兜底，行为不变。
def _ensure_real_or_fake(_name: str) -> None:
    if _name in _sys_j.modules:
        return
    try:
        import importlib as _il_j
        _il_j.import_module(_name)
        return
    except Exception:
        pass
    _fake = _types_j.ModuleType(_name)
    _fake.__path__ = []
    _sys_j.modules[_name] = _fake

_ensure_real_or_fake("src.judges")
# 其他 src.* 子包（如 critic 内部 from src.utils.llm_adapter import）
for _sub in ("src.utils", "src.config", "src.agents", "src.core", "src.consistency", "src.splitters", "src.pipeline", "src.main",
             # Round 131: prefer the real modules in repo mode.  A pre-created
             # fake module otherwise hides private helpers (e.g. pun_audit's
             # _split_anchors) from later imports in the same interpreter.
             "src.judgment_layer", "src.artifact_freshness",
             "src.rescue", "src.story_graph", "src.story_graph_query",
             "src.book_linker",
             "src.pending_backtrack_reconcile", "src.name_only_fastpath",
             "src.name_authority_audit", "src.name_authority_align",
             "src.decision_authority_align",
             "src.term_form_audit",
             "src.locked_target_authority_audit",
             "src.term_form_contracts",
             "src.query_gold_set",
             "src.setup_payoff_audit",
             "src.style_profiler", "src.recalibrate", "src.proofread",
             "src.book_repair", "src.reference_notes", "src.book_surface"):
    _ensure_real_or_fake(_sub)
# Round 103 P2: src.judges.* shim 不覆盖真实模块, 仅补 attr.
# R104 P1 修复: 旧条件 `_existing.__path__` 仅对父 package 有效, 子模块
# (typesafe_spec / primitives / typesafe_backend / verdict / judge) 没有
# __path__, 旧逻辑把它们误判为"未加载", 走 else 创建无 __file__ 的假 ModuleType
# 覆盖 sys.modules, 导致下游 `from src.judges.typesafe_spec import X` 拿到
# 假模块对象 (与真实模块 identity 不一致, isinstance 检查挂掉). 改用 __file__
# 真值 (与 R103 P5 第二个块一致), 真实子模块已加载时只补 attr, 不替换.
#   (a) 真实模块已加载: 只补充暴露整合脚本中的符号到现有模块.
#   (b) 未加载或占位符: 创建假 ModuleType 兜底 (单文件部署).
for _mod_name, _attrs in {
    "src.judges.typesafe_spec": ["NoulAnswer", "ChoiceAnswer", "ScoreAnswer", "CompositeVerdict", "Answer"],
    # Round 87 修复: 旧 shim 漏掉了 primitives.py 的 PER_ENTITY_KEY_PREFIX 常量 /
    # build_per_entity_questions / _sanitize_key 函数, 整合脚本中 MockBackend 等位置
    # 的 `from src.judges.primitives import PER_ENTITY_KEY_PREFIX` 触发 ImportError.
    "src.judges.primitives": ["VOICE_DRIFT", "REGISTER_MATCH", "ENTITY_CONSISTENCY", "LITERAL_RESIDUE", "SEMANTIC_LOSS", "STYLE_COMPLIANCE_SCORE", "ALL_PRIMITIVES", "build_question_set", "PER_ENTITY_KEY_PREFIX", "build_per_entity_questions", "build_entity_question_key_map", "triage_entity_presence", "_sanitize_key", "aggregate_per_entity_nouls", "entity_present_in_text", "apply_entity_presence_override"],
    "src.judges.typesafe_backend": ["SystemOneBackend", "JevBackend", "OpenAICompatBackend", "MockBackend", "FallbackBackend", "get_backend", "_DEFAULT_BACKEND",
                                    "DEFAULT_API_BASE", "DEFAULT_MODEL", "DEFAULT_MAX_QUESTIONS_PER_BATCH",
                                    "normalize_api_root", "batch_questions", "classify_backend_error"],
    "src.judges.verdict": ["synthesize_verdict", "DEFAULT_THRESHOLDS",
                           "flagged_entity_labels"],
    "src.judges.judge": ["backend_confidence_source", "build_state",
                         "evaluate_chunk", "to_legacy_scores"],
    "src.judges": ["NoulAnswer", "ChoiceAnswer", "ScoreAnswer", "CompositeVerdict", "Answer",
                   "VOICE_DRIFT", "REGISTER_MATCH", "ENTITY_CONSISTENCY", "LITERAL_RESIDUE", "SEMANTIC_LOSS", "STYLE_COMPLIANCE_SCORE", "ALL_PRIMITIVES", "build_question_set",
                   "PER_ENTITY_KEY_PREFIX", "build_per_entity_questions", "build_entity_question_key_map", "triage_entity_presence", "_sanitize_key", "aggregate_per_entity_nouls",
                   "entity_present_in_text", "apply_entity_presence_override",
                   "SystemOneBackend", "JevBackend", "OpenAICompatBackend", "MockBackend", "FallbackBackend", "get_backend",
                   "DEFAULT_API_BASE", "DEFAULT_MODEL", "DEFAULT_MAX_QUESTIONS_PER_BATCH",
                   "normalize_api_root", "batch_questions", "classify_backend_error",
                   "synthesize_verdict", "DEFAULT_THRESHOLDS",
                   "backend_confidence_source", "build_state", "evaluate_chunk",
                   "to_legacy_scores"],
}.items():
    _existing = _sys_j.modules.get(_mod_name)
    # R104 P1: 用 __file__ 真值判断 (与 R103 P5 第二块对齐).
    # __path__ 仅对父 package 有效, 子模块 (typesafe_spec 等) 无 __path__ 会误判.
    if _existing is not None and hasattr(_existing, '__file__') and _existing.__file__:
        # (a) 真实模块已加载 — 不覆盖, 只补充暴露整合脚本中的符号到现有模块.
        # 这些符号 (如 NoulAnswer) 在真实 src/judges/typesafe_spec.py 里也存在,
        # 不会与真实模块冲突 (函数签名相同).
        for _a in _attrs:
            if _a in globals() and not _a.startswith("_sys_") and not _a.startswith("_types_"):
                if not hasattr(_existing, _a):
                    setattr(_existing, _a, globals()[_a])
    else:
        # (b) 未加载或占位符 — 创建假 ModuleType 兜底 (单文件部署).
        _m = _types_j.ModuleType(_mod_name)
        for _a in _attrs:
            if _a in globals() and not _a.startswith("_sys_") and not _a.startswith("_types_"):
                setattr(_m, _a, globals()[_a])
        _sys_j.modules[_mod_name] = _m

# ───── 把散装模块的内容塞进对应的 src.* 虚拟子包 ─────
# 这样 `from src.utils.llm_adapter import ...` 等也能工作
_SRC_SUBMODULES = {
    "src.utils.llm_adapter": [
        "get_llm_client", "get_llm_client_for_task", "get_role_model_name", "get_task_extra_body",
        "robust_json_loads", "_build_role_client", "_client_instances",
        "ContentSensitiveError", "UpstreamUnavailableError",
        "CompletionBudgetExhaustedError", "ReasoningExhaustedError",
        "_is_upstream_unavailable_error", "_is_local_request_config_error",
        "_local_request_config_message",
    ],
    # Round 96: 加 text_match shim 让 CJK 比例原语可在整合模式下访问
    # Round 102 P1: 增加 cjk_ratio 缓存相关符号, 让整合模式下也可访问.
    "src.utils.text_match": [
        "compute_cjk_ratio", "extract_reject_categories",
        "_normalize_category", "_CATEGORY_SYNONYMS", "case_insensitive_find",
        "_cjk_ratio_cache", "_CJK_RATIO_CACHE_MAX",
        "reset_cjk_ratio_cache",
        # Round 175: source-aware CJK gate for non-CJK lexical glossaries
        "_GLOSSARY_TOKEN_RE", "is_non_cjk_glossary_list",
        "low_cjk_glossary_translation_ok", "raw_cjk_gate_passes",
        # Round 114: 词边界实体在场判定（ch30 chunk000 "Bert"⊂"Bertillon" 根因）
        "entity_source_name_in_text",
        # Round 133b: span 版原语 + 共享边界正则（别名吞并抑制）
        "entity_source_name_spans", "_entity_boundary_pattern",
        # Round 166: EPUB soft-hyphen marker normalization (Feyd-?Rautha).
        "strip_dehyphen_marks", "_DEHYPHEN_MARK_RE",
    ],

    "src.utils.chunker": ["SmartChunker"],
    # Round 105: 实体变体普通词护栏 shim (镜像 src/utils/entity_stopwords.py)
    "src.utils.entity_stopwords": [
        "COMMON_CHARS", "COMMON_WORDS", "is_likely_common_word",
        "differing_char", "is_plausible_name_variant",
        "_ENTITY_COMMON_CHARS", "_ENTITY_COMMON_WORDS",
    ],
    "src.config": [
        "Config", "get_config", "config",
        "EFFORT_LEVELS_BY_PROVIDER", "effort_provider_of",
    ],
    "src.core.scheduler": ["TaskState", "TaskScheduler", "VALID_TRANSITIONS"],
    "src.core.decision_engine": [
        "DecisionLevel", "DecisionEngine", "query_high_confidence_entities",
        "query_reviewable_entities", "get_sibling_canonicals_by_source",
        "_shadowed_hard_alias_pairs",
        "detect_cross_person_conflicts", "seed_entity_variants", "SEED_ENTITY_VARIANTS",
            "repair_false_unify_merges",
        "classify_entity_source_name", "is_proper_entity_alias",
        "alias_attested_in_text",
        "load_decision_alias_targets", "_load_decision_alias_targets",
        "decision_alias_target_canonicals",
        "decision_alias_conflicts_with_owner", "decision_alias_belongs_to_owner",
        "canonical_identity_tokens", "canonical_names_related",
        "canonical_variant_forms_related", "is_cross_person_canonical_variant",
        "canonical_tokens", "_NAME_SEP_CHARS",
        "filter_entity_variant_names",
        "_variant_filter_context", "_alias_norm", "ensure_entity_alias_columns",
        "_entity_type_is_person_like", "_canonical_name_index",
        # Round 105 P2-2: 同人多规范名归一
        "unify_entity_registry", "_CONF_ORDER",
        # Round 134: 名称统一（pair 判定 / 映射生成 / 正文应用）
        "classify_entity_variant", "build_name_unification_maps",
        "apply_name_unification", "_r134_registry_rows",
        "_ZH_HONORIFIC_SUFFIXES", "_is_one_edit_variant",
        "shared_title_evidence_is_weak",
    ],
    "src.agents.reference_agent": ["ReferenceAgent"],
    "src.agents.rewriter_agent": ["LiteraryRewriterAgent"],
    "src.agents.critic_agent": ["CriticAgent"],
    "src.agents.judge_agent": ["JudgeAgent"],
    "src.judges.pairwise": [
        "DIM_POLICY", "_as_fields", "_dim_value", "arbitrate_answers",
        "evaluate_with_backend", "summarize",
    ],
    "src.drift_audit": [
        "_SENT_RE", "_LITERARY_RE", "_DIALOGUE_RE", "_CHUNK_NUM_RE",
        "collect_chunk_texts", "chunk_style_metrics", "_mean",
        "_load_profile_guide", "audit_chapter", "jev_window_check",
        "summarize_report",
    ],
    "src.decision_target_authority_repair": [
        "DECISION_TARGET_REPAIR_SCHEMA_VERSION", "_PURE_CJK_RE",
        "_now_iso", "_run_id", "_atomic_json", "_atomic_text",
        "_target_repair_read_json", "_dtar_read_final_text",
        "_dtar_source_positive_ids", "_candidate_evidence",
        "audit_decision_target_repairs", "_sqlite_backup",
        "apply_decision_target_repairs", "_target_repair_render_markdown",
        "_render_apply_markdown",
    ],
    "src.pipeline": ["TranslationPipeline", "consolidate_dirty_chapters", "run_final_gate"],
    "src.task_logging": [
        "CST", "RUN_ID_ENV", "LOG_ENABLED_ENV", "LOG_DIR_ENV", "DEFAULT_LOG_DIR",
        "TaskLoggingError", "TaskLogger", "now_iso", "new_run_id", "sha256_file",
        "make_logger", "set_active_logger", "get_active_logger", "log_event",
        "log_artifact", "validate_jsonl", "prune_runs",
    ],
    "src.usage_ledger": [
        "USAGE_LEDGER_SCHEMA_VERSION", "USAGE_LEDGER_PATH_ENV",
        "USAGE_LEDGER_DISABLE_ENV", "USAGE_LEDGER_STRICT_ENV",
        "USAGE_LEDGER_ALLOW_DETACHED_ENV", "DEFAULT_USAGE_LEDGER_REL",
        "usage_ledger_path", "new_logical_call_id", "usage_scope",
        "current_usage_context", "record_llm_call", "read_usage_ledger",
        "build_usage_report", "format_usage_report", "reconcile_usage_ledger",
        "write_usage_report", "write_usage_reconciliation",
    ],
    "src.inflight_recovery": [
        "RECOVERY_DIR", "NONTERMINAL_STATES", "RESUME_STAGE",
        "scan_inflight", "write_recovery_report", "audit_and_write",
    ],
    # Round 119 (T5): 成书样式/lint 单源（散装 src/book_lint.py）
    "src.book_lint": ["normalize_final_style", "finalize_outputs", "lint_texts",
                      "lint_book", "postprocess_chunk_text", "chapter_heading",
                      "sup_run_to_int", "book_title_zh", "resolve_book_output_path",
                      # L2/L6: pun_audit / literary_metrics 复用的私有 helper
                      "_scan_lines", "_def_key",
                      # Round 121: 注释统一新面（editor_review / 测试复用）
                      "_split_h1_sections", "_normalize_chapter_notes_once",
                      "normalize_chapter_notes",
                      "normalize_notes_document", "notes_normalize_outputs",
                      "_chapter_note_dupes", "_note_is_dup", "_note_anchor_stop",
                      "_note_key_parts", "_note_mentions_alias",
                      "_note_keys_compatible"],
    "src.consistency": ["run_consistency_check", "_load_glossary", "_load_decisions",
                        "_scan_finals", "_chunk_id_from_final", "_load_dirty_chunk_ids",
                        "_find_slash_aliases", "_in_quote_or_note",
                        "_NOTE_MARKER_RE",
                        "_detect_issues", "_generate_report", "_apply_issues",
                        "run_consistency_check_for_chapter",
                        # Round 105: 普通词护栏 helper
                        "_is_common_word_variant",
                        # Round 134: 名称统一 pass（配置 / LLM 候选裁决 / 全文应用）
                        "_load_name_unification_cfg", "_vet_name_drift_candidates",
                        "_apply_name_unification_pass",
                        # Round 173: 兜底块祖先覆盖判定
                        "_fallback_already_represented"],
    "src.splitters": ["EpubSplitter", "TextSplitter", "MdSplitter",
                      "_splitter_log_info", "_splitter_log_ok", "_splitter_log_warn", "_splitter_log_err",
                      "_normalize_chapter_title", "_normalize_scores",
                      "_epub_clean_html_text", "_strip_epub_front_matter",
                      "_epub_split_large_doc_by_toc", "_epub_extract_chapters",
                      "_epub_toc_path_index", "_build_chapter_structure_manifest",
                      "_audit_chapter_structure", "CHAPTER_STRUCTURE_FILENAME",
                      "_text_detect_chapter_title",
                      # Round 119 T1: 转换完整性审计与标题提取
                      "_epub_extract_title", "_check_title_present",
                      "run_conversion_audit",
                      # Round 119 L1: 韵文元素标记 / 清洗扩展 / 清单构建
                      "_mark_verse_elements", "_el_verse_tag",
                      "_epub_clean_html_text_ex", "_build_verse_manifest",
                      # R104 P4: split 入口 (translator_agent.py:7064/9469) 依赖此常量
                      "_EPUB_DEPS_OK",
                      # Round 130 修复: input_prep 助手（_apply_input_prep 依赖）
                      "_input_prep_cfg", "_prep_key", "_chapter_h1", "_apply_input_repairs",
                      # TextSplitter 标题正则（_text_detect_chapter_title 依赖）
                      "_CHAPTER_TITLE_PATTERNS"],
    # Round 119 L1: 韵文通道单源（散装 src/verse.py）
    "src.verse": [
        "verse_config", "normalize_whitespace",
        "load_verse_manifest", "save_verse_manifest",
        "load_chunk_tags", "save_chunk_tags",
        "locate_chunk_spans", "blocks_for_span",
        "fragments_from_manifest", "fragments_for_chunk",
        "build_chapter_tags", "build_verse_note", "verse_lint",
        "VERSE_MANIFEST_VERSION", "CHUNK_TAGS_VERSION", "_DEFAULT_VERSE_CONFIG",
        "_normalized_index", "_block_lines_in_range",
        "_max_line_repeat", "_longest_short_line_run",
    ],
    "src.main": ["init_project", "debug_db", "print_banner", "main",
                 "_install_sigint_guard", "_SIGINT_WARNED",
                 "detect_input_format", "split_input_to_chapters",
                 # R104 P4: detect_input_format (translator_agent.py:9433) 依赖此 table
                 "_INPUT_FORMAT_TABLE"],
    # Round 131: inlined judgment/profile modules remain importable in
    # single-file deployment through the same attr shim used above.
    "src.judgment_layer": [
        "JUDGMENT_SCHEMA_VERSION", "VALID_NOTE_TYPES", "VALID_NOTE_STATUSES",
        "PROFILE_NOTE_KEYS", "TYPE_PRIORITY", "NOTE_TYPE_LIMITS",
        "VOICE_NOTES_PER_CHAPTER", "ADVISORY_STYLE_KEYS",
        "STRUCTURAL_P0_CATEGORIES", "REVIEW_FIX_SCHEMA_VERSION",
        "REVIEW_FIX_SIDECAR_STEP", "JudgmentContext", "sha256_text",
        "atomic_write_json", "atomic_write_text", "is_prescriptive_claim",
        "normalize_chapters", "chapter_ids_between", "note_covers_chapter",
        "normalize_evidence", "normalize_note", "dedupe_notes",
        "ensure_unique_note_ids", "restrict_notes_to_candidate_quotes",
        "enforce_note_limits", "normalize_notes", "normalize_judgment_fields",
        "all_notes", "note_is_validated", "active_notes",
        "sanitize_style_guide_for_scoring", "normalize_text_for_match",
        "match_quote", "map_quote_to_chunks", "validate_note_evidence",
        "build_l2_prompt", "default_l2_generate", "verify_notes_l2",
        "replace_notes_in_profile", "render_review_fix_feedback",
        "build_judgment_context", "render_global_review_context",
        "build_audit_payload", "build_audit_markdown", "write_judgment_audit",
        "judgment_cache_key",
    ],
    "src.story_graph": [
        "GRAPH_VERSION", "DEFAULT_GRAPH_PATH", "build_story_graph",
        "save_story_graph", "load_story_graph", "build_and_save_story_graph",
        "story_graph_context_for_chapter",
    ],
    "src.artifact_freshness": [
        "EVAL_SCHEMA_VERSION", "chapter_manifest", "chapter_hash_map",
        "profile_notes_hash", "profile_fingerprint", "registry_rows",
        "rows_fingerprint", "decision_db_fingerprint",
        "profile_source_freshness", "graph_freshness", "eval_freshness",
        "load_story_graph_checked", "workflow_source_freshness",
        "decision_source_freshness",
    ],
    "src.story_graph_query": [
        "QUERY_VERSION", "DEFAULT_TOP_K", "DEFAULT_MAX_HOPS",
        "StoryGraphQueryIndex", "query_story_graph",
        "default_story_graph_query_generate", "evaluate_story_graph_query",
        "format_query_result",
    ],
    "src.book_linker": [
        "MANIFEST_SCHEMA_VERSION", "DEFAULT_MANIFEST_PATH",
        "DEFAULT_AUDIT_JSON", "DEFAULT_AUDIT_MD", "build_manifest",
        "write_manifest", "update_manifest_run_evidence",
        "update_manifest_merged", "audit_book_links",
        "format_book_link_audit_md", "write_book_link_audit",
    ],
    "src.pending_backtrack_reconcile": [
        "load_pending_context", "classify_pending_row",
        "classify_pending_snapshot", "pending_report_markdown",
        "audit_pending_backtracks", "apply_pending_backtrack_reconcile",
        "_source_phrase_spans", "_delete_pending_row_if_unchanged",
    ],
    "src.name_only_fastpath": [
        "audit_name_only_fastpath", "apply_name_only_fastpath",
        "audit_completed_name_repair", "apply_completed_name_repair",
        "audit_confirmed_term_drift_repair",
        "apply_confirmed_term_drift_repair",
    ],
    "src.name_authority_audit": [
        "audit_name_authorities",
    ],
    "src.name_authority_align": [
        "ALIGNMENT_SCHEMA_VERSION", "build_name_authority_alignment",
        "align_name_authorities",
    ],
    "src.decision_authority_align": [
        "AUTHORITY_ALIGN_SCHEMA_VERSION", "audit_decision_authorities",
        "apply_decision_authority_alignment",
        "audit_article_shadow_decisions",
        "apply_article_shadow_alias_repairs",
        "audit_locked_target_authority_repairs",
        "apply_locked_target_authority_repairs",
    ],
    "src.term_form_audit": [
        "TERM_FORM_AUDIT_SCHEMA_VERSION", "audit_term_forms",
    ],
    "src.locked_target_authority_audit": [
        "LOCKED_TARGET_AUDIT_SCHEMA_VERSION",
        "audit_locked_target_authorities",
    ],
    "src.term_form_contracts": [
        "TERM_CONTRACT_SCHEMA_VERSION", "DEFAULT_CONTRACT_PATH",
        "build_term_form_contracts", "apply_term_form_contracts",
    ],
    "src.query_gold_set": [
        "BUILDER_VERSION", "DEFAULT_OUTPUT_PATH", "DEFAULT_REPORT_PATH",
        "DEFAULT_MIN_SETUP", "DEFAULT_MIN_ARC", "DEFAULT_MIN_VOICE",
        "DEFAULT_MIN_NEGATIVE", "DEFAULT_MAX_CASES", "build_query_gold_set",
    ],
    "src.setup_payoff_audit": [
        "AUDIT_VERSION", "DEFAULT_TOP_N", "DEFAULT_SELECTION_BATCH",
        "DEFAULT_L2_BATCH", "DEFAULT_AUDIT_PATH", "is_unpaired_setup",
        "build_setup_payoff_audit", "summarize_setup_payoff_audit",
        "build_setup_selection_prompt", "select_setup_payoff_candidates",
        "verify_setup_payoff_selections", "promote_setup_payoff_pairs",
        "default_setup_payoff_audit_generate", "format_setup_payoff_audit_summary",
    ],
    "src.style_profiler": [
        "DEFAULT_PROFILE_PATH", "PROFILE_VERSION", "NEUTRAL_REGISTER",
        "NEUTRAL_PERSONA", "VALID_FOOTNOTE_POLICIES", "VALID_SOURCES",
        "spread_sample_chapters", "load_chapter_samples", "build_profile_prompt",
        "normalize_profile", "heuristic_profile", "parse_profile_response",
        "default_style_profiler_generate", "build_profile",
        "load_chapter_documents", "segment_chapter_text",
        "build_deep_extract_prompt", "parse_deep_extract_response",
        "build_deep_merge_prompt", "parse_deep_merge_response",
        "build_chapter_digests", "derive_profile_digests",
        "build_deep_profile", "profile_to_style_guide", "save_profile",
        "bind_profile_source_inputs", "load_profile", "profile_is_deep",
        "summary_line", "generate_book_profile",
    ],
    "src.recalibrate": [
        "run_recalibrate_critic", "critic_evidence_state",
    ],
    "src.proofread": [
        "SCHEMA_VERSION", "REPORT_NAME", "proofread_book",
        "_scan_text", "_apply_safe", "_ARTIFACT_HEADING_RE",
    ],
    "src.book_repair": [
        "BOOK_REPAIR_SCHEMA_VERSION", "BOOK_REPAIR_REPORT_NAME",
        "apply_book_repairs", "verify_book_repairs",
    ],
    "src.reference_notes": [
        "REFERENCE_NOTES_SCHEMA_VERSION", "REFERENCE_NOTES_MAX_NOTES",
        "REFERENCE_NOTES_JSON",
        "REFERENCE_NOTES_MD", "extract_reference_note_candidates",
        "materialize_reference_notes_text",
        "materialize_reference_notes_outputs",
        "verify_reference_note_evidence",
    ],
    "src.book_surface": [
        "TITLE_CONTRACT_SCHEMA_VERSION", "BOOK_SURFACE_SCHEMA_VERSION",
        "TITLE_CONTRACT_NAME", "SOURCE_GLOSSARY_NAME",
        "SOURCE_GLOSSARY_SCHEMA_VERSION", "SURFACE_REPORT_JSON",
        "SURFACE_REPORT_MD", "extract_title_parts", "load_title_contract",
        "heading_from_contract", "build_title_contract",
        "write_title_contract", "rebuild_title_contract",
        "title_contract_is_current", "build_source_glossary",
        "load_source_glossary", "audit_book_surface",
        "repair_book_surface", "verify_book_surface_report",
    ],
    "src.test_golden_set": ["GoldenSetEvaluator", "_levenshtein_distance", "run_golden_test",
                            "GOLDEN_AB_MATRIX", "_extract_confidence_source",
                            "summarize_golden_results", "recommend_golden_combo", "run_golden_ab",
                            "compare_injection_arms", "_snapshot_sqlite_database",
                            "run_injection_ab",
                            "run_golden_gate"],
    "src.test_memory_pressure": ["get_system_memory", "get_process_memory", "simulate_memory_load", "test_memory_pressure"],
}
# Round 103 P5: 第二个 shim 块 (源散装模块) 也需要保护真实包.
# 旧代码无条件 `_sys_j.modules[_mod] = _m` 覆盖, 当散装模块已加载时
# (例如先 `import src.core.decision_engine` 后再 `import src.translator_agent`),
# 会丢失原模块的 __file__/__loader__ 等属性, 触发 ImportError.
# 规则与上面 src.judges.* 块一致: 真实包已加载时只补 attr, 不覆盖.
for _mod, _attrs in _SRC_SUBMODULES.items():
    _existing = _sys_j.modules.get(_mod)
    if _existing is not None and hasattr(_existing, '__file__') and _existing.__file__:
        # (a) 真实模块已加载 — 不覆盖, 只补充暴露整合脚本中的符号.
        for _a in _attrs:
            if _a in globals() and not hasattr(_existing, _a):
                setattr(_existing, _a, globals()[_a])
    else:
        # (b) 未加载或被占位符 — 创建假 ModuleType 兜底 (单文件部署).
        _m = _types_j.ModuleType(_mod)
        for _a in _attrs:
            if _a in globals():
                setattr(_m, _a, globals()[_a])
        _sys_j.modules[_mod] = _m
# 重新绑定到顶层 import 路径，便于直接 from src.judges.X import Y
from src.judges.typesafe_spec import (NoulAnswer, ChoiceAnswer, ScoreAnswer, CompositeVerdict, Answer)
from src.judges.primitives import (VOICE_DRIFT, REGISTER_MATCH, ENTITY_CONSISTENCY, LITERAL_RESIDUE, SEMANTIC_LOSS, STYLE_COMPLIANCE_SCORE, ALL_PRIMITIVES, build_question_set)
from src.judges.typesafe_backend import (SystemOneBackend, JevBackend, OpenAICompatBackend, MockBackend, FallbackBackend, get_backend)
from src.judges.verdict import (synthesize_verdict, DEFAULT_THRESHOLDS)
from src.judges.judge import (backend_confidence_source, build_state, evaluate_chunk,
                              to_legacy_scores)

# Round 96: compute_cjk_ratio 在文件顶部 inline 定义, 镜像 src/utils/text_match.py, 避免 shim 后的虚拟 src.utils.text_match 包缺失该符号
'''

    return out



def extract_symbol_any(src: str, name: str) -> str:
    """提取顶层常量/函数/类（供 Section 13 镜像区使用）。"""
    seg = extract_constant(src, name)
    if seg:
        return seg
    seg = extract_function(src, name)
    if seg:
        return seg
    return extract_class(src, name)


def build_section_13() -> str:
    """镜像补全区：单体运行需要、但不属于主 Section 提取范围的散装符号（逐字镜像）。

    Round 126: 这些符号此前靠手工镜像进单体（book_lint 另有 sync_book_lint_mirror.py），
    导致 `build_integrated.py --check` 长期失真。现纳入生成器，重建即为完整单体；
    book_lint 的 sync 脚本仍可作校验（--check 幂等）。
    """
    spec = [
        ("utils/llm_adapter.py", [
            "_INLINE_THINK_RE", "_QUOTA_HINT_RE", "_SENSITIVE_HINT_RE", "build_effort_params",
        ]),
        ("utils/text_match.py", [
            "entity_source_name_in_text",
            "entity_source_name_spans", "_entity_boundary_pattern",
        ]),
        ("core/scheduler.py", [
            "_source_term_pattern",
        ]),
        ("core/decision_engine.py", [
            "SEED_ENTITY_VARIANTS", "_CONF_ORDER", "load_entity_variant_seeds", "unify_entity_registry",
            # Round 158: article-led exact-key alias guard (DecisionEngine).
            "_ARTICLE_PREFIX_RE",
            # Round 158: term-phrase alias guard / authority-aware unify winner
            "_EN_GROUP_TERM_WORDS", "_term_compare_key",
            "_decision_translation_authority_keys",
            "_decision_term_phrase_translation_pairs",
            # Round 149: 修复历史 unify 跨人物误合并（清洗脚本复用）
            "_repair_names_related", "repair_false_unify_merges",
            # Round 144: entity alias hygiene（query/reference/pipeline 共用）
            "classify_entity_source_name", "is_proper_entity_alias",
            "alias_attested_in_text",
            "load_decision_alias_targets", "_load_decision_alias_targets",
            "decision_alias_target_canonicals",
            "decision_alias_conflicts_with_owner", "decision_alias_belongs_to_owner",
            "canonical_identity_tokens", "canonical_names_related",
            "canonical_variant_forms_related", "is_cross_person_canonical_variant",
            "filter_entity_variant_names",
            "_shadowed_hard_alias_pairs",
            "_variant_filter_context", "_alias_norm", "ensure_entity_alias_columns",
            "_PERSON_ENTITY_TYPES", "_entity_type_is_person_like", "_canonical_name_index",
            "_en_role_base", "_EN_NON_NAME_COMMON_WORDS",
            # Round 134: 同人归一 / 音译漂移全链路（通用机制，无作品专名）
            "_EN_ROLE_WORDS", "_EN_RELATION_WORDS", "_EN_GENERIC_MODIFIERS", "_EN_DETERMINERS",
            "_ZH_ROLE_WORDS", "_ZH_GENERIC_MODIFIERS", "_ZH_HONORIFIC_SUFFIXES",
            "_NAME_SEP_CHARS", "_NAME_SEP_RE",
            # Round 136: 分量级一致性护栏（语境指称保护）
            "_ZH_REFERENCE_WORDS", "_is_context_reference_word",
            # Round 137: 长公共段漂移扫描（非人名一致性扩展）
            "_ZH_SCAN_EDGE_STOP", "_ZH_ANCHOR_STOP", "_is_cjk_char", "_name_scan_view",
            "_r134_strip_parens", "_en_tokens", "_en_normalize_token",
            "_r134_registry_rows",
            "source_name_is_relational", "source_name_proper_tokens", "source_name_normalized",
            "source_name_generic_keys", "generic_key_is_plain",
            "canonical_is_title_only", "canonical_tokens", "canonical_tokens_with_spans",
            "_lcs_len", "name_char_similarity", "_align_variant_tokens",
            "_longest_common_run", "_split_by_common_run", "_is_one_edit_variant",
            "shared_title_evidence_is_weak",
            "classify_entity_variant", "build_name_unification_maps", "apply_name_unification",
        ]),
        ("agents/critic_agent.py", [
            "_classify_backend_error",
        ]),
        ("judges/primitives.py", [
            "apply_entity_presence_override", "entity_present_in_text",
            "build_entity_question_key_map", "triage_entity_presence",
        ]),
        ("judges/verdict.py", [
            "DEFAULT_SOURCE_PROFILES", "_MAX_WIDENED_ZONE_HIGH", "_SOURCE_MARGIN_CONFIDENCE_KEYS", "_SOURCE_MARGIN_THRESHOLD_KEYS",
            "_apply_source_profile", "normalize_confidence_source",
        ]),
        ("consistency.py", [
            "_NOTE_MARKER_RE", "_is_common_word_variant",
        ]),
        ("pipeline.py", [
            "consolidate_dirty_chapters", "run_final_gate",
        ]),
        ("drift_audit.py", [
            "_SENT_RE", "_LITERARY_RE", "_DIALOGUE_RE", "_CHUNK_NUM_RE",
            "collect_chunk_texts", "chunk_style_metrics", "_mean",
            "_load_profile_guide", "audit_chapter", "jev_window_check",
            "summarize_report",
        ]),
        # Round 130: 单实例守卫（main() 引用，须随 Section 10 一并进入单体）
        ("main.py", [
            "_INSTANCE_LOCK_FD", "_INSTANCE_GUARD_FD", "_MUTATING_COMMANDS", "_SIGINT_WARNED",
            "_default_lock_path", "_guard_lock_path", "_acquire_flock",
            "acquire_instance_lock", "_install_sigint_guard",
            "_command_needs_lock",
        ]),
        ("splitters.py", [
            "CHAPTER_STRUCTURE_FILENAME",
            "_AUDIT_CHAPTER_FLOOR", "_AUDIT_COVERAGE_THRESHOLD", "_AUDIT_MAX_MISSING_SPANS", "_AUDIT_TOC_SCAN_LINES",
            "_AUDIT_TOKEN_RE", "_FALLBACK_BLOCK_TAGS", "_PRIMARY_BLOCK_TAGS", "_VERSE_CLASS_RE",
            "_CHAPTER_TITLE_PATTERNS", "_apply_input_repairs", "_chapter_h1", "_input_prep_cfg", "_prep_key",
            "_VERSE_HEURISTIC_MAX_LINE", "_VERSE_HEURISTIC_MIN_BR", "_VERSE_HEURISTIC_SHORT_RATIO", "_VERSE_TAG_ATTR",
            "_audit_tokens_with_pos", "_audit_whitelist_spans", "_block_element_text", "_build_verse_manifest",
            "_check_title_present", "_el_verse_tag", "_epub_clean_html_text_ex", "_epub_extract_title",
            "_epub_oracle_text", "_extract_block_text", "_fallback_already_represented", "_mark_verse_elements",
            "_epub_toc_path_index", "_build_chapter_structure_manifest",
            "_audit_chapter_structure", "run_conversion_audit",
        ]),
        ("verse.py", [
            "CHUNK_TAGS_VERSION", "VERSE_MANIFEST_VERSION", "_DEFAULT_VERSE_CONFIG", "_block_lines_in_range",
            "_longest_short_line_run", "_max_line_repeat", "_normalized_index", "blocks_for_span",
            "build_chapter_tags", "build_verse_note", "fragments_for_chunk", "fragments_from_manifest",
            "load_chunk_tags", "load_verse_manifest", "locate_chunk_spans", "normalize_whitespace",
            "save_chunk_tags", "save_verse_manifest", "verse_config", "verse_lint",
        ]),
        ("book_lint.py", [
            "_BOLD_LEAD_RE", "_BRACKET_DEF_RE", "_CHAPTER_HEAD_RE", "_DANGLING_RE",
            "_FOOTNOTE_HEADER_RE", "_FRONTMATTER_LINE_RE", "_FRONTMATTER_RESIDUE_RES", "_MACHINE_FN_ID_RE",
            "_MD_DEF_RE", "_MD_REF_RE", "_META_TOKENS",
            "_NOTE_DUP_RATIO", "_NOTE_DUP_RATIO_HARD", "_NOTE_LABEL_RE", "_NOTE_TITLE_END_RE",
            "_NOTE_TITLE_RE", "_NUM_DEF_RE", "_NUM_DEF_START_RE", "_PAREN_DEF_RE",
            "_QUOTED_TERM_RE", "_SEP_LINE_RE", "_SUPER", "_SUP_DEF_RE",
            "_SUP_REF_RE", "_TR_BLOCK_RE", "_PART_HEAD_RE", "_HEADING_STYLE_RE",
            "_LEADING_TITLE_SEP_RE",
            "_NOTE_MERGE_STOP", "_audit_text", "_book_style_config",
            "_BOOK_GENERIC_TITLE_RE", "_BOOK_NON_TITLE_RE", "_BOOK_FILENAME_MAX",
            "_natural_name_key", "_clean_book_title", "_safe_book_filename",
            "_book_config_for_root", "_profile_title_zh", "_title_from_headings",
            "_infer_title_zh", "book_title_zh", "resolve_book_output_path",
            "_chapter_dup_notes", "_chapter_note_dupes", "_def_key", "_find_finals",
            "_group_title_units", "_note_anchor_stop", "_note_candidates", "_note_is_dup",
            "_note_key", "_note_merge_key", "_note_key_parts",
            "_note_mentions_alias", "_note_keys_compatible",
            "_note_norm", "_note_terms", "_scan_lines", "_split_h1_sections",
            "chapter_heading", "finalize_outputs", "lint_book", "lint_texts",
            "_normalize_chapter_notes_once", "normalize_chapter_notes",
            "normalize_final_style", "normalize_notes_document", "notes_normalize_outputs",
            "postprocess_chunk_text", "sup_run_to_int",
        ]),
    ]
    out = section_comment("13", "镜像补全区（book_lint / verse / 拆分器与判据辅助）")
    missing = []
    for rel, names in spec:
        src = load_module(rel)
        for name in names:
            seg = extract_symbol_any(src, name)
            if not seg:
                missing.append(f"{rel}:{name}")
                continue
            out += seg.rstrip("\n") + "\n\n\n"
    if missing:
        raise SystemExit(f"❌ Section 13 镜像缺源: {missing}")
    # Round 131: judgment/story/profile are one coherent dependency chain.
    # Inline all three top-level definitions verbatim (their imports are stripped
    # by load_module); runtime cross-module imports are satisfied by the shim
    # below.  Keeping whole modules avoids another hand-maintained symbol list.
    out += section_comment("13.6", "Round 131 全书判断层 / 故事图 / 深读剖面")
    for rel in ("task_logging.py", "usage_ledger.py", "inflight_recovery.py", "judgment_layer.py",
                "artifact_freshness.py", "story_graph.py", "story_graph_query.py",
                "book_linker.py", "pending_backtrack_reconcile.py",
                "name_only_fastpath.py", "name_authority_audit.py",
                "name_authority_align.py",
                "decision_authority_align.py",
                "term_form_audit.py",
                "locked_target_authority_audit.py",
                "term_form_contracts.py",
                "setup_payoff_audit.py",
                "style_profiler.py", "query_gold_set.py", "recalibrate.py",
                "proofread.py", "book_repair.py", "reference_notes.py",
                "book_surface.py",
                "judges/pairwise.py", "decision_target_authority_repair.py"):
        body = load_module(rel).strip("\n")
        if not body:
            raise SystemExit(f"❌ Section 13.6 空模块: {rel}")
        out += body + "\n\n\n"
    # typesafe 异常分类用导入块（src/agents/critic_agent.py 逐字镜像；
    # 单文件部署无 src 包时走 except 分支，靠异常名字字符串兜底分类）
    out += r'''
try:
    from typesafe_sdk import (
        TypeSafeError,
        TypeSafeAPIConnectionError,
        TypeSafeAPITimeoutError,
        TypeSafeAuthenticationError,
        TypeSafeRateLimitError,
        TypeSafeBadRequestError,
        TypeSafeAPIResponseValidationError,  # 注：实际 SDK 类名带 "API" 前缀
        TypeSafeAPIError,
    )
    _TYPESAFE_EXC_AVAILABLE = True
except ImportError:
    _TYPESAFE_EXC_AVAILABLE = False
    TypeSafeError = TypeSafeAPIConnectionError = TypeSafeAPITimeoutError = Exception  # type: ignore
    TypeSafeAuthenticationError = TypeSafeRateLimitError = TypeSafeBadRequestError = Exception  # type: ignore
    TypeSafeAPIResponseValidationError = TypeSafeAPIError = Exception
''' + "\n\n\n"
    return out


def build_section_12() -> str:
    """统一入口点（detect_input_format / split_input_to_chapters）+ 真实模块同步块。

    Round 126: 与单体逐字一致（含 R104 P5 的 shim namespace 适配与 R103 P7 的
    TaskState/TaskScheduler/_cjk_ratio_cache 真实实现同步块 —— 后者必须在 shim 之后执行，
    否则 repo 模式下 monolith.TaskScheduler 身份与 src.core.scheduler 不一致）。
    """
    return r'''
# Section 12 — 统一入口点 (split_input_to_chapters)
# ────────────────────────────────────────────────────────────────────

def detect_input_format(file_path: str) -> str:
    """根据文件扩展名自动检测输入格式"""
    suffix = Path(file_path).suffix.lower()
    # R104 P5: 走 src.main namespace 取 shim 注入的 table, 而不是裸名
    # (monolith 内联不再维护 _INPUT_FORMAT_TABLE, 避免与散装组件相撞).
    _fmt_table = getattr(sys.modules.get("src.main"), "_INPUT_FORMAT_TABLE", None) or {}
    fmt = _fmt_table.get(suffix)
    if fmt is None:
        raise ValueError(
            f"无法识别输入格式: {file_path}\n"
            f"支持的扩展名: {list(_fmt_table.keys())}"
        )
    return fmt


def split_input_to_chapters(
    input_path: str,
    output_dir: str,
    input_format: str = 'auto',
    target_chars: int = 5000,
    min_chars: int = 1000,
) -> list:
    """
    统一入口：根据输入格式自动选择 Splitter 并切分章节。

    参数:
      input_path: 输入文件路径（EPUB / TXT / MD）
      output_dir: 输出目录（将生成 chXX.md）
      input_format: 'auto' | 'epub' | 'txt' | 'md'
      target_chars: TXT/MD 均分模式下的目标章节字数
      min_chars: 短于此字数的章节会被合并

    返回:
      生成的章节文件路径列表（仅 stdout，方便 mapfile 捕获）

    仅输出文件路径到 stdout，日志走 stderr。
    """
    if input_format == 'auto':
        input_format = detect_input_format(input_path)

    # P4-10: 依赖预检 — EPUB 格式在构造 splitter 前检查依赖，避免 RuntimeError 滞后
    # R104 P5: 走 src.splitters namespace 取 shim 注入的常量, 避免裸名 NameError
    if input_format == 'epub':
        _epub_deps_ok = getattr(sys.modules.get("src.splitters"), "_EPUB_DEPS_OK", True)
        if not _epub_deps_ok:
            raise RuntimeError(
                f"❌ 缺少 EPUB 解析依赖: {_EPUB_DEPS_ERROR}\n"
                "   请先安装: pip install ebooklib beautifulsoup4 lxml"
            )
        splitter = EpubSplitter(input_path, output_dir)
    elif input_format == 'txt':
        splitter = TextSplitter(input_path, output_dir, target_chars, min_chars)
    elif input_format == 'md':
        splitter = MdSplitter(input_path, output_dir, target_chars, min_chars)
    else:
        raise ValueError(f"不支持的格式: {input_format}")

    splitter.chapters = splitter.split()
    _audit = getattr(splitter, "audit_result", None) or {}
    if _audit and _audit.get("ok") is False:
        _splitter_log_err(
            f"转换完整性审计未通过（覆盖率 {_audit.get('overall', 0.0) * 100:.3f}%），"
            f"已中止；报告: {_audit.get('report_path')}")
        sys.exit(1)
    generated = splitter.write_files()

    # 汇总信息（stderr）
    _splitter_log_ok(f"完成！共生成 {len(generated)} 个章节文件")
    _splitter_log_info("下一步：")
    for f in generated[:5]:
        ch_id = Path(f).stem
        # P0-3: 根据 __package__ 自适应提示命令（单文件部署 vs python -m）
        if __package__:
            _cmd_prefix = f"python -m {__package__}"
        else:
            _cmd_prefix = "python translator_agent.py"
        _splitter_log_info(f"     {_cmd_prefix} init --chapter {ch_id} --force")
        _splitter_log_info(f"     {_cmd_prefix} pipeline --chapter {ch_id}")
    if len(generated) > 5:
        _splitter_log_info(f"     ... (共 {len(generated)} 章)")

    # 章节路径输出到 stdout（供 mapfile / shell 脚本捕获）
    for f in generated:
        print(f)
    return generated


# Round 103 P7: 同步 src.core.scheduler 的 TaskState/TaskScheduler/VALID_TRANSITIONS
# 到本模块 globals. 解决 test_round96_p2_raw_cjk_gate 等测试期望 enum 身份相等.
# `from src.translator_agent import TranslationPipeline` 后调用 pipeline._process_*
# 使用的 TaskState 与 `from src.core.scheduler import TaskState` 是同一 enum 实例.
# 单文件部署模式 (src.* 不在 path) 走 except 分支, 保留内联定义.
# R104 P2 修复: shim 先于本块执行, 已把 src.core.scheduler 写进 sys.modules (假模块,
# __file__=None). 此处先 pop 假模块再 import, 才能拿到真实的 src.core.scheduler,
# 否则 sync 命中不了 (fake.__file__ is None), 保留 monolith 内联定义, 身份与真实 enum 不一致.
try:
    # R104 P3 修复: 父包 src.core 是 shim 占位 (__path__=[]), 必须先清掉 src.core 才能
    # import src.core.scheduler 找到真实文件. R104 P7 修正: 之前版本用宽口径
    # `for _k in list(sys.modules): if src.* and __file__ is None: pop`, 把 shim
    # 同批次创建的 src.main / src.splitters / src.utils 等假父包也清掉, 导致
    # `python -m src.translator_agent split` 报 "无法识别输入格式" (src.main
    # 没了, shim 没补回去). 改为只 pop 自己依赖的父包.
    if "src.core" in sys.modules and getattr(sys.modules.get("src.core"), "__file__", None) is None:
        sys.modules.pop("src.core", None)
    if "src.core.scheduler" in sys.modules and getattr(sys.modules.get("src.core.scheduler"), "__file__", None) is None:
        sys.modules.pop("src.core.scheduler", None)
    import src.core.scheduler as _real_sched
    if getattr(_real_sched, "__file__", None):
        TaskState = _real_sched.TaskState
        TaskScheduler = _real_sched.TaskScheduler
        VALID_TRANSITIONS = _real_sched.VALID_TRANSITIONS
except (ImportError, AttributeError):
    pass

# Round 103 P7: 同步 _cjk_ratio_cache, 让 monolith reset_cjk_ratio_cache()
# 清的是散装 src.utils.text_match._cjk_ratio_cache 同一个 dict. 否则
# test_round102_compute_cjk_ratio_cache::test_pipeline_reset_clears_module_cache
# 等测试 import _cjk_ratio_cache (来自 src.utils.text_match) 后断言清空,
# 但 monolith 清的是自己 globals 里的副本, 真实 dict 不变.
# R104 P2 修复: shim 先于本块执行, 已把 src.utils.text_match 写进 sys.modules (假模块,
# __file__=None). 此处先 pop 假模块再 import, 才能拿到真实的 src.utils.text_match,
# 让 monolith._cjk_ratio_cache 与真实 _cjk_ratio_cache 是同一 dict (is 关系).
try:
    # R104 P3 + R104 P7: 只 pop 自己依赖的父包 src.utils (而非所有 src.*),
    # 避免误删 shim 同批次创建的 src.main / src.splitters 等假父包.
    if "src.utils" in sys.modules and getattr(sys.modules.get("src.utils"), "__file__", None) is None:
        sys.modules.pop("src.utils", None)
    if "src.utils.text_match" in sys.modules and getattr(sys.modules.get("src.utils.text_match"), "__file__", None) is None:
        sys.modules.pop("src.utils.text_match", None)
    import src.utils.text_match as _real_text_match
    if getattr(_real_text_match, "__file__", None):
        _cjk_ratio_cache = _real_text_match._cjk_ratio_cache
        _CJK_RATIO_CACHE_MAX = _real_text_match._CJK_RATIO_CACHE_MAX
except (ImportError, AttributeError):
    pass
'''


# ========================================
# 主流程
# ========================================
def build() -> str:
    parts = [HEADER]
    parts.append(build_section_1())
    parts.append(build_section_2())
    parts.append(build_section_3())
    parts.append(build_section_4())
    parts.append(build_section_5())
    parts.append(build_section_5b())
    parts.append(build_section_6())
    parts.append(build_section_6b())
    parts.append(build_section_7())
    parts.append(build_section_8())
    parts.append(build_section_9())
    parts.append(build_section_10())
    parts.append(build_section_11())
    parts.append(build_section_11_5())
    parts.append(build_section_13())
    parts.append(build_section_11_6())
    parts.append(build_section_12())
    parts.append('\n')
    parts.append('if __name__ == "__main__":')
    parts.append('    main()')
    
    return "\n".join(parts)


_MODULE_DUNDERS = {
    "__builtins__", "__cached__", "__doc__", "__file__", "__loader__",
    "__name__", "__package__", "__spec__",
}

# ``__all__`` is export metadata, not a runtime call target.  Multiple
# assignments are still flattened, but they cannot change which helper a
# function resolves at call time.  Keep this exception explicit and narrow.
_COLLISION_EXEMPT_NAMES = {"__all__"}


def _top_level_symbols(source: str) -> dict[str, list[dict]]:
    """Collect executable top-level definitions for collision checks.

    ``symtable`` answers "is this name bound somewhere?" but deliberately does
    not answer "was an earlier binding silently replaced?".  That distinction
    matters in the integrated snapshot because every module shares one module
    global namespace.
    """
    tree = ast.parse(source, filename=str(OUTPUT))
    # ``ast.get_source_segment`` re-splits the whole source for every node on
    # Python 3.10.  With more than a thousand top-level definitions that turns
    # validation into O(n²) and made ``--output`` exceed its 120s test budget.
    # A single line table is enough for the diagnostic first line.
    source_lines = source.splitlines()
    found: dict[str, list[dict]] = {}

    for node in tree.body:
        entries: list[tuple[str, str]] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            entries.append((node.name, type(node).__name__))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    entries.append((target.id, "Assign"))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            entries.append((node.target.id, "AnnAssign"))
        if not entries:
            continue
        line_number = int(getattr(node, "lineno", 0) or 0)
        first_line = ""
        if 1 <= line_number <= len(source_lines):
            first_line = source_lines[line_number - 1].strip()[:120]
        # AST dump ignores formatting/comments but preserves executable shape:
        # signatures, constants, branches, calls and assignments.  Identical
        # dumps are safe to flatten; different dumps are a collision.
        signature = ast.dump(node, include_attributes=False)
        for name, kind in entries:
            found.setdefault(name, []).append({
                "kind": kind,
                "line": line_number,
                "signature": signature,
                "first_line": first_line,
            })
    return found


def find_top_level_collisions(source: str) -> tuple[list[dict], list[dict]]:
    """Return (different-implementation collisions, identical duplicates).

    A collision means the same top-level name is defined by more than one
    statement with a different AST shape.  Python keeps the last definition;
    earlier functions that resolve that name through globals silently see the
    later implementation.  Exact duplicates are benign for runtime semantics
    (their source is identical) and are reported separately for visibility.
    """
    collisions: list[dict] = []
    identical: list[dict] = []
    for name, entries in sorted(_top_level_symbols(source).items()):
        if len(entries) < 2 or name in _COLLISION_EXEMPT_NAMES:
            continue
        signatures = {entry["signature"] for entry in entries}
        item = {"name": name, "entries": entries}
        if len(signatures) == 1:
            identical.append(item)
        else:
            collisions.append(item)
    return collisions, identical


def find_undefined_globals(source: str) -> list[tuple[str, str]]:
    """Return global names referenced by *source* but never defined/imported.

    The integrated snapshot is assembled from hand-maintained symbol lists.
    ``compile()`` only proves syntax; it does not prove that every name used
    inside a function exists at runtime.  ``symtable`` lets us check the exact
    failure class that produced Round 154's ``importlib``,
    ``_snapshot_sqlite_database`` and ``backend_confidence_source`` gaps.
    """
    table = symtable.symtable(source, str(OUTPUT), "exec")
    known = {
        symbol.get_name()
        for symbol in table.get_symbols()
        if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
    }
    known |= _MODULE_DUNDERS
    known |= set(dir(builtins))

    missing: dict[str, set[str]] = {}

    def walk(node: symtable.SymbolTable) -> None:
        for symbol in node.get_symbols():
            if (symbol.is_referenced() and symbol.is_global()
                    and symbol.get_name() not in known):
                missing.setdefault(symbol.get_name(), set()).add(node.get_name())
        for child in node.get_children():
            walk(child)

    walk(table)
    return sorted(
        (name, ", ".join(sorted(contexts)[:5]))
        for name, contexts in missing.items()
    )


def _shimmed_src_modules(source: str) -> set[str]:
    """Return every generated shim key that names a ``src.*`` module.

    The snapshot has two shim tables: the main ``_SRC_SUBMODULES`` mapping and
    a separate ``src.judges.*`` compatibility table iterated inline.  Scanning
    only the first produced false-positive warnings for modules the second
    table already exposes.
    """
    tree = ast.parse(source, filename=str(OUTPUT))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key in node.keys:
            if (isinstance(key, ast.Constant) and isinstance(key.value, str)
                    and key.value.startswith("src.")):
                modules.add(key.value)
    return modules


def _shimmed_src_symbols(source: str) -> dict[str, set[str]]:
    """Return ``module -> exported symbols`` for every generated shim table.

    ``_shimmed_src_modules`` only proves that a module key exists.  A module
    entry can still omit a function that a function-local ``from src.X import
    name`` needs; in standalone mode that becomes an ImportError even though
    the module itself is registered.  Parse every ``src.*`` dict whose value is
    a literal list/tuple/set and collect the declared symbols.
    """
    tree = ast.parse(source, filename=str(OUTPUT))
    symbols: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if not (isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and key.value.startswith("src.")):
                continue
            if not isinstance(value, (ast.List, ast.Tuple, ast.Set)):
                continue
            for item in value.elts:
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    symbols.setdefault(key.value, set()).add(item.value)
    return symbols


def _top_level_global_names(source: str) -> set[str]:
    """Return module-level names defined or imported by the snapshot."""
    tree = ast.parse(source, filename=str(OUTPUT))
    names: set[str] = set()

    def _add_target(target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                _add_target(element)
        elif isinstance(target, ast.Starred):
            _add_target(target.value)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                _add_target(target)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            _add_target(node.target)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
    return names


def find_uncovered_lazy_src_symbols(
    source: str,
) -> list[tuple[str, str, int, bool]]:
    """Find function-local imports missing from a registered module's shim.

    Returns ``(module, symbol, line, is_global)``.  ``is_global`` means the
    symbol is already defined at snapshot module level, so the shim *could*
    expose it and its absence is a real standalone ImportError.  Symbols that
    are absent from both the shim and module globals are reported separately:
    they are usually guarded by an ``except ImportError`` fallback and must not
    fail an otherwise valid build.
    """
    shimmed = _shimmed_src_symbols(source)
    globals_ = _top_level_global_names(source)
    hits: set[tuple[str, str, int, bool]] = set()

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.function_depth = 0

        def _visit_function(self, node: ast.AST) -> None:
            self.function_depth += 1
            self.generic_visit(node)
            self.function_depth -= 1

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._visit_function(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._visit_function(node)

        def visit_Lambda(self, node: ast.Lambda) -> None:
            self._visit_function(node)

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            if (self.function_depth <= 0 or not node.module
                    or node.level or not node.module.startswith("src.")):
                return
            module = node.module
            exported = shimmed.get(module)
            if exported is None:
                # Module-level coverage is reported by
                # find_uncovered_lazy_src_imports; do not duplicate it here.
                return
            for alias in node.names:
                if alias.name == "*" or alias.name in exported:
                    continue
                hits.add((module, alias.name, int(node.lineno or 0),
                          alias.name in globals_))
            self.generic_visit(node)

    _Visitor().visit(ast.parse(source, filename=str(OUTPUT)))
    return sorted(hits, key=lambda item: (item[2], item[0], item[1]))


def find_uncovered_lazy_src_imports(source: str) -> list[tuple[str, int]]:
    """Find function-local ``from src.X import ...`` modules without a shim.

    ``find_undefined_globals`` proves that the imported *name* is syntactically
    bound; it cannot prove that the source module is available when the
    generated snapshot runs without the repository's ``src/`` package.  This
    scanner closes that blind spot without pretending the audit snapshot is a
    standalone deployment.  Results are advisory in ``validate_generated``.
    """
    shimmed = _shimmed_src_modules(source)
    hits: set[tuple[str, int]] = set()

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.function_depth = 0

        def _visit_function(self, node: ast.AST) -> None:
            self.function_depth += 1
            self.generic_visit(node)
            self.function_depth -= 1

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._visit_function(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._visit_function(node)

        def visit_Lambda(self, node: ast.Lambda) -> None:
            self._visit_function(node)

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            if self.function_depth <= 0 or not node.module:
                return
            modules: set[str] = set()
            if node.module.startswith("src."):
                modules.add(node.module)
            elif node.module == "src":
                modules.update(f"src.{alias.name}" for alias in node.names
                               if alias.name != "*")
            for module in modules:
                if module not in shimmed:
                    hits.add((module, int(getattr(node, "lineno", 0) or 0)))
            self.generic_visit(node)

    _Visitor().visit(ast.parse(source, filename=str(OUTPUT)))
    return sorted(hits, key=lambda item: (item[1], item[0]))


def validate_generated(source: str, verbose: bool = True) -> bool:
    """Fail closed when the snapshot has unresolved names or symbol collisions."""
    ok = True
    collisions, identical = find_top_level_collisions(source)
    if collisions:
        ok = False
        print(f"❌ 顶层符号冲突: {len(collisions)} 组（后定义会覆盖前定义）",
              file=sys.stderr)
        for item in collisions[:20]:
            entries = item["entries"]
            locations = ", ".join(
                f"L{entry['line']} {entry['kind']}" for entry in entries)
            print(f"   - {item['name']}: {locations}", file=sys.stderr)
            for entry in entries:
                print(f"       L{entry['line']}: {entry['first_line']}",
                      file=sys.stderr)
    elif verbose:
        print(f"✅ 顶层符号冲突: 0 组（{len(identical)} 组完全重复）")

    missing = find_undefined_globals(source)
    if not missing:
        if verbose:
            print("✅ 自由名完整性: 0 缺失")
    else:
        ok = False
        print(f"❌ 自由名完整性: {len(missing)} 个未定义全局名", file=sys.stderr)
        for name, contexts in missing[:20]:
            print(f"   - {name} ← {contexts}", file=sys.stderr)

    lazy_uncovered = find_uncovered_lazy_src_imports(source)
    if lazy_uncovered:
        print(
            f"⚠️ 单体快照惰性 src.* 导入覆盖: {len(lazy_uncovered)} 处未注册 shim；"
            "这些路径仅在带 src/ 的仓库模式或已内联依赖时可用",
            file=sys.stderr,
        )
        for module, line in lazy_uncovered[:20]:
            print(f"   - L{line}: {module}", file=sys.stderr)
    elif verbose:
        print("✅ 单体快照惰性 src.* 导入: 全部有 shim")

    symbol_gaps = find_uncovered_lazy_src_symbols(source)
    hard_symbol_gaps = [item for item in symbol_gaps if item[3]]
    soft_symbol_gaps = [item for item in symbol_gaps if not item[3]]
    if hard_symbol_gaps:
        ok = False
        print(
            f"❌ 单体快照惰性 src.* 符号 shim 缺口: {len(hard_symbol_gaps)} 处"
            "（符号已在单体全局定义，但对应模块 shim 未注册；standalone 会 ImportError）",
            file=sys.stderr,
        )
        for module, symbol, line, _is_global in hard_symbol_gaps[:20]:
            print(f"   - L{line}: from {module} import {symbol}", file=sys.stderr)
    if soft_symbol_gaps:
        print(
            f"⚠️ 单体快照惰性 src.* 符号: {len(soft_symbol_gaps)} 处符号缺席；"
            "调用处必须自带 ImportError fallback",
            file=sys.stderr,
        )
        for module, symbol, line, _is_global in soft_symbol_gaps[:20]:
            print(f"   - L{line}: from {module} import {symbol}", file=sys.stderr)
    if not hard_symbol_gaps and not soft_symbol_gaps and verbose:
        print("✅ 单体快照惰性 src.* 符号 shim: 全部覆盖")
    return ok


def main():
    parser = argparse.ArgumentParser(description="SagaTrans 整合脚本构建器")
    parser.add_argument("--check", action="store_true", help="只检查是否一致，不写入文件")
    parser.add_argument("--output", action="store_true", help="输出到 stdout 而非文件")
    args = parser.parse_args()
    
    generated = build()
    valid = validate_generated(generated, verbose=not args.output)
    
    if args.output:
        sys.stdout.write(generated)
        return 0 if valid else 1
    
    if args.check:
        if OUTPUT.exists():
            existing = OUTPUT.read_text(encoding="utf-8")
            if existing == generated:
                if valid:
                    print(f"✅ {OUTPUT.name} 与散装一致（{len(generated.splitlines())} 行）")
                    return 0
                return 1
            else:
                print(f"❌ {OUTPUT.name} 与散装不一致")
                print(f"   当前: {len(existing.splitlines())} 行")
                print(f"   应生成: {len(generated.splitlines())} 行")
                return 1
        else:
            print(f"❌ {OUTPUT} 不存在")
            return 1
    
    if not valid:
        print("❌ 拒绝写入存在未定义全局名的整合脚本")
        return 1
    # Publish the snapshot atomically.  A long-running production driver may
    # launch the next chapter subprocess while this rebuild is in progress;
    # an in-place write would expose a partially generated module.
    temporary = OUTPUT.with_name(OUTPUT.name + ".tmp")
    temporary.write_text(generated, encoding="utf-8")
    os.replace(str(temporary), str(OUTPUT))
    print(f"✅ {OUTPUT.name} 已重新生成（{len(generated.splitlines())} 行 / {len(generated):,} 字符）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
