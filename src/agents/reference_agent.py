"""
ReferenceAgent — 典故考据 + 实体识别 Agent

源：原整合脚本 §6 中的 ReferenceAgent 类。
职责：
  1. 识别原文中的文学典故、宗教隐喻、神话引用、历史名词
  2. 识别本片段中的人物 / 地点实体
  3. 写入 Decision DB（REFERENCE 级决策）
  4. 增量登记实体到 entity_registry
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import config as _config
from src.utils.llm_adapter import (
    CompletionBudgetExhaustedError,
    ReasoningExhaustedError,
    get_llm_client_for_task,
    get_role_model_name,
    robust_json_loads,
)
from src.usage_ledger import usage_scope
from src.core.decision_engine import (
    DecisionEngine,
    DecisionLevel,
    alias_attested_in_text,
    canonical_is_title_only,
    classify_entity_source_name,
    decision_alias_belongs_to_owner,
    decision_alias_conflicts_with_owner,
    load_decision_alias_targets,
)
from src.core.scheduler import TaskScheduler


def _levenshtein_distance(s1: str, s2: str) -> int:
    """计算两个字符串的 Levenshtein 编辑距离（手写，无外部依赖）。与单体版逐字一致。"""
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if len(s2) == 0:
        return len(s1)
    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]


class ReferenceAgent:
    ARTIFACT_SCHEMA_VERSION = 1
    CONFIRM_SUMMARY_NAME = "reference_confirmation_status.json"

    def __init__(self, decision_engine: DecisionEngine, chapter_id: str = None,
                 artifact_root: Optional[Path] = None):
        self.llm = get_llm_client_for_task("reference_extraction")
        self.role = _config.get_task_role("reference_extraction")
        self.db = decision_engine
        self.chapter_id = chapter_id
        self.artifact_root = Path(artifact_root) if artifact_root else None
        # Per-process circuit breaker: sparse one-off reasoning overruns should
        # only pay the downgrade tax once; a systemic provider phase must not
        # burn 30k tokens on every chunk before falling back to no-thinking.
        self._confirm_reasoning_failures = 0
        self._confirm_force_no_thinking = False
        # 获取 scheduler 用于全库扫描
        self._scheduler = decision_engine._scheduler_factory() if decision_engine._scheduler_factory else None

    @staticmethod
    def _reference_decision_level(ref: Dict[str, Any]) -> DecisionLevel:
        """Classify an extracted reference by how hard its surface form is.

        ``RETAIN_AND_ANNOTATE`` / transliteration entries and capitalised
        proper titles are terminology: future chunks should inherit the exact
        form.  Generic lower-case literary phrases (``shadows``, ``cells``)
        stay references, whose prompt treatment is advisory and never forces a
        historical chunk to re-translate on a synonym.
        """
        source = str(ref.get("source_text") or "").strip()
        strategy = str(ref.get("strategy") or "").strip().upper()
        if strategy in {"RETAIN_AND_ANNOTATE", "TRANSLITERATION", "TERMINOLOGY"}:
            return DecisionLevel.TERMINOLOGY
        if source and not re.search(r"[“”\"‘’]", source):
            tokens = re.findall(r"[A-Za-z0-9]+", source)
            if tokens and any(token and token[0].isupper() for token in tokens):
                return DecisionLevel.TERMINOLOGY
        return DecisionLevel.REFERENCE

    def _find_chunks_containing(self, source_text: str) -> List[str]:
        """从 workflow DB 全文搜索包含 source_text 的 chunk_id。

        范围由 decision_engine.backtrack_scope 控制：
          - book（默认）：全书扫描
          - chapter：仅当前章节
        """
        if not self._scheduler:
            return []
        try:
            de_cfg = _config.decision_engine if hasattr(_config, "decision_engine") else {}
            scope = (de_cfg.get("backtrack_scope") or "book").lower()
            max_aff = int(de_cfg.get("max_affected_chunks_per_decision", 50) or 50)
            chapter_id = self.chapter_id if scope == "chapter" else None
            if scope == "chapter" and not self.chapter_id:
                return []
            return self._scheduler.find_chunks_containing(
                source_text, chapter_id=chapter_id, limit=max_aff if max_aff > 0 else None
            )
        except Exception as e:
            print(f"⚠️ [ReferenceAgent] 扫描受影响 chunk 失败: {e}")
            return []

    # ── Reference artifacts / bounded confirmation recovery ─────────────

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().isoformat(timespec="seconds")

    @staticmethod
    def _sha256_text(text: str) -> str:
        return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()

    def _project_root(self) -> Path:
        artifact_root = getattr(self, "artifact_root", None)
        if artifact_root is not None:
            return Path(artifact_root).resolve().parent
        here = Path(__file__).resolve()
        for parent in here.parents:
            if (parent / "config.yaml").exists():
                return parent
        # src/agents/reference_agent.py -> project root; src/translator_agent.py
        # -> project root.  The fallback is only for unusual embedded layouts.
        return here.parent.parent.parent if here.parent.name == "agents" else here.parent.parent

    def _artifact_output_root(self) -> Path:
        artifact_root = getattr(self, "artifact_root", None)
        if artifact_root is not None:
            return Path(artifact_root)
        return self._project_root() / "output"

    def _artifact_enabled(self) -> bool:
        # Tests must opt in with an explicit artifact_root; production and the
        # real pipeline always write the audit trail.
        if getattr(self, "artifact_root", None) is not None:
            return True
        return not bool(os.environ.get("PYTEST_CURRENT_TEST"))

    def _artifact_paths(self, chunk_id: str) -> Tuple[Path, Path, Path]:
        chapter = str(self.chapter_id or chunk_id.split("_chunk", 1)[0])
        out_dir = self._artifact_output_root() / chapter
        recall = out_dir / f"{chunk_id}_reference_recall.json"
        confirm = out_dir / f"{chunk_id}_reference_confirm.json"
        return out_dir, recall, confirm

    def _atomic_json(self, path: Path, payload: Any) -> bool:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
            return True
        except Exception as exc:
            print(f"⚠️ [Reference Agent] 制品写入失败 {path}: {exc}", file=sys.stderr)
            return False

    @staticmethod
    def _read_json(path: Path) -> Dict[str, Any]:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _persist_recall_artifact(
        self,
        chunk_id: str,
        source_text: str,
        data: Dict[str, Any],
        *,
        model_name: str,
        params: Dict[str, Any],
    ) -> Optional[Path]:
        if not self._artifact_enabled():
            return None
        _out_dir, recall_path, _confirm_path = self._artifact_paths(chunk_id)
        payload = {
            "schema_version": self.ARTIFACT_SCHEMA_VERSION,
            "chunk_id": chunk_id,
            "chapter_id": str(self.chapter_id or chunk_id.split("_chunk", 1)[0]),
            "status": "recall_ready",
            "created_at": self._now_iso(),
            "source_sha256": self._sha256_text(source_text),
            "source_chars": len(source_text or ""),
            "source_text": source_text,
            "generation": {
                "model": model_name,
                "effort": params.get("effort"),
                "max_tokens": params.get("max_tokens"),
                "temperature": params.get("temperature"),
                "finish_reason": getattr(self.llm, "last_finish_reason", ""),
                "reasoning_chars": getattr(self.llm, "last_reasoning_chars", 0),
                "content_chars": getattr(self.llm, "last_content_chars", 0),
            },
            "data": data,
        }
        return recall_path if self._atomic_json(recall_path, payload) else None

    def _update_confirm_summary(self, chunk_id: str, status: str,
                                attempts: List[Dict[str, Any]],
                                model_name: str,
                                recall_path: Optional[Path],
                                confirm_path: Optional[Path]) -> None:
        summary_path = self._artifact_output_root() / self.CONFIRM_SUMMARY_NAME
        summary = self._read_json(summary_path)
        if summary.get("schema_version") != self.ARTIFACT_SCHEMA_VERSION:
            summary = {
                "schema_version": self.ARTIFACT_SCHEMA_VERSION,
                "generated_at": self._now_iso(),
                "chunks": {},
            }
        chunks = summary.setdefault("chunks", {})
        chunks[str(chunk_id)] = {
            "chapter_id": str(self.chapter_id or chunk_id.split("_chunk", 1)[0]),
            "status": status,
            "model": model_name,
            "attempts": attempts,
            "updated_at": self._now_iso(),
            "recall_path": str(recall_path) if recall_path else "",
            "confirm_path": str(confirm_path) if confirm_path else "",
        }
        summary["generated_at"] = self._now_iso()
        self._atomic_json(summary_path, summary)

    def _persist_confirm_artifact(
        self,
        chunk_id: str,
        source_text: str,
        recall_data: Dict[str, Any],
        *,
        status: str,
        attempts: List[Dict[str, Any]],
        data: Optional[Dict[str, Any]],
        model_name: str,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self._artifact_enabled():
            return
        _out_dir, recall_path, confirm_path = self._artifact_paths(chunk_id)
        payload = {
            "schema_version": self.ARTIFACT_SCHEMA_VERSION,
            "chunk_id": chunk_id,
            "chapter_id": str(self.chapter_id or chunk_id.split("_chunk", 1)[0]),
            "status": status,
            "created_at": self._now_iso(),
            "source_sha256": self._sha256_text(source_text),
            "source_chars": len(source_text or ""),
            "model": model_name,
            "attempts": attempts,
            "recall_sha256": self._sha256_text(
                json.dumps(recall_data, ensure_ascii=False, sort_keys=True)
            ),
            "data": data if data is not None else recall_data,
        }
        if diagnostics:
            payload["diagnostics"] = diagnostics
        self._atomic_json(confirm_path, payload)
        self._update_confirm_summary(chunk_id, status, attempts, model_name,
                                     recall_path, confirm_path)

    @staticmethod
    def _exception_attempt(exc: BaseException, *, model_name: str,
                           effort: Optional[str], max_tokens: Any) -> Dict[str, Any]:
        if isinstance(exc, CompletionBudgetExhaustedError):
            row = exc.diagnostics()
        else:
            row = {
                "error_class": type(exc).__name__,
                "message": str(exc)[:500],
            }
        row.update({"model": model_name, "effort": effort,
                    "max_tokens": max_tokens, "status": "failed"})
        return row

    @staticmethod
    def _provider_effort_levels(model_name: str, api_base: str = "") -> Tuple[str, ...]:
        """Return legal effort levels without importing config internals.

        Kept in the class (rather than a module-level helper) so the generated
        monolith gets the same behaviour from the ReferenceAgent extraction.
        """
        try:
            from src.config import EFFORT_LEVELS_BY_PROVIDER, effort_provider_of
            provider = effort_provider_of(model_name, api_base)
            return tuple(EFFORT_LEVELS_BY_PROVIDER.get(provider, ()) or ())
        except Exception:
            target = f"{model_name or ''} {api_base or ''}".lower()
            table = {
                "minimax": ("low", "medium", "high", "xhigh", "max"),
                "deepseek": ("none", "low", "high", "xhigh", "max"),
                "qwen": ("none", "low", "medium", "xhigh"),
            }
            for provider, levels in table.items():
                if provider in target:
                    return tuple(levels)
            return ()

    def _build_prompt(self, text_chunk: str) -> str:
        genre = (_config.style_guide or {}).get("genre") or "文学小说"
        work_type = (_config.style_guide or {}).get("work_type") or "长篇小说"
        hints = (_config.style_guide or {}).get("translation_hints", []) or []
        hints_block = ""
        if hints:
            hints_block = (
                "   （本书已登记考据条目，优先核对：\n"
                + "\n".join(f"      - {h}" for h in hints[:30])
                + "\n   ）"
            )
        return f"""你是一位精通西方文学、历史、神话和宗教的资深翻译考据专家。
你的任务是扫描给定的{genre}（{work_type}）片段，完成两项并行任务：
1. 识别其中的文学典故、宗教隐喻、神话引用或历史名词，并制定翻译策略。
2. 识别本片段中出现的人物/地点实体，建立实体档案。

【硬约束】
- 思考过程必须用中文。最终输出必须是严格的 JSON，禁止任何 JSON 之外的字符。
- 不要输出 "思考过程"，最终只保留 JSON。

【严格定义】
不要提取普通的角色名字（如 Paul）或普通地名，除非它们具有明显的象征意义或典故来源。

【典故识别 — 两类独立检查】
1. 专有名词/术语: 具有特定法律/社会/宗教含义的专名（直译会让中文读者误解的）
2. 文学引用/诗句: 对知名诗句/名言的引用或谐仿（判据：押韵、格律、典故化用等引文特征）
{hints_block}

【翻译策略池】
对于识别出的典故，你必须从以下策略中选择一种：
1. "RETAIN_AND_ANNOTATE" (保留音译/直译，并在后续生成脚注)
2. "CULTURAL_EQUIVALENT" (寻找目标语言中的等效文化意象)
3. "LITERAL_TRANSLATION" (仅作字面翻译，放弃深层隐喻)

【实体识别要求】
对于识别出的人物/地点实体，必须提供以下字段：
- canonical_name: 主名（中文译名，统一规范）
- source_names: 本片段中能**唯一指向该实体**的专名（本名、姓氏+名字、头衔+名字），JSON数组。
  禁止把 the Duke / my Lord / Father / the Emperor / the man / 代词轨迹 放进 source_names；
  这些泛称、关系词、描述性指称一律放进 context_names。
- context_names: 本片段中指向该实体的泛称/称谓/关系词/描述性指称，JSON数组（可一对多，不作硬约束）
- pronoun_gender: 代词性别
- entity_type: 实体类型
- confidence: 把握程度
- translation_strategy: 翻译策略（literal=直译, transliteration=音译, free=自由意译）；首次登记后固定，后续必须沿用同一策略

【别名归属硬约束】
- 同一个 source_name 只能属于一个 canonical。若某指称可能指多人，或指代对象不确定，放入 context_names。
- 不要在一个角色的 source_names 里登记其他角色的名字或别称。
- 不要把 "Duke Leto" 登记给 Paul/Baron，"the Emperor" 登记给 Baron；这类跨人物错配会直接污染全书实体库。

【输出格式】
必须输出纯 JSON 格式，不要包含任何 Markdown 代码块标记（如 ```json）。
Schema 如下：
{{
  "references": [
    {{
      "source_text": "原文中的词汇或短语",
      "allusion_target": "该词汇背后的真实典故来源（如：济慈的长诗《拉米亚》）",
      "strategy": "翻译策略池中的一项",
      "translated_term": "你建议的最终译法",
      "reason": "为什么采用此种译法？（必须详细说明考据理由）"
    }}
  ],
  "entities": [
    {{
      "canonical_name": "主名（中文译名，统一规范）",
      "source_names": ["可唯一识别该实体的专名1", "专名2"],
      "context_names": ["the Duke", "my Lord", "代词轨迹等泛称/关系指称"],
      "pronoun_gender": "he/she/it/unknown",
      "entity_type": "person/place/organization/other",
      "confidence": "high/medium/low",
      "translation_strategy": "literal/transliteration/free"
    }}
  ]
}}

【待分析文本】
{text_chunk}
"""

    def _parse_and_clean_json(self, raw_response: str) -> Dict[str, Any]:
        """防御性 JSON 解析器：处理 LLM 可能输出的多种格式违规"""
        result = robust_json_loads(raw_response)
        if not result:
            print(f"⚠️ JSON 解析失败，模型输出格式违规")
            print(f"原始内容预览: {raw_response[:200]}...")
        return result if result else {"references": []}

    def _run_confirm_stage(
        self, chunk_id: str, text_chunk: str, recall_data: Dict[str, Any],
        *, persist: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Round 118 P1-3: 第二阶段确认（MiniMax 复核 DeepSeek 高召回初筛）.

        Round 25 曾为降本把考据收敛到单模型；质量优先恢复两阶段分工：
          - 阶段 1（DeepSeek, 低温）：高召回，宁多勿漏；
          - 阶段 2（MiniMax, thinking）：逐条核验典故来源、删误报、补漏、
            统一实体 canonical/策略，输出定稿 JSON。

        任何失败（配置缺失/网络/JSON 损坏）都返回 None，调用方回退召回结果，
        绝不因确认阶段把已有召回丢掉。失败不再静默：状态与每次 attempt 的
        finish_reason / reasoning 长度写入 confirm 制品，供 reference-repair
        只补确认、不重跑高召回。

        Round 165: reasoning 耗尽完成预算时，同模型、同 prompt、同 max_tokens
        定向降一档 effort（默认 none）重试一次。不改 max_tokens：该字段包含
        reasoning + 正文，盲目放大只会把 300s 网关超时风险一起放大。
        """
        cfg = _config.pipeline.get("reference_two_stage", {}) or {}
        if not cfg.get("enabled", True):
            if persist:
                self._persist_confirm_artifact(
                    chunk_id, text_chunk, recall_data,
                    status="disabled_fallback_recall", attempts=[],
                    data=recall_data, model_name="disabled",
                )
            return None
        try:
            role = _config.get_task_role("reference_confirmation")
            confirm_llm = get_llm_client_for_task("reference_confirmation")
            model_key, params = _config.resolve_task_model("reference_confirmation")
        except Exception as e:
            attempts = [self._exception_attempt(
                e, model_name="", effort=None, max_tokens=None)]
            if persist:
                self._persist_confirm_artifact(
                    chunk_id, text_chunk, recall_data,
                    status="failed_fallback_recall", attempts=attempts,
                    data=recall_data, model_name="",
                )
            print(f"⚠️ [Reference Agent] 两阶段确认不可用（保留召回结果）: {e}", file=sys.stderr)
            return None
        role_cfg = _config.get_role_config(role) or {}
        model_name = (get_role_model_name(role) or role_cfg.get("model_name")
                      or model_key)
        try:
            max_chars = int(cfg.get("max_recall_chars", 12000))
        except (TypeError, ValueError):
            max_chars = 12000
        # Compact JSON keeps the whole recall payload valid and leaves more room
        # for actual candidates.  If it still exceeds the prompt budget, skip the
        # LLM confirmation instead of slicing the JSON mid-object: the caller
        # then keeps the untouched high-recall result (fail-open, no data loss).
        recall_json = json.dumps(
            recall_data, ensure_ascii=False, separators=(",", ":"))
        if max_chars > 0 and len(recall_json) > max_chars:
            refs = recall_data.get("references")
            ents = recall_data.get("entities")
            diagnostics = {
                "truncated": False,
                "skip_reason": "recall_json_exceeds_budget",
                "recall_json_chars": len(recall_json),
                "max_recall_chars": max_chars,
                "reference_count": len(refs) if isinstance(refs, list) else 0,
                "entity_count": len(ents) if isinstance(ents, list) else 0,
            }
            if persist:
                self._persist_confirm_artifact(
                    chunk_id, text_chunk, recall_data,
                    status="skipped_recall_over_budget", attempts=[],
                    data=recall_data, model_name=model_name,
                    diagnostics=diagnostics,
                )
            print(
                f"⚠️ [Reference Agent] {chunk_id} 召回 JSON {len(recall_json)} 字符"
                f" > 预算 {max_chars}；保留完整召回并跳过二次确认（不截断 JSON）",
                file=sys.stderr,
            )
            return None
        prompt = f"""你是资深文学考据复核员（第二意见）。另一位考据员已对片段做「高召回」初筛，你的任务是复核并定稿。

【原文片段】
{text_chunk[:8000]}

【初筛候选（JSON）】
{recall_json}

【复核规则】
1. 逐条核验 allusion_target 是否被原文支撑；无依据、张冠李戴或明显误判 → 删除。
2. 补漏：初筛漏掉且确有出处的典故/隐喻/历史名词 → 追加（宁精勿滥）。
3. 实体：合并重复指称；canonical_name 统一为规范中文译名；source_names 只保留可唯一识别该实体的专名，
   泛称/关系词/描述性指称移入 context_names。source_name 跨 canonical 冲突时，宁可放入 context_names，绝不硬配。
4. 策略只能是 RETAIN_AND_ANNOTATE / CULTURAL_EQUIVALENT / LITERAL_TRANSLATION 三选一。
5. 若初筛正确，原样保留其条目（可修正字段格式）；不要为凑数新增无依据条目。

【输出格式】
输出与初筛完全相同的纯 JSON（references / entities 两个数组），不要输出 JSON 以外的任何字符。
"""
        max_tokens = params.get("max_tokens")
        initial_effort = params.get("effort")
        recovery_cfg = cfg.get("reasoning_recovery", {}) or {}
        downgrade_effort = str(recovery_cfg.get("downgrade_effort", "none") or "").strip().lower()
        levels = self._provider_effort_levels(
            str(role_cfg.get("model_name") or model_name),
            str(role_cfg.get("api_base") or ""),
        )
        can_downgrade = bool(
            recovery_cfg.get("enabled", True)
            and downgrade_effort
            and downgrade_effort != initial_effort
            and levels
            and downgrade_effort in levels
        )
        try:
            breaker_threshold = max(1, int(recovery_cfg.get("circuit_breaker_failures", 2)))
        except (TypeError, ValueError):
            breaker_threshold = 2
        force_no_thinking = bool(
            can_downgrade and getattr(self, "_confirm_force_no_thinking", False)
        )
        if force_no_thinking:
            attempts_spec: List[Tuple[Optional[str], str]] = [
                (downgrade_effort, "circuit_breaker")]
        else:
            attempts_spec = [(initial_effort, "initial")]
            if can_downgrade:
                attempts_spec.append((downgrade_effort, "effort_downgrade"))

        attempts: List[Dict[str, Any]] = []
        last_exc: Optional[BaseException] = None
        for index, (attempt_effort, reason) in enumerate(attempts_spec):
            call_params = dict(params)
            if attempt_effort is None:
                call_params.pop("effort", None)
            else:
                call_params["effort"] = attempt_effort
            try:
                with usage_scope(
                    chapter_id=str(getattr(self, "chapter_id", None)
                                   or chunk_id.split("_chunk", 1)[0]),
                    chunk_id=chunk_id,
                    stage="REFERENCE_CONFIRMATION",
                    task_type="reference_confirmation",
                    role=role,
                ):
                    raw = confirm_llm.generate(
                        prompt=prompt,
                        model_name=model_name,
                        **call_params,
                    )
                data = robust_json_loads(raw)
                if not isinstance(data, dict) or not data:
                    raise ValueError("confirm JSON invalid/empty")
                if "references" not in data and "entities" not in data:
                    raise ValueError("confirm JSON missing references/entities")
                refs = data.get("references")
                ents = data.get("entities")
                normalized = {
                    "references": refs if isinstance(refs, list) else [],
                    "entities": ents if isinstance(ents, list) else [],
                }
                attempts.append({
                    "attempt": index + 1,
                    "reason": reason,
                    "status": "ok",
                    "model": model_name,
                    "effort": attempt_effort,
                    "max_tokens": max_tokens,
                    "finish_reason": getattr(confirm_llm, "last_finish_reason", ""),
                    "reasoning_chars": getattr(confirm_llm, "last_reasoning_chars", 0),
                    "content_chars": getattr(confirm_llm, "last_content_chars", 0),
                })
                if attempt_effort == initial_effort and not force_no_thinking:
                    self._confirm_reasoning_failures = 0
                status = ("confirmed_no_thinking"
                          if index > 0 or force_no_thinking else "confirmed")
                result = dict(normalized)
                result.update({
                    "status": status,
                    "attempts": attempts,
                    "model": model_name,
                    "effort": attempt_effort,
                })
                if persist:
                    self._persist_confirm_artifact(
                        chunk_id, text_chunk, recall_data,
                        status=status, attempts=attempts, data=normalized,
                        model_name=model_name,
                    )
                if index > 0:
                    print(
                        f"🛬 [Reference Agent] {chunk_id} 确认阶段推理耗尽 → "
                        f"effort={initial_effort or 'default'} → {attempt_effort}，已成功",
                        file=sys.stderr,
                    )
                return result
            except CompletionBudgetExhaustedError as exc:
                last_exc = exc
                self._confirm_reasoning_failures = int(
                    getattr(self, "_confirm_reasoning_failures", 0) or 0) + 1
                if (can_downgrade
                        and self._confirm_reasoning_failures >= breaker_threshold
                        and not getattr(self, "_confirm_force_no_thinking", False)):
                    self._confirm_force_no_thinking = True
                    print(
                        f"⚡ [Reference Agent] 确认阶段连续 {self._confirm_reasoning_failures} 次"
                        f"推理耗尽 → 本进程后续直接使用 effort={downgrade_effort}",
                        file=sys.stderr,
                    )
                attempts.append(self._exception_attempt(
                    exc, model_name=model_name, effort=attempt_effort,
                    max_tokens=max_tokens,
                ))
                if index == 0 and can_downgrade:
                    print(
                        f"🛬 [Reference Agent] {chunk_id} 确认阶段推理耗尽 "
                        f"(reasoning={exc.reasoning_chars} chars, finish={exc.finish_reason or '?'}) "
                        f"→ 同模型低档重试 effort={downgrade_effort}",
                        file=sys.stderr,
                    )
                    continue
                break
            except Exception as exc:
                last_exc = exc
                attempts.append(self._exception_attempt(
                    exc, model_name=model_name, effort=attempt_effort,
                    max_tokens=max_tokens,
                ))
                break

        if persist:
            self._persist_confirm_artifact(
                chunk_id, text_chunk, recall_data,
                status="failed_fallback_recall", attempts=attempts,
                data=recall_data, model_name=model_name,
            )
        if last_exc is not None:
            print(
                f"⚠️ [Reference Agent] 两阶段确认调用失败（保留召回结果）: "
                f"{type(last_exc).__name__}: {last_exc}",
                file=sys.stderr,
            )
        return None

    def _decision_translation(self, source: str) -> Tuple[Optional[str], bool]:
        try:
            row = self.db.conn.execute(
                "SELECT translation, COALESCE(locked, 0) FROM decision_db "
                "WHERE source_key = ?",
                (str(source),),
            ).fetchone()
        except Exception:
            return None, False
        if not row:
            return None, False
        return str(row[0] or ""), bool(int(row[1] or 0))

    def _apply_reference_entries(
        self,
        chunk_id: str,
        text_chunk: str,
        references: List[Dict[str, Any]],
        entities: List[Dict[str, Any]],
        affected_chunks: Optional[List[str]] = None,
        *,
        allow_revision: bool = False,
        include_current: bool = False,
    ) -> Dict[str, Any]:
        """Apply already-validated reference data to Decision DB + registry.

        Normal extraction keeps Round 158's conservative rule: a chunk-local
        proposal cannot silently rewrite an established authority.  The
        explicit ``reference-repair`` command sets ``allow_revision=True`` and
        records the affected chunks; it is still subject to Decision locks.
        """
        changed_sources: List[str] = []
        locked_sources: List[str] = []
        dropped_sources: List[str] = []
        for ref in references or []:
            if not isinstance(ref, dict):
                continue
            source = ref.get("source_text")
            translation = ref.get("translated_term")
            strategy = ref.get("strategy")
            if not source or not translation:
                continue
            source_s = str(source)
            translation_s = str(translation)
            if not alias_attested_in_text(source_s, text_chunk):
                dropped_sources.append(source_s)
                print(
                    f"  ℹ️ [Reference Agent] 丢弃无原文出处的考据: "
                    f"{source_s[:80]}",
                    file=sys.stderr,
                )
                continue
            old_translation, _locked = self._decision_translation(source_s)
            all_affected = self._find_chunks_containing(source_s)
            if affected_chunks:
                all_affected = list(set(all_affected) | set(affected_chunks))
            if include_current:
                all_affected.append(chunk_id)
            else:
                # Current chunk is still in EXTRACTING_TERMS and will consume
                # this Decision later in the same run; never queue it here.
                all_affected = [cid for cid in all_affected
                                if str(cid) != str(chunk_id)]
            all_affected = list(dict.fromkeys(str(cid) for cid in all_affected if cid))
            reason = (
                f"【来源】{ref.get('allusion_target')} | 【策略】{strategy} | "
                f"【依据】{ref.get('reason')}"
            )
            accepted = self.db.add_decision(
                level=self._reference_decision_level(ref),
                source=source_s,
                translation=translation_s,
                reason=reason,
                affected_chunks=all_affected,
                allow_revision=allow_revision,
            )
            if old_translation is not None and old_translation != translation_s:
                if accepted:
                    changed_sources.append(source_s)
                else:
                    locked_sources.append(source_s)
            elif old_translation is None and accepted:
                changed_sources.append(source_s)
        if entities:
            self._register_entities(chunk_id, entities, text_chunk)
        return {
            "changed_sources": changed_sources,
            "locked_sources": locked_sources,
            "dropped_sources": dropped_sources,
        }

    def _entity_source_map(self) -> Dict[str, List[str]]:
        try:
            rows = self.db.conn.execute(
                "SELECT canonical_name, source_names FROM entity_registry"
            ).fetchall()
        except Exception:
            return {}
        out: Dict[str, List[str]] = {}
        for canonical, raw in rows:
            try:
                names = json.loads(raw or "[]")
            except Exception:
                names = []
            out[str(canonical)] = [str(x) for x in names if isinstance(x, str)]
        return out

    def _preview_reference_changes(
        self, text_chunk: str, references: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        changes: List[Dict[str, Any]] = []
        dropped: List[str] = []
        for ref in references or []:
            if not isinstance(ref, dict):
                continue
            source = str(ref.get("source_text") or "")
            translation = str(ref.get("translated_term") or "")
            if not source or not translation:
                continue
            if not alias_attested_in_text(source, text_chunk):
                dropped.append(source)
                continue
            old, locked = self._decision_translation(source)
            if old != translation:
                changes.append({
                    "source": source,
                    "old": old,
                    "new": translation,
                    "locked": locked,
                })
        return changes, dropped

    @staticmethod
    def _entity_change_sources(entities: List[Dict[str, Any]],
                               before: Dict[str, List[str]]) -> List[str]:
        changed: List[str] = []
        for entity in entities or []:
            if not isinstance(entity, dict):
                continue
            canonical = str(entity.get("canonical_name") or "").strip()
            names = entity.get("source_names") or []
            if isinstance(names, str):
                names = [names]
            if not canonical or not names:
                continue
            current = set(before.get(canonical) or [])
            if canonical not in before or any(str(name) not in current for name in names):
                changed.extend(str(name) for name in names if name)
        return list(dict.fromkeys(changed))

    @classmethod
    def run_repair(
        cls,
        *,
        root: Optional[Path] = None,
        chapter_id: Optional[str] = None,
        chunks: Any = None,
        apply: bool = False,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Re-run only the confirmation stage from persisted high-recall data.

        Default is a read-only preview (still calls the confirmation model).
        ``apply=True`` writes Decision DB / entity registry and converts only
        chunks affected by real changes to DIRTY.  It never re-runs extraction.
        """
        project_root = Path(root) if root else None
        if project_root is None:
            here = Path(__file__).resolve()
            for parent in here.parents:
                if (parent / "config.yaml").exists():
                    project_root = parent
                    break
            if project_root is None:
                project_root = here.parent.parent
        output_root = project_root / "output"
        report: Dict[str, Any] = {
            "schema_version": cls.ARTIFACT_SCHEMA_VERSION,
            "generated_at": cls._now_iso(),
            "mode": "apply" if apply else "dry-run",
            "chapter_id": chapter_id or "",
            "chunks": [],
            "ok": True,
            "errors": [],
            "counts": {
                "selected": 0, "confirmed": 0, "failed": 0,
                "skipped": 0, "would_apply": 0, "applied": 0,
                "no_change": 0, "dirty": 0,
            },
        }
        selected_chunks = set()
        if isinstance(chunks, str):
            selected_chunks = {x.strip() for x in chunks.split(",") if x.strip()}
        elif chunks:
            selected_chunks = {str(x).strip() for x in chunks if str(x).strip()}

        recall_paths = sorted(output_root.glob("ch*/*_reference_recall.json"))
        if not recall_paths:
            report["errors"].append("no_reference_recall_artifacts")
            report["ok"] = False
            cls._write_repair_reports(output_root, report)
            return report

        db_path = project_root / "db" / "decision_db.sqlite"
        if not db_path.exists():
            report["errors"].append(f"decision_db_missing:{db_path}")
            report["ok"] = False
            cls._write_repair_reports(output_root, report)
            return report
        workflow_path = project_root / "db" / "workflow.db"
        scheduler = TaskScheduler(db_path=str(workflow_path)) if workflow_path.exists() else None
        engine = DecisionEngine(
            db_path=str(db_path),
            scheduler_factory=(lambda: scheduler) if scheduler is not None else None,
        )
        agent = cls(engine, chapter_id=chapter_id or "repair", artifact_root=output_root)
        agent._scheduler = scheduler

        for recall_path in recall_paths:
            chunk_id = recall_path.name.replace("_reference_recall.json", "")
            artifact = cls._read_json(recall_path)
            cid_chapter = str(artifact.get("chapter_id") or recall_path.parent.name)
            if chapter_id and cid_chapter != chapter_id:
                continue
            if selected_chunks and chunk_id not in selected_chunks:
                continue
            report["counts"]["selected"] += 1
            confirm_path = recall_path.parent / f"{chunk_id}_reference_confirm.json"
            confirm_artifact = cls._read_json(confirm_path)
            previous_status = str(
                confirm_artifact.get("status")
                or (cls._read_json(output_root / cls.CONFIRM_SUMMARY_NAME).get("chunks", {})
                    .get(chunk_id, {}).get("status"))
                or "missing"
            )
            if not force and previous_status in {
                    "confirmed", "confirmed_no_thinking", "disabled_fallback_recall"}:
                report["counts"]["skipped"] += 1
                report["chunks"].append({
                    "chunk_id": chunk_id, "chapter_id": cid_chapter,
                    "status": "skipped_previous_status",
                    "previous_status": previous_status,
                })
                continue

            task = scheduler.get_task(chunk_id) if scheduler is not None else None
            source_text = str(artifact.get("source_text") or "")
            if not source_text and task:
                source_text = str(task.get("text_content") or "")
            if not source_text:
                report["counts"]["failed"] += 1
                report["chunks"].append({
                    "chunk_id": chunk_id, "chapter_id": cid_chapter,
                    "status": "failed_missing_source",
                    "previous_status": previous_status,
                })
                continue
            source_sha256 = cls._sha256_text(source_text)
            artifact_source_sha256 = str(artifact.get("source_sha256") or "")
            task_source_sha256 = str((task or {}).get("source_sha256") or "")
            hash_mismatch = bool(
                (artifact_source_sha256
                 and artifact_source_sha256 != source_sha256)
                or (task_source_sha256 and task_source_sha256 != source_sha256)
            )
            if hash_mismatch or (
                    task and task.get("text_content")
                    and str(task.get("text_content")) != source_text):
                report["counts"]["failed"] += 1
                report["chunks"].append({
                    "chunk_id": chunk_id, "chapter_id": cid_chapter,
                    "status": "failed_stale_source",
                    "previous_status": previous_status,
                    "computed_source_sha256": source_sha256,
                    "artifact_source_sha256": artifact_source_sha256,
                    "task_source_sha256": task_source_sha256,
                    "source_hash_mismatch": hash_mismatch,
                    "source_hash_verified": False,
                })
                continue
            recall_data = artifact.get("data")
            if not isinstance(recall_data, dict):
                report["counts"]["failed"] += 1
                report["chunks"].append({
                    "chunk_id": chunk_id, "chapter_id": cid_chapter,
                    "status": "failed_invalid_recall_artifact",
                    "previous_status": previous_status,
                })
                continue

            agent.chapter_id = cid_chapter
            try:
                confirmed = agent._run_confirm_stage(
                    chunk_id, source_text, recall_data, persist=apply,
                )
            except Exception as exc:
                confirmed = None
                confirm_error = f"{type(exc).__name__}: {exc}"
            else:
                confirm_error = ""
            if confirmed is None:
                report["counts"]["failed"] += 1
                report["chunks"].append({
                    "chunk_id": chunk_id, "chapter_id": cid_chapter,
                    "status": "confirm_failed", "previous_status": previous_status,
                    "error": confirm_error,
                })
                continue

            report["counts"]["confirmed"] += 1
            references = confirmed.get("references") or []
            entities = confirmed.get("entities") or []
            changes, dropped = agent._preview_reference_changes(source_text, references)
            entity_before = agent._entity_source_map()
            predicted_entity_sources = cls._entity_change_sources(entities, entity_before)
            actionable = [c for c in changes if not c.get("locked")]
            item: Dict[str, Any] = {
                "chunk_id": chunk_id,
                "chapter_id": cid_chapter,
                "previous_status": previous_status,
                "source_sha256": source_sha256,
                "source_hash_verified": bool(
                    artifact_source_sha256 or task_source_sha256),
                "confirm_status": confirmed.get("status"),
                "attempts": confirmed.get("attempts") or [],
                "decision_changes": changes,
                "dropped_sources": dropped,
                "entity_sources": predicted_entity_sources,
                "dirty": {},
            }
            if not apply:
                item["status"] = "would_apply" if (actionable or predicted_entity_sources) else "no_change"
                report["counts"][item["status"]] += 1
                report["chunks"].append(item)
                continue

            affected_sources: List[str] = []
            affected_chunks = set()
            apply_result = agent._apply_reference_entries(
                chunk_id, source_text, references, entities,
                allow_revision=True, include_current=True,
            )
            affected_sources.extend(apply_result.get("changed_sources") or [])
            entity_after = agent._entity_source_map()
            actual_entity_sources: List[str] = []
            for canonical, names in entity_after.items():
                if canonical not in entity_before or set(names) != set(entity_before.get(canonical) or []):
                    actual_entity_sources.extend(names)
                    actual_entity_sources.extend(entity_before.get(canonical) or [])
            affected_sources.extend(actual_entity_sources)
            for source in dict.fromkeys(affected_sources):
                affected_chunks.update(agent._find_chunks_containing(source))
            if affected_sources:
                affected_chunks.add(chunk_id)
            if affected_chunks and scheduler is not None:
                ordered = sorted(affected_chunks)
                engine.take_pending_backtracks(ordered)
                item["dirty"] = scheduler.trigger_backtrack(ordered)
                report["counts"]["dirty"] += len(item["dirty"].get("dirty") or [])
            item.update({
                "status": "applied" if affected_sources else "no_change",
                "affected_sources": list(dict.fromkeys(affected_sources)),
                "affected_chunks": sorted(affected_chunks),
                "locked_sources": apply_result.get("locked_sources") or [],
            })
            report["counts"][item["status"]] += 1
            report["chunks"].append(item)

        report["ok"] = report["counts"]["failed"] == 0
        cls._write_repair_reports(output_root, report)
        return report

    @classmethod
    def _write_repair_reports(cls, output_root: Path, report: Dict[str, Any]) -> None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        json_path = output_root / "reference_repair_report.json"
        md_path = output_root / "reference_repair_report.md"
        tmp = json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, json_path)
        counts = report.get("counts") or {}
        lines = [
            "# Reference Confirmation Repair",
            "",
            f"- mode: {report.get('mode')}",
            f"- ok: {report.get('ok')}",
            f"- selected: {counts.get('selected', 0)}",
            f"- confirmed: {counts.get('confirmed', 0)}",
            f"- failed: {counts.get('failed', 0)}",
            f"- would_apply: {counts.get('would_apply', 0)}",
            f"- applied: {counts.get('applied', 0)}",
            f"- no_change: {counts.get('no_change', 0)}",
            f"- dirty: {counts.get('dirty', 0)}",
            "",
            "| chunk | status | changes | dirty |",
            "|---|---|---:|---:|",
        ]
        for item in report.get("chunks") or []:
            lines.append(
                f"| {item.get('chunk_id')} | {item.get('status')} | "
                f"{len(item.get('decision_changes') or [])} | "
                f"{len((item.get('dirty') or {}).get('dirty') or [])} |"
            )
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def process_chunk(self, chunk_id: str, text_chunk: str, affected_chunks: List[str] = None):
        """处理单个文本块，识别典故并自动写入决策引擎，同时登记实体到注册表"""
        print(f"🔍 [Reference Agent] 正在考据数据块: {chunk_id}...")

        # 1. 调用 LLM (使用配置路由)
        prompt = self._build_prompt(text_chunk)
        model_key, params = _config.resolve_task_model("reference_extraction")
        model_name = get_role_model_name(self.role) or model_key

        raw_output = self.llm.generate(
            prompt=prompt,
            model_name=model_name,
            **params,
        )

        # 2. 解析 JSON
        parsed_data = self._parse_and_clean_json(raw_output)
        references = parsed_data.get("references", [])
        entities = parsed_data.get("entities", [])
        self._persist_recall_artifact(
            chunk_id, text_chunk, parsed_data,
            model_name=model_name, params=params,
        )

        # Round 118 P1-3: 两阶段 — DeepSeek 高召回初筛 + MiniMax 逐条复核定稿。
        # 确认失败/禁用时 fail-open 回退召回结果，但状态与诊断落盘，绝不静默。
        confirmed = self._run_confirm_stage(chunk_id, text_chunk, parsed_data)
        if confirmed is not None:
            print(
                f"🔬 [Reference Agent] 两阶段确认[{confirmed.get('status', 'confirmed')}]: references "
                f"{len(references)}→{len(confirmed['references'])}, entities "
                f"{len(entities)}→{len(confirmed['entities'])}"
            )
            parsed_data = confirmed
            references = confirmed["references"]
            entities = confirmed["entities"]

        if not references and not entities:
            print("  未发现深度典故或实体。")
            return

        # 3/4. 写 Decision DB + 登记 entity_registry（L1 原文 attestation 在
        # _apply_reference_entries 内统一执行）。
        self._apply_reference_entries(
            chunk_id, text_chunk, references, entities,
            affected_chunks=affected_chunks,
        )

    def _register_entities(self, chunk_id: str, entities: List[Dict],
                           source_text: str = None):
        """将识别到的实体增量登记到 entity_registry 表。

        Round 144 别名完整性：
          - source_names 只存可执行专名；泛称/关系/描述进入 context_names；
          - 同一专名被第二个 canonical 声明时，立即从所有 owner 的硬别名中移除，
            并写入 quarantined_names（fail-open：宁可少约束，也不制造错约束）。
        """
        if not entities:
            return

        cursor = self.db.conn.cursor()

        # 一次性载入 registry，避免每个 alias 全表扫描。
        try:
            cursor.execute(
                "SELECT id, canonical_name, source_names, context_names, quarantined_names, "
                "variant_names, confidence, pending_review, entity_type "
                "FROM entity_registry"
            )
        except Exception:
            # 兼容极端旧库：补齐列后重试。
            from src.core.decision_engine import ensure_entity_alias_columns
            ensure_entity_alias_columns(self.db.conn)
            cursor.execute(
                "SELECT id, canonical_name, source_names, context_names, quarantined_names, "
                "variant_names, confidence, pending_review, entity_type "
                "FROM entity_registry"
            )

        def _load_list(raw):
            return robust_json_loads(raw, expected_type=list) if raw else []

        def _norm(sn):
            return re.sub(r"\s+", " ", (sn or "")).strip().lower()

        def _dedupe(items):
            out, seen = [], set()
            for item in items or []:
                if not isinstance(item, str):
                    continue
                s = item.strip()
                key = _norm(s)
                if not s or key in seen:
                    continue
                seen.add(key)
                out.append(s)
            return out

        registry: Dict[str, Dict[str, Any]] = {}
        owners: Dict[str, set] = {}
        for rid, canon, src_json, ctx_json, qt_json, var_json, conf, pending, etype in cursor.fetchall():
            row = {
                "id": rid,
                "source": _dedupe(_load_list(src_json)),
                "context": _dedupe(_load_list(ctx_json)),
                "quarantine": _dedupe(_load_list(qt_json)),
                "variants": _dedupe(_load_list(var_json)),
                "confidence": conf or "low",
                "pending_review": pending or 0,
                "entity_type": etype or "",
            }
            registry[canon] = row
            for sn in row["source"]:
                owners.setdefault(_norm(sn), set()).add(canon)
        decision_targets = load_decision_alias_targets(self.db.conn)

        def _persist(canon: str) -> None:
            row = registry[canon]
            cursor.execute(
                "UPDATE entity_registry SET source_names=?, context_names=?, "
                "quarantined_names=?, variant_names=?, confidence=?, pending_review=?, "
                "updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (json.dumps(_dedupe(row["source"]), ensure_ascii=False),
                 json.dumps(_dedupe(row["context"]), ensure_ascii=False),
                 json.dumps(_dedupe(row["quarantine"]), ensure_ascii=False),
                 json.dumps(_dedupe(row["variants"]), ensure_ascii=False),
                 row["confidence"], row["pending_review"], row["id"]),
            )

        # Round 18/121 保留既有结构性停用词护栏。
        _STOPWORDS = {
            "a", "an", "the", "and", "or", "but", "in", "on", "at",
            "to", "for", "of", "by", "with", "from", "as", "is", "was",
            "he", "she", "it", "they", "we", "you", "i", "me", "him",
            "her", "his", "my", "your", "its", "our", "their", "them",
            "us", "this", "that", "these", "those", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would",
            "can", "could", "shall", "should", "may", "might", "not",
            "who", "whom", "whose", "which", "what", "where", "when", "why", "how",
        }
        _CONF_ORDER = {"high": 3, "medium": 2, "low": 1}

        for ent in entities:
            canonical = (ent.get("canonical_name") or "").strip()
            pronoun_gender = ent.get("pronoun_gender", "unknown")
            entity_type = ent.get("entity_type", "other")
            confidence = ent.get("confidence", "low")
            translation_strategy = ent.get("translation_strategy", "free")

            if not canonical:
                continue

            raw_sources = ent.get("source_names", []) or []
            raw_contexts = ent.get("context_names", []) or []
            if isinstance(raw_sources, str):
                raw_sources = [raw_sources]
            if isinstance(raw_contexts, str):
                raw_contexts = [raw_contexts]

            aliases = _dedupe(list(raw_sources) + list(raw_contexts))
            aliases = [s for s in aliases if s.lower() not in _STOPWORDS]
            if not aliases:
                continue

            proper_candidates = [s for s in aliases if classify_entity_source_name(s) == "proper"]
            context_candidates = [s for s in aliases if classify_entity_source_name(s) != "proper"]

            # Round 158: a locked Decision is already the authority for a
            # title-like alias.  If the extractor proposes a rejected title
            # form (Judge of the Change -> "变更裁决官"), do not create a new
            # entity alongside the locked "变革仲裁官".  Remapping here is
            # limited to title aliases; personal names keep their full/short
            # form distinction.
            if not proper_candidates and canonical_is_title_only(canonical):
                for alias in context_candidates:
                    if classify_entity_source_name(alias) != "title":
                        continue
                    locked_targets = decision_targets.get(_norm(alias)) or set()
                    if len(locked_targets) == 1:
                        authorised = next(iter(locked_targets))
                        if authorised and authorised != canonical:
                            print(f"  🔒 实体主名服从既有决策: {canonical} -> {authorised} ({alias})")
                            canonical = authorised
                        break

            existing = registry.get(canonical)
            existing_qt = {_norm(x) for x in (existing or {}).get("quarantine", [])}

            # A context-only alias has no executable source form.  Creating a
            # fresh canonical row from it merely pollutes the registry (Dune
            # accumulated several "变更/更替法官" rows this way).  Merge into
            # an already established canonical, but never mint a new one.
            if existing is None and not proper_candidates:
                print(f"  ℹ️ 上下文指称不新建实体: {canonical} <- {context_candidates[:2]}")
                continue

            accepted: List[str] = []
            quarantined: List[str] = []
            for sn in proper_candidates:
                key = _norm(sn)
                if source_text and not alias_attested_in_text(sn, source_text):
                    quarantined.append(sn)
                    print(f"  ⚠️ 无原文出处的专名隔离: {sn!r} 不登记给 {canonical}")
                    continue
                known_canonicals = list(registry)
                if canonical not in registry:
                    known_canonicals.append(canonical)
                known_types = {c: r["entity_type"] for c, r in registry.items()}
                known_types[canonical] = entity_type
                decision_owned = decision_alias_belongs_to_owner(
                    sn, canonical, decision_targets, known_canonicals,
                    entity_types=known_types)
                decision_foreign = (not decision_owned
                                    and decision_alias_conflicts_with_owner(
                                        sn, canonical, decision_targets,
                                        known_canonicals,
                                        entity_types=known_types))
                if key in existing_qt and not decision_owned:
                    quarantined.append(sn)
                    continue
                # 任何 owner 已隔离过该专名 → 不可再被硬声明。
                if (not decision_owned and any(
                        key in {_norm(x) for x in row["quarantine"]}
                        for row in registry.values())):
                    quarantined.append(sn)
                    continue
                other_owners = set(owners.get(key, set())) - {canonical}
                if other_owners:
                    if decision_owned:
                        # decision_db 已裁决归属：只从身份无关的 owner 移除，
                        # 同一身份簇（同人重复 canonical）保留。
                        kept_owners = {canonical}
                        for owner in sorted(other_owners):
                            if decision_alias_belongs_to_owner(
                                    sn, owner, decision_targets,
                                    known_canonicals, entity_types=known_types):
                                kept_owners.add(owner)
                                continue
                            orow = registry.get(owner)
                            if not orow:
                                continue
                            orow["source"] = [
                                x for x in orow["source"] if _norm(x) != key
                            ]
                            orow["quarantine"] = _dedupe(orow["quarantine"] + [sn])
                            _persist(owner)
                            print(f"  ⚖️ decision_db 归属裁决: {sn!r} 保留给 {canonical}，"
                                  f"从 {owner} 隔离")
                        if existing is not None:
                            existing["quarantine"] = [
                                x for x in existing["quarantine"]
                                if _norm(x) != key
                            ]
                        owners[key] = kept_owners
                        accepted.append(sn)
                        continue
                    # fail-open：冲突专名从所有 owner 移除，任何 canonical 都不再执行。
                    for owner in sorted(other_owners):
                        orow = registry.get(owner)
                        if not orow:
                            continue
                        before = len(orow["source"])
                        orow["source"] = [x for x in orow["source"] if _norm(x) != key]
                        orow["quarantine"] = _dedupe(orow["quarantine"] + [sn])
                        if len(orow["source"]) != before:
                            _persist(owner)
                        print(f"  ⚠️ 专名冲突隔离: {sn!r} 同时指向 {owner} 与 {canonical}；两边均不硬执行")
                    owners[key] = set()
                    quarantined.append(sn)
                    continue
                # Round 144: 即使当前只有一个 owner，只要 decision_db 把
                # 这个专名唯一翻译到另一个身份无关的 canonical，也隔离。
                # 这能挡住“只错挂一次、没有第二 owner 触发冲突”的污染。
                if decision_foreign:
                    quarantined.append(sn)
                    print(f"  ⚠️ decision_db 归属冲突隔离: {sn!r} 不登记给 {canonical}")
                    continue
                if decision_owned and existing is not None:
                    existing["quarantine"] = [
                        x for x in existing["quarantine"] if _norm(x) != key
                    ]
                accepted.append(sn)
                owners.setdefault(key, set()).add(canonical)

            if existing is None and not accepted:
                print(f"  ℹ️ 无可执行专名不新建实体: {canonical} "
                      f"(候选={proper_candidates[:2]}, 上下文={context_candidates[:2]})")
                continue

            if existing is not None:
                existing["source"] = _dedupe(existing["source"] + accepted)
                existing["context"] = _dedupe(existing["context"] + context_candidates)
                existing["quarantine"] = _dedupe(existing["quarantine"] + quarantined)
                cur_conf = _CONF_ORDER.get(existing["confidence"], 1)
                new_conf = _CONF_ORDER.get(confidence, 1)
                if new_conf > cur_conf:
                    existing["confidence"] = confidence
                _persist(canonical)
                print(f"  📝 实体已存在，合并专名: {canonical} <- {accepted or '[]'}")
                continue

            # 新 canonical：保留既有“近似名 → pending_review”行为。
            similar_found = False
            if proper_candidates:
                for ecanon, erow in list(registry.items()):
                    enames = erow["source"]
                    substr_match = any(
                        sn in existing_name or existing_name in sn
                        for existing_name in enames for sn in proper_candidates
                    )
                    fuzzy_match = any(
                        _levenshtein_distance(sn, existing_name) <= 2
                        for existing_name in enames for sn in proper_candidates
                    )
                    if not (substr_match or fuzzy_match):
                        continue
                    if canonical in erow["variants"]:
                        erow["source"] = _dedupe(erow["source"] + accepted)
                        erow["context"] = _dedupe(erow["context"] + context_candidates)
                        erow["quarantine"] = _dedupe(erow["quarantine"] + quarantined)
                        for sn in accepted:
                            owners.setdefault(_norm(sn), set()).discard(canonical)
                            owners.setdefault(_norm(sn), set()).add(ecanon)
                        _persist(ecanon)
                        similar_found = True
                        print(f"  📝 已知异体合并: {canonical} <- {accepted} (并入 {ecanon})")
                        break
                    erow["pending_review"] = 1
                    cursor.execute(
                        "UPDATE entity_registry SET pending_review=1, review_reason=?, "
                        "updated_at=CURRENT_TIMESTAMP WHERE id=?",
                        (f"称谓差异大: 新实体 {canonical} 与现有 {ecanon} 可能指向同一对象",
                         erow["id"]),
                    )
                    similar_found = True
                    print(f"  ⚠️ 发现潜在同一实体不同译名: {canonical} vs {ecanon}，标记待核查")
                    break

            if not similar_found:
                pending = 0 if accepted else 1
                cursor.execute(
                    "INSERT INTO entity_registry "
                    "(canonical_name, source_names, context_names, quarantined_names, "
                    "pronoun_gender, entity_type, first_seen_chunk, confidence, "
                    "pending_review, translation_strategy) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (canonical,
                     json.dumps(_dedupe(accepted), ensure_ascii=False),
                     json.dumps(_dedupe(context_candidates), ensure_ascii=False),
                     json.dumps(_dedupe(quarantined), ensure_ascii=False),
                     pronoun_gender, entity_type, chunk_id, confidence, pending,
                     translation_strategy),
                )
                registry[canonical] = {
                    "id": cursor.lastrowid,
                    "source": _dedupe(accepted),
                    "context": _dedupe(context_candidates),
                    "quarantine": _dedupe(quarantined),
                    "variants": [],
                    "confidence": confidence,
                    "pending_review": pending,
                    "entity_type": entity_type,
                }
                print(f"  ✅ 新实体登记: {canonical} ({entity_type}, {confidence}, "
                      f"专名={len(accepted)}, 上下文={len(context_candidates)})")

        self.db.conn.commit()
