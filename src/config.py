"""SagaTrans 配置加载器。

正常使用以项目根 ``.env`` 作为本地密钥源；``config.yaml`` 中的
``${ENV_NAME}`` 占位符会直接读取该文件。进程环境变量仍保留为可选的
CI/临时覆盖通道，但不是运行本项目所必需的。
"""
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


logger = logging.getLogger(__name__)


# Role-scoped API keys.  A role may point at any provider/model (including the
# same LLM as another role); the environment variable names therefore describe
# the credential slot, not a vendor.  Legacy names remain accepted during the
# compatibility window and are resolved only when the canonical name is absent.
API_KEY_ENV_ALIASES: Dict[str, tuple] = {
    "LITERAL_TRANSLATOR_API_KEY": ("QWEN_API_KEY",),
    "PRIMARY_API_KEY": ("MINIMAX_API_KEY",),
    "SECONDARY_API_KEY": ("DEEPSEEK_API_KEY",),
    "SYSTEM_ONE_API_KEY": ("MOARK_API_KEY", "TYPESAFE_API_KEY"),
}

ROLE_API_KEY_ENV: Dict[str, str] = {
    "literal_translator": "LITERAL_TRANSLATOR_API_KEY",
    "primary": "PRIMARY_API_KEY",
    "secondary": "SECONDARY_API_KEY",
    "system_one": "SYSTEM_ONE_API_KEY",
    "typesafe": "SYSTEM_ONE_API_KEY",
}

def _read_dotenv(env_path: 'Path') -> Dict[str, str]:
    """读取 .env 到内存字典，不修改 ``os.environ``。

    支持 ``KEY=value``、可选 ``export KEY=value``、# 注释、空行以及
    双引号/单引号包裹的值。缺失文件返回空字典。
    """
    values: Dict[str, str] = {}
    if not env_path.exists():
        return values
    with open(env_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()
            val = val.strip()
            # 去引号
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("\"", "'"):
                val = val[1:-1]
            if not key:
                continue
            values[key] = val
    return values


# Round 129: 任务级 effort 档位表（各家文档口径 + 2026-10-26/27 实测）。
# 「none」= 显式关闭思考（DeepSeek/Qwen 合法）；MiniMax 服务端强制 adaptive，
# 无 none 档（写 none 会 400）。未识别的 provider 不校验、原样透传。
EFFORT_LEVELS_BY_PROVIDER: Dict[str, tuple] = {
    "minimax": ("low", "medium", "high", "xhigh", "max"),
    "deepseek": ("none", "low", "high", "xhigh", "max"),
    "qwen": ("none", "low", "medium", "xhigh"),
}


def effort_provider_of(model_name: str, api_base: str = "") -> Optional[str]:
    """按 model_name/api_base 推断 effort 档位的 provider 归属；未知返回 None。"""
    target = f"{model_name or ''} {api_base or ''}".lower()
    for provider in EFFORT_LEVELS_BY_PROVIDER:
        if provider in target:
            return provider
    return None


def api_key_env_names(role: str) -> tuple:
    """Return the canonical env name followed by compatibility aliases."""
    role_key = str(role or "").strip()
    canonical = ROLE_API_KEY_ENV.get(role_key)
    if not canonical:
        safe_role = role_key.upper().replace("-", "_")
        canonical = f"{safe_role}_API_KEY" if safe_role else "API_KEY"
    return (canonical,) + tuple(API_KEY_ENV_ALIASES.get(canonical, ()))


def api_key_env_hint(role: str) -> str:
    """Human-readable canonical key name plus legacy aliases."""
    names = api_key_env_names(role)
    if len(names) == 1:
        return names[0]
    return f"{names[0]}（兼容旧名 {' / '.join(names[1:])}）"


def is_unresolved_api_key(value: Any) -> bool:
    """True for empty values and unresolved ``${ENV}`` placeholders."""
    text = str(value or "").strip()
    return not text or (text.startswith("${") and text.endswith("}"))


class Config:
    """配置单例，惰性加载"""
    _instance: Optional['Config'] = None
    _data: Dict[str, Any] = {}
    _dotenv_values: Dict[str, str] = {}
    _book_thresh_cache: Dict[str, Any] = {}
    _legacy_env_warned: set = set()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @staticmethod
    def api_key_env_hint(role: str) -> str:
        """Canonical role key hint exposed on the config object for snapshots."""
        return api_key_env_hint(role)

    @staticmethod
    def is_unresolved_api_key(value: Any) -> bool:
        return is_unresolved_api_key(value)

    def __init__(self):
        if not self._data:
            self._load()

    def _load(self):
        # 0. 项目根 .env 是本地密钥源；只读入内存，不导出到 os.environ。
        root_dir = Path(__file__).resolve().parent.parent
        self._dotenv_values = _read_dotenv(root_dir / ".env")
        if self._dotenv_values:
            import logging
            logging.getLogger(__name__).debug(
                "SagaTrans .env loaded %d value(s) from %s",
                len(self._dotenv_values), root_dir / ".env",
            )

        # 1. 找到项目根目录 (translator_agent.py 的上两级)
        config_path = root_dir / "config.yaml"

        # 2. 读取 YAML
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                self._data = yaml.safe_load(f) or {}
        else:
            self._data = {}

        # 2.5 展开 ${ENV} 占位符（config.yaml 中 api_key: ${PRIMARY_API_KEY} 等）
        self._data = self._expand_env_vars(self._data, self._dotenv_values)

        if not self._data:
            self._data = {}

        # 3. 环境变量覆盖
        self._apply_env_overrides()

    def _apply_env_overrides(self):
        """应用可选的 ``SAGATRANS_*`` 配置覆盖。

        ``.env`` 中的 ``SAGATRANS__...`` 先应用，随后真实环境变量覆盖；
        因此日常只需维护 ``.env``，CI 仍可临时用环境变量覆盖。
        """
        prefix = "SAGATRANS_"
        sources = list(self._dotenv_values.items()) + list(os.environ.items())
        for env_key, env_val in sources:
            if not env_key.startswith(prefix):
                continue
            # 去掉前缀 + 首尾下划线，按 __ 分割为嵌套路径
            raw = env_key[len(prefix):].strip("_").lower()
            path = [p for p in raw.split("__") if p]
            if not path:
                continue
            self._set_nested(self._data, path, self._parse_env_value(env_val))

    @staticmethod
    def _parse_env_value(val: str) -> Any:
        """尝试解析环境变量值为 Python 类型"""
        # 布尔值
        if val.lower() in ("true", "yes", "1"):
            return True
        if val.lower() in ("false", "no", "0"):
            return False
        # 数字
        try:
            if "." in val:
                return float(val)
            return int(val)
        except ValueError:
            pass
        # JSON 尝试
        try:
            return yaml.safe_load(val)
        except Exception:
            pass
        return val

    @staticmethod
    def _resolve_env_value(name: str, dotenv_values: Dict[str, str]) -> Optional[str]:
        """Resolve an env placeholder with canonical role keys taking priority.

        API-key placeholders accept ``API_KEY_ENV_ALIASES``.  The precedence is
        intentionally canonical-dotenv > canonical-shell > legacy-dotenv >
        legacy-shell: a stale legacy value in ``.env`` must not defeat an
        explicitly exported canonical value during migration.

        Non-key placeholders keep the historical dotenv > shell behaviour.
        Only variable names are logged; values are never emitted.
        """
        candidates = (name,) + tuple(API_KEY_ENV_ALIASES.get(name, ()))
        for candidate in candidates:
            for mapping in (dotenv_values, os.environ):
                raw = mapping.get(candidate)
                if raw is None or not str(raw).strip():
                    continue
                if candidate != name:
                    cache_key = f"{name}<-{candidate}"
                    if cache_key not in Config._legacy_env_warned:
                        Config._legacy_env_warned.add(cache_key)
                        logger.warning(
                            "环境变量使用旧密钥名 %s；建议迁移到 %s（旧名仍兼容）",
                            candidate,
                            name,
                        )
                return str(raw)
        return None

    @staticmethod
    def _expand_env_vars(node: Any, dotenv_values: Optional[Dict[str, str]] = None) -> Any:
        """递归展开配置值中的 ${ENV} 占位符。

        角色密钥优先使用规范名，再按 ``API_KEY_ENV_ALIASES`` 回退旧名；
        同一候选名仍然 ``.env`` 优先、进程环境变量兜底。未设置的变量保留
        原样字符串，便于客户端/preflight 在真正需要该凭据时 fail-closed。
        """
        import re
        values = dotenv_values or {}

        if isinstance(node, dict):
            return {k: Config._expand_env_vars(v, values) for k, v in node.items()}
        if isinstance(node, list):
            return [Config._expand_env_vars(v, values) for v in node]
        if isinstance(node, str):
            def _sub(m: "re.Match") -> str:
                name = m.group(1)
                resolved = Config._resolve_env_value(name, values)
                return resolved if resolved is not None else m.group(0)

            return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", _sub, node)
        return node

    @property
    def dotenv_values(self) -> Dict[str, str]:
        """返回当前进程启动时读到的 .env 值副本（供兼容旁路只读查询）。"""
        return dict(self._dotenv_values)

    @staticmethod
    def _set_nested(d: dict, path: list[str], value: Any):
        """按路径设置嵌套字典值"""
        for key in path[:-1]:
            d = d.setdefault(key, {})
        d[path[-1]] = value

    def get(self, key: str, default: Any = None) -> Any:
        """点号分隔的键路径获取，如 'models.primary.model_name'"""
        keys = key.split(".")
        val = self._data
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k)
            else:
                return default
            if val is None:
                return default
        return val

    def get_section(self, section: str) -> Dict[str, Any]:
        """获取整个配置节"""
        return self._data.get(section, {})

    @property
    def llm_backend(self) -> str:
        return self.get("llm_backend", "mock")

    @property
    def task_routing(self) -> Dict[str, Any]:
        return self.get("task_routing", {})

    @property
    def pipeline(self) -> Dict[str, Any]:
        return self.get("pipeline", {})

    @property
    def verse(self) -> Dict[str, Any]:
        """Round 119 L1 韵文通道配置（enabled/阈值/lint 参数）。"""
        return self.get("verse", {})

    @property
    def chunker(self) -> Dict[str, Any]:
        return self.get("chunker", {})

    @property
    def input_prep(self) -> Dict[str, Any]:
        """切分后预处理：前页/索引排除表 + 文本修复表（见 config.yaml input_prep 段）。"""
        return self.get("input_prep", {})

    @property
    def decision_engine(self) -> Dict[str, Any]:
        return self.get("decision_engine", {})

    @property
    def critic_thresholds(self) -> Dict[str, float]:
        return self.get("critic_thresholds", {})

    def critic_thresholds_for_book(self, project_root=None) -> Dict[str, float]:
        """有效 critic 阈值 = config 通用默认 ⊕ book_profile.json 可选覆盖。

        作品无关原则（Round 130 外部审计④）：任何作品的专属阈值不硬编码进 config；
        按书校准写入 input/book_profile.json 的 "critic_thresholds" 块（仅列出需要
        覆盖的维度，取 0-10 数值）。剖面缺失/损坏/字段非法时静默回退通用默认。
        """
        merged: Dict[str, float] = dict(self.critic_thresholds or {})
        try:
            root = Path(project_root) if project_root else Path.cwd()
            profile_path = root / "input" / "book_profile.json"
            st = profile_path.stat()
            key = f"{profile_path}:{st.st_mtime_ns}"
            cache = Config._book_thresh_cache
            if cache.get("key") != key:
                override: Dict[str, float] = {}
                data = json.loads(profile_path.read_text(encoding="utf-8"))
                blk = data.get("critic_thresholds") if isinstance(data, dict) else None
                if isinstance(blk, dict):
                    for k, v in blk.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 10.0:
                            override[str(k)] = float(v)
                cache["key"] = key
                cache["value"] = override
            merged.update(cache.get("value") or {})
        except Exception:
            pass
        return merged

    @property
    def typesafe_thresholds(self) -> Dict[str, float]:
        """Round 8: typesafe-ai (Jev) verdict 阈值（与 critic_thresholds 并列，专供 System One 路径使用）"""
        return self.get("typesafe_thresholds", {})

    @property
    def typesafe_entity_question_mode(self) -> str:
        """Round 162: 实体一致性问题的路由策略。

        ``hybrid``（默认）先用本地确定性检查放行已在润色稿出现的实体，
        仅把未命中的实体交给 System One 判定；``llm`` 保留旧的
        ``6 + N`` 全量提问行为，供 A/B 与紧急回退。未知值按 hybrid 处理。
        """
        value = str(self.get("typesafe.entity_question_mode", "hybrid") or "hybrid").strip().lower()
        return value if value in ("hybrid", "llm") else "hybrid"

    @property
    def style_guide(self) -> Dict[str, Any]:
        # Round 117: 运行时风格覆盖层（Style Profile 生成后注入）。
        # 覆盖层只影响内存中的本次运行，不写 config.yaml；未设置时退回文件配置。
        overlay = getattr(self, "_runtime_style_guide", None)
        if overlay is not None:
            return overlay
        return self.get("style_guide", {})

    @property
    def base_style_guide(self) -> Dict[str, Any]:
        """config.yaml 的 style_guide 原始值（忽略运行时覆盖层）。"""
        return self.get("style_guide", {})

    def set_runtime_style_guide(self, guide: Optional[Dict[str, Any]]) -> None:
        """注入/清除运行时风格覆盖层（None 或空 dict = 清除）。"""
        self._runtime_style_guide = dict(guide) if guide else None

    @property
    def entity_variants(self) -> Dict[str, Any]:
        """P1-4: per-work 实体异体种子（entity_registry 初始化时合并用；缺失/为空 = 不注入）。"""
        return self.get("entity_variants", {}) or {}

    # Round 86: Config.paths / Config.logging 死 property 已移除。
    # 后续配置审计确认 YAML 中的 paths:/logging: 也无人消费，已一并删除；
    # 路径统一从 Path(__file__).resolve().parent.parent 派生。

    @property
    def openai_api(self) -> Dict[str, Any]:
        return self.get("openai_api", {})

    @property
    def role_models(self) -> Dict[str, Any]:
        """模型定义节（唯一事实源）。优先顶层 models；兼容旧版 main.models 嵌套。"""
        return self.get("models") or self.get("main.models", {})

    @property
    def models(self) -> Dict[str, Any]:
        return self.role_models

    def has_role_models(self) -> bool:
        return bool(self.role_models)

    def get_role_config(self, role: str) -> Dict[str, Any]:
        # 全局 mock 覆盖一切 per-role 配置（dry-run / 回归测试）
        if self.llm_backend == "mock":
            return {"backend": "mock", "default_params": {}}
        cfg = None
        if self.has_role_models():
            cfg = self.role_models.get(role)
        if not cfg:
            cfg = self._legacy_role_config(role)
        # Round 126: 归一 —— backend 省略即 OpenAI 兼容 HTTP（本地 mlx 支持已移除）
        merged = dict(cfg)
        merged.setdefault("backend", "openai_api")
        return merged

    def get_task_role(self, task_name: str) -> str:
        routing = self.task_routing.get(task_name, {})
        return routing.get("model", "primary")

    def _legacy_role_config(self, role: str) -> Dict[str, Any]:
        legacy = self._get_model_config(role)
        if self.llm_backend == "mock":
            return {"backend": "mock", "default_params": {}}
        if self.llm_backend == "openai_api":
            section = self.openai_api
            return {
                "backend": "openai_api",
                "api_base": section.get("api_base", "http://127.0.0.1:1234/v1"),
                "api_key": section.get("api_key", "lm-studio"),
                "model_name": legacy.get("model_name", "deepseek-v4-flash"),
                "default_params": legacy.get("default_params", {}),
            }
        return {"backend": "mock", "default_params": {}}

    def resolve_task_model(self, task_name: str) -> tuple[str, Dict[str, Any]]:
        """解析任务实际使用的 (模型 key, 参数)。

        Round 128: effort 归一为任务级 —— 规范位置 `task_routing.<task>.effort`，
        `params_override.effort` 为兼容位置（两者都写时规范位置优先）。
        旧的 `thinking` 开关已废弃：models 段或 params_override 出现该键即报错
        （避免"改了旧字段却静默不生效"）。档位按 provider 校验：MiniMax
        low/medium/high/xhigh/max（服务端强制 adaptive，无 none 档）；DeepSeek
        none/low/high/xhigh/max；Qwen none/low/medium/xhigh；未识别 provider 不校验。
        「none」= 显式关闭思考。未配置 effort → 返回值不带该键（=不下发参数）。
        YAML 裸 off（解析为布尔 False）归一为 "none"（Round 129）。

        Round 127: extra_body 归一为任务级 —— 规范位置
        `task_routing.<task>.extra_body`，`params_override.extra_body` 为兼容位置
        （两者都写时规范位置优先）；模型级 extra_body 不再读取。返回值统一携带
        `extra_body` dict，调用方直接 **params 透传给适配层（适配层最后合并）。
        """
        model_key = self.get_task_role(task_name)
        routing = self.task_routing.get(task_name, {})
        override_params = dict(routing.get("params_override", {}) or {})
        role_cfg: Dict[str, Any] = {}
        if self.has_role_models():
            role_cfg = self.role_models.get(model_key, {}) or {}
            default_params = dict(role_cfg.get("default_params", {}) or {})
        else:
            default_params = dict(self._get_model_config(model_key).get("default_params", {}) or {})
        # Round 128: thinking/enable_thinking 双开关废弃 → fail fast
        legal = "；".join(f"{p}: {'/'.join(v)}" for p, v in EFFORT_LEVELS_BY_PROVIDER.items())
        if "thinking" in override_params or "thinking" in role_cfg or "thinking" in default_params:
            raise ValueError(
                f"{task_name}: `thinking` 开关已废弃（Round 128）——请改用任务级 "
                f"`effort: <level>`（合法档位 {legal}）"
            )
        if "effort" in role_cfg:
            raise ValueError(
                f"models.{model_key}.effort 不受支持（Round 128）：档位是任务级配置，"
                f"请写 task_routing.<task>.effort"
            )
        nested_effort = override_params.pop("effort", None)
        merged = {**default_params, **override_params}
        merged.pop("effort", None)
        effort = routing.get("effort")
        if effort is None:
            effort = nested_effort
        if effort is not None:
            if isinstance(effort, bool):  # YAML 1.1: 裸 off/on/no/yes 会被解析为布尔
                if effort is True:
                    raise ValueError(
                        f"{task_name}: effort 为布尔 true（应出自裸 on/yes）——"
                        f"需要思考请写具体档位（{legal}）；关闭思考写 none（引号可选）"
                    )
                effort = "none"
            effort = str(effort).strip().lower()
            provider = effort_provider_of(
                role_cfg.get("model_name", ""), role_cfg.get("api_base", "")
            )
            levels = EFFORT_LEVELS_BY_PROVIDER.get(provider) if provider else None
            if levels and effort not in levels:
                raise ValueError(
                    f"{task_name}: effort '{effort}' 对 {provider} 非法；合法档位: {'/'.join(levels)}"
                )
            merged["effort"] = effort
        nested_extra = merged.pop("extra_body", None)
        task_extra = routing.get("extra_body")
        if task_extra is None:
            task_extra = nested_extra
        merged["extra_body"] = dict(task_extra) if isinstance(task_extra, dict) else {}
        return model_key, merged

    def _get_model_config(self, model_key: str) -> Dict[str, Any]:
        """旧版模型池（兼容）：openai_api.models.<role>。

        新结构请直接用顶层 models 节；该路径仅为老配置文件保留。
        """
        return (self.openai_api or {}).get("models", {}).get(model_key, {})

    def reload(self):
        """强制重新加载（测试用）"""
        self._data = {}
        self._load()


# 全局单例
config = Config()


def get_config() -> Config:
    return config
