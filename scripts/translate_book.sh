#!/usr/bin/env bash
# -*- coding: utf-8 -*-
#
# SagaTrans - 一键翻译脚本
# 用法:
#   ./scripts/translate_book.sh <input.{epub,txt,md}> [output_dir] [--force] [--dry-run] [--consistency] [--golden-gate]
#
# 临时切换后端/模型（不修改 config.yaml，通过环境变量）：
#   export SAGATRANS__LLM_BACKEND=openai_api
#   export SAGATRANS__MODELS__PRIMARY__MODEL_NAME=mistral-large
#   export SAGATRANS__MODELS__PRIMARY__API_BASE=https://api.mistral.ai/v1
#   export SAGATRANS__MODELS__PRIMARY__API_KEY=$MISTRAL_KEY
#   ./scripts/translate_book.sh book.epub
#
# 示例:
#   ./scripts/translate_book.sh book.epub                          # 默认使用 config.yaml
#   ./scripts/translate_book.sh book.md output --dry-run            # 仅切分+跑流程，不调用 LLM（split 仍执行）
#   SAGATRANS__LLM_BACKEND=mock ./scripts/translate_book.sh book.md  # mock 后端跑流程

# bash 5.3.x 在 UTF-8 locale 下，echo -e + ANSI 转义 + 中文字符 + >&2 与 set -euo pipefail
# 组合会触发变量作用域 bug（约第 5 次循环迭代起 ch_name 等被误判为未绑定）。强制 C locale 修复。
export LC_ALL=C
export LANG=C

set -euo pipefail

# ===========================
# 默认配置
# ===========================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
# 项目统一的 Python 解释器：优先显式 SAGATRANS_PYTHON，其次项目 venv，
# 最后 PATH 上的 python3。所有子命令必须使用同一个解释器，避免"文档说
# 用 conda、脚本却用系统 python"的依赖分裂。
PYTHON="${SAGATRANS_PYTHON:-}"
EPUB_FILE=""
OUTPUT_DIR="output"
FORCE_INIT=false
DRY_RUN=false
CLEAN_INTERMEDIATE=false
CLEAN_ONLY=false
RESET=false
SKIP_EPUB_CONVERT=false
RUN_CONSISTENCY=false
RUN_GOLDEN_GATE=false
MERGE_ONLY=false
AUTO_MERGE_ON_FAILURE=false
YES_MODE=false
ALLOW_INCOMPLETE=false
NO_NORMALIZE=false
SKIP_DEEP_PROFILE=false
CHAPTERS_DIR="input"

# 单实例锁状态（Round 158 事故硬化）。主锁与 Python CLI 共用；运行期副锁
# 放在仓库外，防止主锁路径被删除/替换后新旧两个进程各锁一个 inode。
LOCK_FILE=""
LOCK_GUARD_FILE=""
LOCK_PRIMARY_HELD=0
LOCK_GUARD_HELD=0

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

_now_ts() {
    TZ=Asia/Shanghai date '+%Y-%m-%dT%H:%M:%S+08:00'
}

_is_chrome_line() {
    # Decorative/program-description lines are intentionally left unstamped:
    # logo, product title, module summary, usage, blank separators.
    local line="$1"
    [[ -z "${line//[[:space:]]/}" ]] && return 0
    [[ "$line" == *"SagaTrans — AI 文学语义编译系统"* ]] && return 0
    [[ "$line" =~ ^[[:space:]]*共[[:space:]]+[0-9]+[[:space:]]+个模块 ]] && return 0
    [[ "$line" == *"散装 src/ 聚合 | 全量代码审计快照"* ]] && return 0
    [[ "$line" == *"_____                  ______"* ]] && return 0
    [[ "$line" == *"/ ___/____ _____ _____ /_  __/"* ]] && return 0
    [[ "$line" == *'__ `/ __ `/ __'* ]] && return 0
    [[ "$line" == *"___/ / /_/ / /_/ / /_/ // / / /"* ]] && return 0
    [[ "$line" =~ ^[[:space:]]*/____/ ]] && return 0
    [[ "$line" == usage:* ]] && return 0
    return 1
}

plain_info() {
    # Program chrome and interactive questions: no timestamp, no run-log noise.
    local rendered line
    rendered=$(printf '%b' "$*")
    while IFS= read -r line || [[ -n "$line" ]]; do
        printf '%s\n' "$line" >&2
    done <<< "$rendered"
}

_stamp_stream() {
    # Timestamp effective output lines received on stdin. Decorative/help
    # lines stay raw. Optional $1 appends the same stream to a run log.
    local log_path="${1:-}"
    local line ts log_dir
    if [[ -n "$log_path" ]]; then
        log_dir=$(dirname "$log_path")
        [[ -d "$log_dir" ]] || mkdir -p "$log_dir"
    fi
    while IFS= read -r line || [[ -n "$line" ]]; do
        if _is_chrome_line "$line"; then
            printf '%s\n' "$line"
        else
            ts=$(_now_ts)
            printf '[%s] %s\n' "$ts" "$line"
        fi
        if [[ -n "$log_path" ]]; then
            if _is_chrome_line "$line"; then
                printf '%s\n' "$line" >> "$log_path"
            else
                printf '[%s] %s\n' "$ts" "$line" >> "$log_path"
            fi
        fi
    done
}

_task_log_write() {
    # Shell messages are not children of run_cmd; append them directly so the
    # run .log also has one timestamped line for every human-facing message.
    local ts="$1" text="$2"
    if [[ -n "${SAGATRANS_RUN_LOG:-}" ]]; then
        local log_dir rendered line
        log_dir=$(dirname "$SAGATRANS_RUN_LOG")
        [[ -d "$log_dir" ]] || mkdir -p "$log_dir"
        rendered=$(printf '%b' "$text")
        while IFS= read -r line || [[ -n "$line" ]]; do
            if [[ -n "$line" ]]; then
                printf '[%s] %s\n' "$ts" "$line" >> "$SAGATRANS_RUN_LOG"
            else
                printf '\n' >> "$SAGATRANS_RUN_LOG"
            fi
        done <<< "$rendered"
    fi
}

_screen_write() {
    # Keep the raw line beginning with '[' (timestamp before ANSI color) so
    # downstream terminal capture and line-prefix checks remain deterministic.
    local ts="$1" color="$2" text="$3"
    local rendered line
    rendered=$(printf '%b' "$text")
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ -n "$line" ]]; then
            printf '[%s] %b%s%b\n' "$ts" "$color" "$line" "$NC" >&2
        else
            printf '\n' >&2
        fi
    done <<< "$rendered"
}

_log_emit() {
    local color="$1" level="$2"
    shift 2
    local ts message
    ts=$(_now_ts)
    message="[$level] $*"
    _task_log_write "$ts" "$message"
    _screen_write "$ts" "$color" "$message"
}

log_info() { _log_emit "$BLUE" "INFO" "$@"; }
log_ok()   { _log_emit "$GREEN" "OK" "$@"; }
log_warn() { _log_emit "$YELLOW" "WARN" "$@"; }
log_err()  { _log_emit "$RED" "ERR" "$@"; }

# ===========================
# Ctrl+C 防误触（Round 141）
# ===========================
PY_CHILD_ACTIVE=0
SIGINT_COUNT=0

handle_sigint() {
    # Python 子进程有同一套两段式保护：第一次警告并继续，第二次退出 130。
    # 子进程运行期间让 Python 独占处理，避免 shell/Python 重复告警。
    if [[ "${PY_CHILD_ACTIVE:-0}" == "1" ]]; then
        return 0
    fi
    SIGINT_COUNT=$((SIGINT_COUNT + 1))
    if [[ $SIGINT_COUNT -eq 1 ]]; then
        log_warn "检测到 Ctrl+C：当前任务尚未完成。若只是误触，请继续等待。"
        log_warn "若确认中止，请再按一次 Ctrl+C。已完成 chunk 与 DB 状态会保留，可断点续跑，不必从头重译。"
        return 0
    fi
    log_err "已确认中止（Ctrl+C x2）。进度已保存；再次运行本脚本会从数据库断点续跑。"
    exit 130
}

run_cmd() {
    # 长时间 Python 子命令统一走这里：rc=130 表示用户第二次 Ctrl+C，
    # 必须立即终止整个批次，不能把该章当普通失败后继续下一章。
    assert_instance_lock_intact
    PY_CHILD_ACTIVE=1
    set +e
    local rc=0
    if [[ -n "${SAGATRANS_RUN_LOG:-}" && -f "$PROJECT_ROOT/scripts/task_log_tee.py" ]]; then
        # Preserve the child's exit code; tee is only an audit side channel.
        "$@" 2>&1 | "${PYTHON:-python3}" "$PROJECT_ROOT/scripts/task_log_tee.py" "$SAGATRANS_RUN_LOG"
        local -a _pipe_status=("${PIPESTATUS[@]}")
        rc="${_pipe_status[0]:-1}"
        local tee_rc="${_pipe_status[1]:-1}"
        if [[ "$tee_rc" -ne 0 && "$rc" -eq 0 ]]; then
            log_err "任务日志 tee 失败（rc=$tee_rc）；按写命令日志失败处理"
            rc=1
        fi
    else
        # tee is the normal path; this fallback still stamps screen lines and
        # the run log so a missing/broken helper cannot silently drop the
        # timestamp contract.
        "$@" 2>&1 | _stamp_stream "${SAGATRANS_RUN_LOG:-}"
        local -a _pipe_status=("${PIPESTATUS[@]}")
        rc="${_pipe_status[0]:-1}"
    fi
    set -e
    PY_CHILD_ACTIVE=0
    # 长子进程期间若锁路径被删除/替换，下一处写操作前必须 fail-closed。
    assert_instance_lock_intact
    if [[ $rc -eq 130 ]]; then
        log_err "Python 任务已确认中止（exit=130）；已完成进度已保存，可断点续跑。"
        exit 130
    fi
    return $rc
}

trap 'handle_sigint' INT

finalize_task_log() {
    # The shell tee appends console lines after each Python child seals its own
    # view.  Recompute the seal once at shell exit so its hash covers the final
    # text log rather than an intermediate snapshot.
    if [[ -n "${SAGATRANS_RUN_ID:-}" && -f "$PROJECT_ROOT/scripts/task_log_finalize.py" ]]; then
        "${PYTHON:-python3}" "$PROJECT_ROOT/scripts/task_log_finalize.py" \
            --run-id "$SAGATRANS_RUN_ID" \
            --log-dir "${SAGATRANS_TASK_LOG_DIR:-$PROJECT_ROOT/output/logs/runs}" \
            >/dev/null 2>&1 || true
    fi
}

trap 'finalize_task_log' EXIT

# ===========================
# 帮助信息
# ===========================
usage() {
    cat <<EOF
用法: $0 <input.epub> [output_dir] [选项]
       $0 --clean-only                          # 独立清理模式，无需输入文件

选项:
  -f, --force              强制重新初始化章节 (覆盖已存在的 chunk)
  -n, --dry-run            仅跑流程，不实际调用 LLM (用 mock 后端)
  --skip-epub              跳过 EPUB 转换，直接用现有 input/ 下的 .md
  -r, --reset              清空所有历史状态 (删除 DB + output/)，重新开始
            -c, --clean              翻译完成后清理中间产物 (raw/literary/critic_report，保留 final.json 和 DB)
  --consistency            翻译+合并后跑 consistency 子命令，输出命名一致性差异报告
  --golden-gate           翻译+合并后跑 golden-gate 质量门禁（参考人工基线，不通过时仅 WARN）
  --allow-incomplete       放行硬闸：DIRTY 未收敛合并 / lint 未通过 / gate 未通过（默认全硬闸中止）
  --no-normalize           跳过成书样式规范化（finalize；引号/脚注制式/策略元语）
  --skip-deep-profile      跳过全书深读剖面（只生成/沿用抽样 v1 剖面；默认缺 v2 时自动深读）
  --clean-only             独立模式：仅清理中间产物后退出，无需输入文件
  --merge-only             跳过翻译，直接合并现有 final.json
  --auto-merge-on-failure  API 耗尽时自动合并已完成章节 (提示确认)
  --yes, -y                与 --auto-merge-on-failure 配合使用，跳过确认提示
  -h, --help               显示帮助

 环境变量 (临时覆盖配置，不修改磁盘 config.yaml；使用 __ 分隔嵌套键):
  SAGATRANS__LLM_BACKEND
  SAGATRANS__MODELS__<ROLE>__MODEL_NAME
  SAGATRANS__MODELS__<ROLE>__API_BASE
  SAGATRANS__MODELS__<ROLE>__API_KEY
  SAGATRANS__BOOK__TITLE_ZH
  其中 <ROLE> ∈ literal_translator | primary

 成品文件: output/<中文书名>.md（如 output/沙丘.md；未识别时回退 translated_full.md）
 Ctrl+C : 第一次警示并继续；再按一次才中止。DB 保留，可断点续跑。

示例:
  # 使用 config.yaml 默认配置 (推荐先编辑 config.yaml 选定后端/模型)
  $0 book.epub

  # 临时切到云 API 不改 yaml (Mistral 示例)
  SAGATRANS__MODELS__PRIMARY__API_BASE=https://api.mistral.ai/v1 \\
  SAGATRANS__MODELS__PRIMARY__API_KEY=\$MISTRAL_KEY \\
  SAGATRANS__MODELS__PRIMARY__MODEL_NAME=mistral-large \\
  $0 book.epub

  # 仅测试流程 (不消耗 token)
  SAGATRANS__LLM_BACKEND=mock $0 book.md output --dry-run

  # 独立清理中间产物（无需输入文件）
  $0 --clean-only

  # API 耗尽时自动合并已完成章节 (交互式)
  $0 book.epub --auto-merge-on-failure

  # API 耗尽时自动合并 (非交互式，跳过确认)
  $0 book.epub --auto-merge-on-failure --yes
EOF
}

# ===========================
# 参数解析
# ===========================
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -f|--force) FORCE_INIT=true; shift ;;
            -n|--dry-run) DRY_RUN=true; shift ;;
            --skip-epub) SKIP_EPUB_CONVERT=true; shift ;;
            -r|--reset) RESET=true; shift ;;
            -c|--clean) CLEAN_INTERMEDIATE=true; shift ;;
            --consistency) RUN_CONSISTENCY=true; shift ;;
            --merge-only) MERGE_ONLY=true; shift ;;
            --golden-gate) RUN_GOLDEN_GATE=true; shift ;;
            --allow-incomplete) ALLOW_INCOMPLETE=true; shift ;;
            --no-normalize) NO_NORMALIZE=true; shift ;;
            --skip-deep-profile) SKIP_DEEP_PROFILE=true; shift ;;
            --clean-only) CLEAN_ONLY=true; shift ;;
            --auto-merge-on-failure) AUTO_MERGE_ON_FAILURE=true; shift ;;
            --yes|-y) YES_MODE=true; shift ;;
            -h|--help) usage; exit 0 ;;
            -*) log_err "未知选项: $1"; usage; exit 1 ;;
            *)
                if [[ -z "$EPUB_FILE" ]]; then
                    EPUB_FILE="$1"
                elif [[ "$OUTPUT_DIR" == "output" ]]; then
                    OUTPUT_DIR="$1"
                else
                    log_err "过多的位置参数: $1"
                    usage
                    exit 1
                fi
                shift
                ;;
        esac
    done

    if [[ -z "$EPUB_FILE" && "$CLEAN_ONLY" != "true" && "$RESET" != "true" && "$MERGE_ONLY" != "true" ]]; then
        log_err "必须指定输入 EPUB 文件"
        usage
        exit 1
    fi
}

# ===========================
# 依赖检查
# ===========================
check_deps() {
    log_info "检查依赖..."

    # Python：解析一次，后续所有调用复用 "$PYTHON"。
    if [[ -z "$PYTHON" && -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
        PYTHON="$PROJECT_ROOT/.venv/bin/python"
    fi
    if [[ -z "$PYTHON" ]] && command -v python3 &>/dev/null; then
        PYTHON="$(command -v python3)"
    fi
    if [[ -z "$PYTHON" ]]; then
        log_err "需要 Python 3.10+；请设置 SAGATRANS_PYTHON=/path/to/python"
        exit 1
    fi
    if ! "$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        log_err "Python 版本过低（$PYTHON）；需要 >= 3.10"
        exit 1
    fi
    log_info "Python: $PYTHON ($("$PYTHON" --version 2>&1))"

    # 项目依赖
    cd "$PROJECT_ROOT"
    if [[ ! -f "src/translator_agent.py" ]]; then
        log_err "找不到 src/translator_agent.py，请在项目根目录运行"
        exit 1
    fi

    # 核心依赖（安装到同一个解释器，绝不依赖 PATH 上另一个 pip）
    if ! "$PYTHON" -c "import yaml, requests, psutil, json_repair" 2>/dev/null; then
        log_warn "缺少核心依赖，尝试安装..."
        run_cmd "$PYTHON" -m pip install -q -r requirements-core.txt || {
            log_err "核心依赖安装失败：$PYTHON -m pip install -r requirements-core.txt"
            exit 1
        }
    fi

    # SOCKS 代理依赖：requests 自身不带 SOCKS 实现，缺少 PySocks 时请求会在
    # 发出前报 "Missing dependencies for SOCKS support."（并非上游故障）。
    # 只检查 shell 环境；项目 .env 仅由 Config 读入，不会导出为进程代理变量。
    proxy_url=""
    for proxy_var in ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy; do
        proxy_val="${!proxy_var:-}"
        case "$proxy_val" in
            socks://*|socks5://*|socks5h://*|SOCKS://*|SOCKS5://*|SOCKS5H://*)
                proxy_url="$proxy_val"
                break
                ;;
        esac
    done
    if [[ -n "$proxy_url" ]] && ! "$PYTHON" -c "import socks" 2>/dev/null; then
        log_warn "检测到 SOCKS 代理，但当前解释器缺少 PySocks；尝试安装..."
        run_cmd "$PYTHON" -m pip install -q 'PySocks>=1.7.1' || true
        if ! "$PYTHON" -c "import socks" 2>/dev/null; then
            log_err "SOCKS 代理依赖缺失：$PYTHON"
            log_err "请执行：$PYTHON -m pip install 'PySocks>=1.7.1'"
            log_err "或设置 SAGATRANS_PYTHON 指向已安装 PySocks 的解释器；若无需代理，请 unset ALL_PROXY HTTPS_PROXY HTTP_PROXY"
            exit 1
        fi
    fi

    # System One / MoArk d3 判断后端：非 dry-run、非 merge-only 必装。
    if [[ "$DRY_RUN" != "true" && "$MERGE_ONLY" != "true" ]]; then
        if ! "$PYTHON" -c "import typesafe_sdk, httpx2" 2>/dev/null; then
            log_warn "缺少 System One 判断后端依赖，尝试安装..."
            run_cmd "$PYTHON" -m pip install -q -r requirements-core.txt || {
                log_err "System One 依赖安装失败：$PYTHON -m pip install -r requirements-core.txt"
                exit 1
            }
            if ! "$PYTHON" -c "import typesafe_sdk, httpx2" 2>/dev/null; then
                log_err "当前解释器仍缺少 typesafe_sdk/httpx2：$PYTHON"
                exit 1
            fi
        fi

        # 所有启用角色的 key 都必须能由 .env / config 解析；未解析的 ${...} 不算有效 key。
        if ! run_cmd "$PYTHON" - <<'PY'
import sys
from src.config import Config, api_key_env_hint, is_unresolved_api_key

cfg = Config()
if str(cfg.llm_backend).lower() == "mock":
    sys.exit(0)

missing = []
fallback_key = (cfg.openai_api or {}).get("api_key", "lm-studio")
for role in (cfg.role_models or {}):
    role_cfg = cfg.get_role_config(str(role)) or {}
    if role_cfg.get("backend", "openai_api") == "mock":
        continue
    key = role_cfg.get("api_key") or fallback_key
    if is_unresolved_api_key(key):
        missing.append((str(role), api_key_env_hint(str(role))))

section = cfg.get_section("typesafe") or {}
if section.get("enabled", True) is not False and is_unresolved_api_key(section.get("api_key")):
    missing.append(("system_one", api_key_env_hint("system_one")))

if missing:
    for role, hint in missing:
        print(f"{role}.api_key unresolved; set {hint}", file=sys.stderr)
    sys.exit(1)
PY
        then
            log_err "角色 API key 未配置：请按 .env.example 设置 LITERAL_TRANSLATOR_API_KEY / PRIMARY_API_KEY / SECONDARY_API_KEY / SYSTEM_ONE_API_KEY（旧名仍兼容）"
            exit 1
        fi
    fi

    # EPUB 转换依赖
    if [[ "$SKIP_EPUB_CONVERT" != "true" ]]; then
        "$PYTHON" -c "import ebooklib, bs4, lxml" 2>/dev/null || {
            log_warn "缺少 EPUB 依赖，尝试安装..."
            run_cmd "$PYTHON" -m pip install -q ebooklib beautifulsoup4 lxml
        }
    fi

    log_ok "依赖检查通过"
}

# ===========================
# 临时覆盖配置（不修改磁盘 config.yaml）
# 通过 SAGATRANS_* 环境变量实现：
#   SAGATRANS__LLM_BACKEND
#   SAGATRANS__MODELS__PRIMARY__MODEL_NAME
#   SAGATRANS__MODELS__PRIMARY__API_BASE
#   SAGATRANS__MODELS__PRIMARY__API_KEY
# ===========================

# ===========================
# EPUB -> Markdown
# ===========================
convert_epub() {
    log_info "切分输入 -> 章节 Markdown..."
    assert_instance_lock_intact
    mkdir -p "$PROJECT_ROOT/$CHAPTERS_DIR"

    # 使用聚合脚本的 split 子命令（支持 EPUB/TXT/MD 自动识别）。stdout 与
    # stderr 先落到同步临时文件；不能在命令结束后留下异步 process
    # substitution，否则最后几行诊断可能晚于脚本退出。
    local split_stdout split_stderr rc
    split_stdout=$(mktemp "/tmp/sagatrans-split-out.XXXXXX")
    split_stderr=$(mktemp "/tmp/sagatrans-split-err.XXXXXX")
    rc=0
    (cd "$PROJECT_ROOT" && "$PYTHON" -m src.translator_agent split \
        --input "$EPUB_FILE" \
        --input-dir "$PROJECT_ROOT/$CHAPTERS_DIR" \
        --input-format auto \
        --chapter-size 5000 \
        --min-chapter-size 1000) >"$split_stdout" 2>"$split_stderr" || rc=$?
    _stamp_stream < "$split_stderr" >&2
    rm -f -- "$split_stderr"
    if [[ $rc -ne 0 ]]; then
        rm -f -- "$split_stdout"
        log_err "切分失败"
        exit 1
    fi
    mapfile -t generated < "$split_stdout"
    rm -f -- "$split_stdout"

    if [[ ${#generated[@]} -eq 0 ]]; then
        log_err "未生成任何章节文件"
        exit 1
    fi

    log_ok "生成 ${#generated[@]} 个章节: ${generated[*]}"
    printf '%s\n' "${generated[@]}"
}

# ===========================
# 运行单章翻译
# ===========================
run_chapter() {
    local ch_file="$1"
    local ch_id=$(basename "$ch_file" .md)
    local force_flag=""

    [[ "$FORCE_INIT" == "true" ]] && force_flag="--force"

    log_info "=== 处理章节: $ch_id ==="

    # 1. 初始化（检查退出码）
    log_info "  初始化任务数据库..."
    if ! run_cmd "$PYTHON" -m src.translator_agent init --chapter "$ch_id" $force_flag; then
        log_err "  初始化失败: $ch_id"
        return 1
    fi

    # 2. 跑管线（显式捕获退出码，失败即返回非零，不装饰性报完成）
    log_info "  启动翻译管线..."
    local pipe_rc=0
    if [[ "$DRY_RUN" == "true" ]]; then
        log_warn "  [DRY RUN] 跳过实际 LLM 调用"
        # 可以用 mock 后端快速跑完
        run_cmd env SAGATRANS__LLM_BACKEND=mock "$PYTHON" -m src.translator_agent pipeline --chapter "$ch_id"
        pipe_rc=$?
    else
        run_cmd "$PYTHON" -m src.translator_agent pipeline --chapter "$ch_id"
        pipe_rc=$?
    fi

    if [[ $pipe_rc -ne 0 ]]; then
        local chapter_output_dir="$PROJECT_ROOT/output/$ch_id"
        local final_count=$(ls -1 "$chapter_output_dir"/*_final.json 2>/dev/null | wc -l)
        if [[ "$final_count" -gt 0 ]]; then
            log_warn "  章节 $ch_id 管线完成但有 chunk 质量未达标(fallback)，译文已写入 $chapter_output_dir/ ($final_count 个 final.json)"
        else
            log_err "  章节 $ch_id 管线失败 (exit=$pipe_rc)，完全无产出"
        fi
        return 1
    fi
    log_ok "  章节 $ch_id 管线通过"
}

# ===========================
# API 耗尽时合并已完成章节
# ===========================
prompt_merge_on_failure() {
    local failed_chapters=("$@")
    local failed_count=${#failed_chapters[@]}

    log_warn "API 耗尽导致 $failed_count 章翻译失败: ${failed_chapters[*]}"

    # 检查是否有任何 final.json 可供合并
    local total_final=0
    for ch_file in "$PROJECT_ROOT/$CHAPTERS_DIR"/ch*.md; do
        [[ -f "$ch_file" ]] || continue
        local ch_id=$(basename "$ch_file" .md)
        local count=$(ls -1 "$PROJECT_ROOT/output/$ch_id"/*_final.json 2>/dev/null | wc -l)
        total_final=$((total_final + count))
    done

    if [[ "$total_final" -eq 0 ]]; then
        log_err "没有任何 final.json 可供合并，无法继续。"
        return 1
    fi

    log_info "已产出 $total_final 个 final.json，缺失 $failed_count 章。"

    # --yes 模式：跳过确认
    if [[ "$YES_MODE" == "true" ]]; then
        log_info "(--yes) 自动确认合并..."
    else
        # 非交互式环境：自动合并
        if [[ ! -t 0 ]]; then
            log_warn "检测到非交互式环境，自动合并已完成章节。"
        else
            plain_info "是否合并已完成的章节？(y/N)"
            local response=""
            read -r response || true
            if [[ ! "$response" =~ ^[Yy]$ ]]; then
                log_info "用户取消合并，退出。"
                return 1
            fi
        fi
    fi

    log_info "执行合并..."
    merge_output "$CHAPTERS_DIR"
    return $?
}

# ===========================
# 并行运行所有章节
# ===========================
run_all_chapters() {
    local chapters=("$@")
    local total=${#chapters[@]}
    local ch_name

    log_info "开始翻译 $total 个章节 (顺序执行)..."

    local done=0
    local failed_count=0
    FAILED_CHAPTERS=()
    for ch_file in "${chapters[@]}"; do
        ch_name=$(basename "$ch_file" .md)
        if run_chapter "$ch_file"; then
            log_ok "  章节完成: $ch_name"
        else
            log_warn "  章节失败: $ch_name，继续下一章"
            failed_count=$((failed_count + 1))
            FAILED_CHAPTERS+=("$ch_name")
        fi
        done=$((done + 1))
        log_info "进度: $done/$total"
    done

    if [[ "$failed_count" -gt 0 ]]; then
        log_err "章节翻译完成，但有 $failed_count/$total 章失败"
        log_err "失败章节: ${FAILED_CHAPTERS[*]}"
        return 1
    fi
    log_ok "所有章节翻译完成"
}

# ===========================
# 合并输出
# ===========================
chapter_title() {
    local ch_id="$1"
    local ch_file="$PROJECT_ROOT/$CHAPTERS_DIR/${ch_id}.md"
    if [[ -f "$ch_file" ]]; then
        # 读取章节 md 首行 H1 标题（去除 # 前缀和首尾空白）
        local title
        title=$(head -10 "$ch_file" 2>/dev/null | grep -m1 '^# ' | sed 's/^# //' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        if [[ -n "$title" ]]; then
            echo "$title"
            return
        fi
    fi
    # 回退：返回章节 ID 本身
    echo "$ch_id"
}

book_output_path() {
    # 成品主文件名由统一解析器决定（中文书名.md；无中文题名时回退旧名）。
    local prefer_existing="${1:-false}"
    local out_file err_file rc output
    out_file=$(mktemp "/tmp/sagatrans-bookpath-out.XXXXXX")
    err_file=$(mktemp "/tmp/sagatrans-bookpath-err.XXXXXX")
    rc=0
    (
        cd "$PROJECT_ROOT" || exit 1
        "$PYTHON" -c 'import sys; from src.book_lint import resolve_book_output_path; print(resolve_book_output_path(project_root=sys.argv[1], output_dir=sys.argv[2], prefer_existing=(sys.argv[3] == "true")))' \
            "$PROJECT_ROOT" "$PROJECT_ROOT/$OUTPUT_DIR" "$prefer_existing"
    ) >"$out_file" 2>"$err_file" || rc=$?
    _stamp_stream < "$err_file" >&2
    rm -f -- "$err_file"
    if [[ $rc -ne 0 ]]; then
        rm -f -- "$out_file"
        return $rc
    fi
    output=$(cat "$out_file")
    rm -f -- "$out_file"
    printf '%s\n' "$output"
}

profile_schema_version() {
    # Read only the schema integer; corrupt/missing profiles are treated as 0.
    "$PYTHON" -c '
import json, sys
try:
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        data = json.load(fh)
    print(int(data.get("schema_version") or 0))
except Exception:
    print(0)
' "$1"
}

profile_is_deep() {
# schema_version=2 alone is not enough: shallow Round 131 profiles are also
# v2 but have no deep_read block.  New deep artifacts must explicitly say
# complete=true; failed/empty deep runs are fail-open for translation but still
# request an upgrade next time.  Early artifacts without the bit stay accepted.
    "$PYTHON" -c '
import json, sys
try:
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        data = json.load(fh)
    deep = data.get("deep_read")
    gen = data.get("generation")
    params = gen.get("params") if isinstance(gen, dict) else None
    if isinstance(deep, dict) and deep:
        ok = bool(deep.get("complete")) if "complete" in deep else True
    else:
        ok = isinstance(params, dict) and params.get("mode") == "deep"
    print("true" if ok else "false")
except Exception:
    print("false")
' "$1"
}

profile_source_status() {
# Round 158: a deep profile must name the chapter bytes it actually read.
# Missing lineage is "untracked" (legacy), changed bytes are "stale"; both
# request a fresh deep read unless the operator explicitly passed
# --skip-deep-profile.
    "$PYTHON" -c '
import sys
from pathlib import Path
from src.artifact_freshness import profile_source_freshness
from src.style_profiler import load_profile
try:
    prof = load_profile(Path(sys.argv[1]))
    res = profile_source_freshness(prof, Path.cwd())
    print(res.get("status") or "unknown")
except Exception:
    print("unknown")
' "$1" 2>/dev/null || echo "unknown"
}

ensure_book_profile() {
    local profile_file="$PROJECT_ROOT/input/book_profile.json"
    if [[ "$DRY_RUN" == "true" ]]; then
        [[ -f "$profile_file" ]] && log_info "Dry-run: 检测到风格剖面 input/book_profile.json" \
            || log_info "Dry-run: 跳过风格剖面生成（无 LLM 调用）"
        return 0
    fi

    local schema=0
    local deep=false
    local source_status="missing"
    [[ -f "$profile_file" ]] && schema=$(profile_schema_version "$profile_file" 2>/dev/null || echo 0)
    [[ -f "$profile_file" ]] && deep=$(profile_is_deep "$profile_file" 2>/dev/null || echo false)
    [[ -f "$profile_file" ]] && source_status=$(profile_source_status "$profile_file" 2>/dev/null || echo "unknown")
    if [[ "$SKIP_DEEP_PROFILE" == "true" ]]; then
        if [[ -f "$profile_file" ]]; then
            log_info "跳过全书深读剖面（--skip-deep-profile），沿用现有 input/book_profile.json"
        else
            log_info "跳过全书深读剖面（--skip-deep-profile），抽样生成 v1 input/book_profile.json ..."
            if ! run_cmd "$PYTHON" -m src.translator_agent style-profile; then
                log_warn "  style-profile 失败 — 本次使用 config.yaml 中性基线（不注入作品特定先验）"
            fi
        fi
        return 0
    fi

    if [[ -f "$profile_file" && "$schema" -ge 2 && "$deep" == "true" && "$source_status" == "fresh" ]]; then
        log_info "检测到已完成深读且与章源一致的 v${schema} 剖面；跳过深读（重建图谱仍会执行）"
        return 0
    fi
    if [[ -f "$profile_file" && "$deep" == "true" && "$source_status" != "fresh" ]]; then
        log_warn "剖面章源血缘=${source_status}：按 Round 158 规则默认重新深读（--skip-deep-profile 可显式沿用旧剖面）"
    fi
    if [[ -f "$profile_file" ]]; then
        log_info "检测到 v${schema} 剖面（deep_read=${deep}）；升级为全书深读 v2（L1/L2 校验，失败则保留旧剖面）..."
    else
        log_info "未找到风格剖面；先抽样建立基础剖面，再全书分段深读生成 v2 ..."
    fi

    if run_cmd "$PYTHON" -m src.translator_agent style-profile --deep; then
        local new_schema=0
        local new_deep=false
        [[ -f "$profile_file" ]] && new_schema=$(profile_schema_version "$profile_file" 2>/dev/null || echo 0)
        [[ -f "$profile_file" ]] && new_deep=$(profile_is_deep "$profile_file" 2>/dev/null || echo false)
        if [[ -f "$profile_file" && "$new_schema" -ge 2 && "$new_deep" == "true" ]]; then
            log_ok "全书深读剖面已生成：input/book_profile.json"
        else
            log_warn "style-profile --deep 返回成功，但未检测到 deep_read 完成标记（schema=${new_schema}, deep=${new_deep}）；保留现有剖面并继续"
        fi
        return 0
    fi
    log_warn "全书深读失败（fail-open）；保留已有剖面或回退抽样剖面"
    if [[ ! -f "$profile_file" ]]; then
        if ! run_cmd "$PYTHON" -m src.translator_agent style-profile; then
            log_warn "  抽样 style-profile 亦失败 — 本次使用 config.yaml 中性基线（不注入作品特定先验）"
        fi
    fi
    return 0
}

prepare_book_surface_contracts() {
    if [[ "$DRY_RUN" == "true" ]]; then
        log_info "Dry-run: 跳过标题契约 / 源术语表生成"
        return 0
    fi
    log_info "生成章节标题契约 (title-contract --apply --translate)..."
    if ! run_cmd "$PYTHON" -m src.translator_agent title-contract --apply --translate; then
        log_err "标题契约生成失败：正文标题仍未完全汉化；为避免交付英文标题，终止"
        exit 1
    fi
    log_info "提取源书权威术语表 (source-glossary --apply)..."
    if ! run_cmd "$PYTHON" -m src.translator_agent source-glossary --apply; then
        log_err "源术语表提取命令失败"
        exit 1
    fi
    # 生产交付必须启用表层终检。旧项目/测试 fixture 未设置此变量时，gate ⑲
    # 保持 not_applicable；一键脚本则明确进入 fail-closed 模式。
    export SAGATRANS_REQUIRE_BOOK_SURFACE=1
    log_ok "成书表层契约已就绪（title_contract.json / source_glossary.json）"
}

rebuild_story_graph() {
    if [[ "$DRY_RUN" == "true" ]]; then
        log_info "Dry-run: 跳过 story-graph 重建"
        return 0
    fi
    log_info "重建全书确定性故事图 (story-graph)..."
    if run_cmd "$PYTHON" -m src.translator_agent story-graph; then
        log_ok "故事图已更新：input/story_graph.json"
    else
        log_warn "story-graph 构建失败（fail-open：翻译/交付流程继续）"
    fi
    return 0
}

merge_output() {
    local chapters_dir="$1"
    # 注意：$OUTPUT_DIR 仅控制最终合并文件路径，中间产物始终写入 output/<chapter_id>/
    local legacy_output_file="$PROJECT_ROOT/$OUTPUT_DIR/translated_full.md"
    local output_file
    output_file=$(book_output_path) || {
        log_err "无法解析成品译稿文件名"
        return 1
    }
    local output_name
    output_name=$(basename "$output_file")
    if [[ "$output_file" == "$legacy_output_file" ]]; then
        log_warn "未识别到中文书名，成品沿用 translated_full.md；可在 config.yaml 的 book.title_zh 显式指定。"
    fi
    local missing_count=0
    local incomplete_count=0
    local total_chapters=0

    log_info "合并译文 -> $output_file"

    mkdir -p "$(dirname "$output_file")"

    # Q1 修复：fallback 告警独立写入 QA_REPORT.md，不污染译文正文
    local qa_report_file="$PROJECT_ROOT/$OUTPUT_DIR/QA_REPORT.md"
    : > "$qa_report_file"
    echo "# 译文质量验收报告 (QA Report)" > "$qa_report_file"
    echo "" >> "$qa_report_file"
    echo "本文件记录未通过自动化验收、以 fallback 最后一版润色稿收录的章节。译文正文 ($output_name) 不含本告警。" >> "$qa_report_file"
    echo "" >> "$qa_report_file"
    export QA_REPORT_FILE="$qa_report_file"

    # 按章节号自然序合并 final.json。直接展开 shell glob 会得到
    # ch100→ch109→ch11 的字典序，143 章成书从 ch11 起整段错位。
    local chapter_files=()
    mapfile -t chapter_files < <(
        find "$PROJECT_ROOT/$CHAPTERS_DIR" -maxdepth 1 -type f \
            -name 'ch*.md' -print | sort -V
    )
    for ch_file in "${chapter_files[@]}"; do
        local ch_id=$(basename "$ch_file" .md)
        total_chapters=$((total_chapters + 1))
        # 找出该章节的所有 final.json（每个 chunk 一个）
        local chapter_output_dir="$PROJECT_ROOT/output/$ch_id"
        local chunk_files=($(ls -1 "$chapter_output_dir"/*_final.json 2>/dev/null | sort -V))
        # 与 DB 任务数交叉校验：章节 final 数应等于 chunk_tasks 该章任务数
        local db_count=0
        if [[ -f "$PROJECT_ROOT/db/workflow.db" ]]; then
            db_count=$("$PYTHON" -c "
import sqlite3, sys
try:
    c = sqlite3.connect('$PROJECT_ROOT/db/workflow.db')
    print(c.execute(\"SELECT COUNT(*) FROM chunk_tasks WHERE chapter_id = ?\", ('$ch_id',)).fetchone()[0])
except Exception:
    print(0)
" 2>/dev/null)
            [[ -z "$db_count" ]] && db_count=0
        fi
        if [[ ${#chunk_files[@]} -eq 0 ]]; then
            log_warn "  缺少 $chapter_output_dir/*_final.json，跳过"
            missing_count=$((missing_count + 1))
            continue
        fi
        if [[ "$db_count" -gt 0 && "${#chunk_files[@]}" -ne "$db_count" ]]; then
            log_warn "  章节 $ch_id 不完整：DB 任务 $db_count 个，final.json ${#chunk_files[@]} 个"
            incomplete_count=$((incomplete_count + 1))
        fi
        # 规范章节标题：每章统一生成单一 H1，去除 chunk 内嵌的错位/无 # 标题
        # 经循环 stdout 写出（与 python 共用同一重定向 fd，避免 >> 被 > 覆盖）
        # Round 119 T5: 默认 auto（编号章节双语；命名标题无可验证中译时保留源 H1），
        # 见 config.book.chapter_titles
        local ch_head=""
        ch_head=$("$PYTHON" -c "from src.book_lint import chapter_heading; print(chapter_heading('$PROJECT_ROOT', '$ch_id'))" 2>/dev/null) || true
        [[ -z "$ch_head" ]] && ch_head=$(chapter_title "$ch_id")
        echo "# $ch_head"
        echo ""
        local chunk_idx=0
        for final_file in "${chunk_files[@]}"; do
            FINAL_FILE="$final_file" CH_ID="$ch_id" CH_IDX="$chunk_idx" QA_REPORT_FILE="$qa_report_file" "$PYTHON" -c '
import json, os, re
f = os.environ["FINAL_FILE"]; ch = os.environ["CH_ID"]; idx = os.environ["CH_IDX"]
data = json.load(open(f, encoding="utf-8"))
text = data.get("text", "") if isinstance(data, dict) else str(data)
meta = (data.get("metadata") or {}) if isinstance(data, dict) else {}
if meta.get("fallback"):
    reason = meta.get("judge_reason", "未通过 Critic 阈值审查")
    with open(os.environ.get("QA_REPORT_FILE", "/dev/null"), "a", encoding="utf-8") as qa:
        qa.write(f"## {ch}\n")
        qa.write(f"- 状态: 未通过自动化验收（已 fallback 收录最后一版润色稿）\n")
        qa.write(f"- 原因: {reason}\n\n")
# Round 119 T5: 页眉/版本行残留 + 内嵌章节标题统一走 src.book_lint.postprocess_chunk_text
try:
    from src.book_lint import postprocess_chunk_text
    text = postprocess_chunk_text(text, ch, idx)
except Exception:
    head = re.compile(r"^\s*#?\s*第[一二三四五六七八九十百千零\d]+\s*[章.。]")
    text = "\n".join(l for l in text.split("\n") if not head.match(l.strip()))
# 脚注按 chunk 加命名空间，消除跨 chunk 同名标签碰撞
keys = set(re.findall(r"\[\^([^\]]+)\]", text))
if keys:
    pref = f"{ch}_c{idx}"
    text = re.sub(r"\[\^([^\]]+)\]", lambda m: f"[^{pref}_{m.group(1)}]", text)
print(text)
print()
' 2>/dev/null
            chunk_idx=$((chunk_idx + 1))
        done
    done > "$output_file"

    log_ok "合并完成: $output_file ($(wc -c < "$output_file") bytes)"

    # 残缺校验：存在章节但无 final.json 或 chunk 数不匹配 → 译文不完整，必须非零退出
    if [[ "$missing_count" -gt 0 || "$incomplete_count" -gt 0 ]]; then
        log_err "合并残缺：共 $total_chapters 章，缺失 $missing_count 章，不完整 $incomplete_count 章（译文不完整）"
        return 1
    fi
    if [[ "$output_file" != "$legacy_output_file" && -f "$legacy_output_file" ]]; then
        rm -f "$legacy_output_file"
        log_info "已移除旧文件名 translated_full.md（成品主文件: $output_name）"
    fi
    return 0
}


# ===========================
# 清理中间产物（保守策略）
# ===========================
clean_intermediate() {
    log_info "清理中间产物（保守策略）..."
    assert_instance_lock_intact

    local deleted_count=0
    local saved_count=0
    local saved_size=0
    local final_output
    local legacy_output="$PROJECT_ROOT/$OUTPUT_DIR/translated_full.md"
    final_output=$(book_output_path true) || final_output="$legacy_output"

    for pattern in "*_raw.json" "*_literary.json" "*_literary_v*.json" \
                   "*_critic_report.json" "*_rewrite_meta_v*.json"; do
        while IFS= read -r -d '' f; do
            rm -f "$f"
            deleted_count=$((deleted_count + 1))
        done < <(find "$PROJECT_ROOT/output" -name "$pattern" -type f -print0 2>/dev/null)
    done

    for f in "$PROJECT_ROOT/db/workflow.db" "$PROJECT_ROOT/db/decision_db.sqlite" \
             "$final_output" "$legacy_output"; do
        if [[ -f "$f" ]]; then
            saved_count=$((saved_count + 1))
            saved_size=$((saved_size + $(stat -c%s "$f" 2>/dev/null || stat -f%z "$f")))
        fi
    done
    local final_count=$(find "$PROJECT_ROOT/output" -name "*_final.json" -type f 2>/dev/null | wc -l)
    saved_count=$((saved_count + final_count))

    log_ok "已清理 $deleted_count 个中间文件"
    log_ok "保留: DB (workflow.db + decision_db.sqlite) + $final_count 个 final.json + $(basename "$final_output") (~${saved_size} bytes)"
}


# ===========================
# 清空历史状态（--reset）
# ===========================
reset_state() {
    assert_instance_lock_intact
    local confirm_msg="即将清空所有历史翻译数据：\n  - 任务数据库 (db/workflow.db)\n  - 决策数据库 (db/decision_db.sqlite)\n  - 全部输出文件 (output/)\n  - 章节源文件 (input/ —— 下次运行时会从 EPUB 重新生成)"
    
    if [[ -t 0 ]]; then
        log_warn "$confirm_msg"
        # 提示直写 /dev/tty（stderr 被管道/过滤器接走时也能立即显示；此前 perl -p
        # 行缓冲会让无换行的提示等到按键后才出现）；无 /dev/tty 时退回 stderr。
        if { printf '确认清空？[y/N] ' >/dev/tty; } 2>/dev/null; then
            read -r reply </dev/tty || reply=""
        else
            printf '确认清空？[y/N] ' >&2
            read -r reply || reply=""
        fi
        [[ "$reply" != "y" && "$reply" != "Y" ]] && { log_info "已取消"; exit 0; }
    fi

    log_info "清空历史状态..."

    # reset 会删除整个 output/（含当前 run log）。当前运行的日志不是历史
    # 翻译产物，先快照到仓库外，清空后再恢复，保证 reset 事件与前半段日志
    # 仍能被本次 run 的封存哈希覆盖。
    local run_log_snapshot=""
    if [[ -n "${SAGATRANS_RUN_LOG:-}" && -f "$SAGATRANS_RUN_LOG" ]]; then
        # 固定放 /tmp：TMPDIR 可能被调用方指到 project/output 内。
        run_log_snapshot=$(mktemp "/tmp/sagatrans-reset-runlog.XXXXXX")
        if ! cp -- "$SAGATRANS_RUN_LOG" "$run_log_snapshot"; then
            rm -f -- "$run_log_snapshot"
            log_err "reset 中止：当前 run log 快照复制失败"
            exit 1
        fi
        local source_log_bytes snapshot_bytes
        source_log_bytes=$(wc -c < "$SAGATRANS_RUN_LOG")
        snapshot_bytes=$(wc -c < "$run_log_snapshot")
        if [[ "$source_log_bytes" -ne "$snapshot_bytes" ]]; then
            rm -f -- "$run_log_snapshot"
            log_err "reset 中止：run log 快照字节数不一致 ($source_log_bytes != $snapshot_bytes)"
            exit 1
        fi
    fi

    rm -rf "$PROJECT_ROOT/db/workflow.db" "$PROJECT_ROOT/db/workflow.db-shm" "$PROJECT_ROOT/db/workflow.db-wal"
    rm -rf "$PROJECT_ROOT/db/decision_db.sqlite" "$PROJECT_ROOT/db/decision_db.sqlite-shm" "$PROJECT_ROOT/db/decision_db.sqlite-wal"
    # verse chunk 标签（db/chunk_tags.json）是作品级状态，旧书残留会污染新书 verse 通道
    rm -f "$PROJECT_ROOT/db/chunk_tags.json"
    local final_output
    final_output=$(book_output_path true 2>/dev/null) || final_output="$PROJECT_ROOT/$OUTPUT_DIR/translated_full.md"
    rm -rf "$PROJECT_ROOT/output"
    rm -f "$PROJECT_ROOT/$OUTPUT_DIR/translated_full.md" "$final_output"
    rm -rf "$PROJECT_ROOT/$CHAPTERS_DIR"

    if [[ -n "$run_log_snapshot" ]]; then
        mkdir -p "$(dirname "$SAGATRANS_RUN_LOG")"
        if ! cp -- "$run_log_snapshot" "$SAGATRANS_RUN_LOG"; then
            log_err "reset 后恢复 run log 失败；快照仍保留在 $run_log_snapshot"
            exit 1
        fi
        rm -f -- "$run_log_snapshot"
    fi

    log_ok "历史状态已清空（input/ 已删除，下次运行会自动从 EPUB 重新切分）"
}


# ===========================
# 主流程
# ===========================

# ────────────────────────────────────────────────────────────────────
# Round 130: 单实例守卫（外部审计①）——与 src/main.py::acquire_instance_lock
# 共用同一把 flock 文件（flock(1) 与 fcntl.flock 底层同源，互相阻塞）。
# 应急绕过：SAGATRANS_ALLOW_CONCURRENT=1（会打警告，风险自担）。
# ────────────────────────────────────────────────────────────────────
_lock_guard_path() {
    local primary="$1"
    if [[ -n "${SAGATRANS_GUARD_LOCK_PATH:-}" ]]; then
        printf '%s\n' "$SAGATRANS_GUARD_LOCK_PATH"
        return 0
    fi
    local runtime_dir="${SAGATRANS_LOCK_RUNTIME_DIR:-/tmp}"
    local canonical digest uid
    canonical=$(realpath -m -- "$primary")
    digest=$(printf '%s' "$canonical" | sha256sum | awk '{print $1}')
    uid="${UID:-$(id -u)}"
    printf '%s/sagatrans-%s-%s.lock\n' "$runtime_dir" "$uid" "${digest:0:16}"
}

_assert_lock_fd_identity() {
    local fd="$1" path="$2" label="$3"
    local fd_id path_id
    fd_id=$(stat -Lc '%d:%i' "/proc/$$/fd/$fd" 2>/dev/null) || {
        log_err "⛔ [Lock] ${label} FD $fd 已失效；为防止双写，流程中止"
        exit 1
    }
    path_id=$(stat -Lc '%d:%i' "$path" 2>/dev/null) || {
        log_err "⛔ [Lock] ${label}路径不存在：$path；旧 FD 仍指向已删除 inode，流程中止"
        exit 1
    }
    if [[ "$fd_id" != "$path_id" ]]; then
        log_err "⛔ [Lock] ${label} inode 已被替换（fd=$fd_id path=$path_id）：$path"
        log_err "   这会让新旧实例各自持锁并双写；已 fail-closed 中止。"
        exit 1
    fi
}

assert_instance_lock_intact() {
    [[ "${SAGATRANS_LOCK_HELD:-0}" == "1" ]] || return 0
    if [[ "$LOCK_PRIMARY_HELD" == "1" && -n "$LOCK_FILE" ]]; then
        _assert_lock_fd_identity 9 "$LOCK_FILE" "主锁"
    fi
    if [[ "$LOCK_GUARD_HELD" == "1" && -n "$LOCK_GUARD_FILE" ]]; then
        _assert_lock_fd_identity 8 "$LOCK_GUARD_FILE" "运行期副锁"
    fi
}

acquire_instance_lock() {
    LOCK_FILE="${SAGATRANS_LOCK_PATH:-$PROJECT_ROOT/db/.sagatrans.lock}"
    mkdir -p "$(dirname "$LOCK_FILE")"
    exec 9>>"$LOCK_FILE"
    if ! flock -n 9; then
        local holder
        holder=$(head -c 200 "$LOCK_FILE" 2>/dev/null | tr '\n' ' ')
        if [[ "${SAGATRANS_ALLOW_CONCURRENT:-}" == "1" ]]; then
            log_warn "⚠️ [Lock] 已有 SagaTrans 实例在运行（${holder:-未知}）——SAGATRANS_ALLOW_CONCURRENT=1 放行"
        else
            log_err "⛔ [Lock] 已有 SagaTrans 实例在运行：${holder:-未知}"
            log_err "   锁文件: $LOCK_FILE；确认无残留进程后可设 SAGATRANS_ALLOW_CONCURRENT=1 强制放行（风险自担）"
            exit 1
        fi
    else
        LOCK_PRIMARY_HELD=1
        printf 'pid=%s started=%s cmd=translate_book.sh %s\n' "$$" "$(date '+%F %T')" "$*" >&9

        LOCK_GUARD_FILE="$(_lock_guard_path "$LOCK_FILE")"
        mkdir -p "$(dirname "$LOCK_GUARD_FILE")"
        exec 8>>"$LOCK_GUARD_FILE"
        if ! flock -n 8; then
            local guard_holder
            guard_holder=$(head -c 200 "$LOCK_GUARD_FILE" 2>/dev/null | tr '\n' ' ')
            if [[ "${SAGATRANS_ALLOW_CONCURRENT:-}" == "1" ]]; then
                log_warn "⚠️ [Lock] 运行期副锁已被持有（${guard_holder:-未知}）——SAGATRANS_ALLOW_CONCURRENT=1 放行"
            else
                log_err "⛔ [Lock] 运行期副锁已被持有：${guard_holder:-未知}"
                log_err "   副锁: $LOCK_GUARD_FILE；主锁路径可能曾被替换，拒绝双写风险。"
                exit 1
            fi
        else
            LOCK_GUARD_HELD=1
            printf 'pid=%s started=%s cmd=translate_book.sh %s\n' "$$" "$(date '+%F %T')" "$*" >&8
        fi

        assert_instance_lock_intact
        export SAGATRANS_LOCK_HELD=1
    fi
}

main() {
    parse_args "$@"

    # Round 130: 单实例守卫（先于任何破坏性操作；审计①）
    acquire_instance_lock "$@"

    # Round 158 Phase 0: one run_id for the whole one-click flow.  Every
    # child `src.translator_agent` process inherits it, so their JSONL events
    # form one monotonic, cross-process audit stream.
    if [[ -z "${SAGATRANS_RUN_ID:-}" ]]; then
        SAGATRANS_RUN_ID="$(TZ=Asia/Shanghai date '+%Y%m%dT%H%M%S')-$$"
        export SAGATRANS_RUN_ID
    fi
    mkdir -p "$PROJECT_ROOT/output/logs/runs"
    export SAGATRANS_TASK_LOG_DIR="$PROJECT_ROOT/output/logs/runs"
    export SAGATRANS_RUN_LOG="$SAGATRANS_TASK_LOG_DIR/$SAGATRANS_RUN_ID.log"
    log_info "运行 ID: $SAGATRANS_RUN_ID"

    # --clean-only 独立模式：清理中间产物后退出
    if [[ "$CLEAN_ONLY" == "true" ]]; then
        cd "$PROJECT_ROOT"
        clean_intermediate
        exit 0
    fi

    # --reset 独立模式：清空全部历史后退出；若后续还有翻译流程则顺延执行
    if [[ "$RESET" == "true" ]]; then
        cd "$PROJECT_ROOT"
        reset_state
        # 若只有 --reset 没有输入文件，重置后退出
        if [[ -z "$EPUB_FILE" && "$SKIP_EPUB_CONVERT" != "true" ]]; then
            log_info "已清空全部工作区。下次运行请指定 EPUB 文件："
            log_info "  $0 book.epub"
            exit 0
        fi
    fi

    plain_info "========================================"
    plain_info "SagaTrans 一键翻译"
    log_info "输入: $EPUB_FILE"
    log_info "输出目录: $OUTPUT_DIR"
    log_info "后端: ${SAGATRANS__LLM_BACKEND:-config.yaml}"
    local active_env_overrides=$(env | grep '^SAGATRANS__' | cut -d= -f1 | tr '\n' ' ' || true)
    [[ -n "$active_env_overrides" ]] && log_info "运行时 env 覆盖: $active_env_overrides"
    log_info "强制重建: $FORCE_INIT"
    log_info "清空历史: $RESET"
    log_info "Dry-run: $DRY_RUN"
    log_info "清理中间产物: $CLEAN_INTERMEDIATE"
    log_info "一致性校验: $RUN_CONSISTENCY"
    log_info "允许不完整合并: $ALLOW_INCOMPLETE"
    log_info "样式规范化: $([[ "$NO_NORMALIZE" == "true" ]] && echo 跳过 || echo 启用)"
    log_info "全书终检修复: 启用（finalize 后、merge 前，有证据才改）"
    plain_info "========================================"

    cd "$PROJECT_ROOT"

    check_deps

    if [[ "$MERGE_ONLY" == "true" ]]; then
        log_info "仅合并模式（--merge-only）：跳过切分/翻译，直接合并现有 final.json"
        prepare_book_surface_contracts
    else
        # 1. EPUB 转换
        local chapter_files=()
        if [[ "$SKIP_EPUB_CONVERT" == "true" ]]; then
            log_info "跳过 EPUB 转换，使用现有 input/"
            chapter_files=($(ls -1 "$CHAPTERS_DIR"/ch*.md 2>/dev/null | sort))
            [[ ${#chapter_files[@]} -eq 0 ]] && { log_err "input/ 下无章节文件"; exit 1; }
        else
            mapfile -t chapter_files < <(convert_epub)
            # convert_epub 在进程替换子壳中运行，其内部 exit 1 传不回来；此处兜底终止
            [[ ${#chapter_files[@]} -eq 0 ]] && { log_err "章节切分未产出任何文件，终止。"; exit 1; }
        fi

        # 1.5 Round 117/131: 动态风格剖面；缺 v2 时自动全书深读，失败 fail-open。
        ensure_book_profile

        # 1.6 成书表层契约必须先于 merge 建立：merge 的 chapter_heading()
        # 以 title_contract.json 为唯一标题权威；新增 EPUB 术语表则用于
        # 交付前确认权威中文译名确实落入成稿。
        prepare_book_surface_contracts

        # 2. 并行翻译所有章节
        if ! run_all_chapters "${chapter_files[@]}"; then
            if [[ "$AUTO_MERGE_ON_FAILURE" == "true" ]]; then
                log_warn "部分章节翻译失败，尝试自动合并已完成章节..."
                prompt_merge_on_failure "${FAILED_CHAPTERS[@]}"
                exit $?
            else
                log_err "部分章节翻译失败，继续合并（已产出的章节仍会被收录）"
            fi
        fi

        # Round 147: 全书失败块救援。每章内已自动救援；这里收口上一轮遗留
        # PF / 旧 safety-net fallback，预算仍由 pipeline.rescue 统一约束。
        if [[ "$DRY_RUN" != "true" ]]; then
            log_info "运行全书残余失败块救援 (rescue)..."
            if run_cmd "$PYTHON" -m src.translator_agent rescue --apply --all; then
                log_ok "rescue 完成（无剩余可救援块）"
            else
                log_warn "rescue 后仍有隔离失败块；继续进入 consolidate/gate，由门禁拦截"
            fi
        fi
    fi

    # 2.5 T2: 全书决策收敛闭环 — 重跑所有 DIRTY 章节；未收敛禁止合并
    if [[ "$DRY_RUN" == "true" ]]; then
        log_info "Dry-run: 跳过 consolidate（避免真实 LLM 调用）"
    else
        log_info "运行全书决策收敛 (consolidate)..."
        if run_cmd "$PYTHON" -m src.translator_agent consolidate --max-rounds "${SAGATRANS_CONSOLIDATE_MAX_ROUNDS:-3}"; then
            log_ok "consolidate 收敛（DIRTY=0）"
        else
            if [[ "$ALLOW_INCOMPLETE" == "true" ]]; then
                log_warn "consolidate 未收敛（--allow-incomplete 放行，仍将合并）"
            else
                log_err "consolidate 未收敛：仍有未完成任务或待核销决策（DIRTY/FAILED/PERMANENTLY_FAILED），禁止合并（--allow-incomplete 可强放行）"
                exit 1
            fi
        fi
        # merge 前置硬闸（双保险）: 只有全部 chunk 都是 COMPLETED 才能合并。
        # 旧实现只查 DIRTY，导致 DIRTY=0 + PF=1 仍可能绕过这里进入 merge。
        # 查询失败也必须 fail-closed，不能把“无法核验”当成绿灯。
        local gate_info gate_rc non_completed gate_dist gate_samples
        gate_rc=0
        gate_info=$("$PYTHON" -c '
import json
import sqlite3
import sys
from collections import Counter

try:
    conn = sqlite3.connect(sys.argv[1])
    rows = conn.execute(
        "SELECT chunk_id, state FROM chunk_tasks WHERE state != ? ORDER BY chunk_id",
        ("COMPLETED",),
    ).fetchall()
except Exception as exc:
    print(f"ERROR\t{type(exc).__name__}: {exc}\t")
    raise SystemExit(3)

counts = Counter(str(state or "UNKNOWN") for _, state in rows)
dist = json.dumps(dict(sorted(counts.items())), ensure_ascii=False,
                  separators=(",", ":"))
samples = ",".join(str(chunk_id) for chunk_id, _ in rows[:12])
print(f"{len(rows)}\t{dist}\t{samples}")
' "$PROJECT_ROOT/db/workflow.db" 2>/dev/null) || gate_rc=$?
        if [[ $gate_rc -ne 0 ]]; then
            if [[ "$ALLOW_INCOMPLETE" == "true" ]]; then
                log_warn "merge 硬闸: 任务状态无法核验（--allow-incomplete 放行，风险自担）"
            else
                log_err "merge 硬闸: 无法核验 chunk_tasks 状态，中止合并"
                exit 1
            fi
        else
            IFS=$'\t' read -r non_completed gate_dist gate_samples <<< "$gate_info"
            if [[ "${non_completed:-0}" -gt 0 ]]; then
                if [[ "$ALLOW_INCOMPLETE" == "true" ]]; then
                    log_warn "merge 硬闸: 非 COMPLETED=${non_completed} ${gate_dist} 样例=${gate_samples:-无}（--allow-incomplete 放行）"
                else
                    log_err "merge 硬闸: 非 COMPLETED=${non_completed} ${gate_dist} 样例=${gate_samples:-无} > 0，中止合并（--allow-incomplete 可强放行）"
                    exit 1
                fi
            fi
        fi
    fi

    # 2.55 Round 131: 在实体注册和译稿稳定后重建全书图谱（纯确定性，无 LLM）。
    rebuild_story_graph

    # 2.6 T5: 成书样式规范化（finalize，作用于 final.json；无 LLM 调用）
    if [[ "$NO_NORMALIZE" == "true" ]]; then
        log_warn "跳过样式规范化（--no-normalize）"
    else
        log_info "运行成书样式规范化 (finalize)..."
        if run_cmd "$PYTHON" -m src.translator_agent finalize --apply; then
            log_ok "样式规范化完成（详见 output/finalize_diff.md）"
        else
            log_err "finalize 失败"
            exit 1
        fi
    fi

    # 2.7 全书终检修复（纯确定性，无 LLM）。
    # 只修 source/raw/literary 能逐项证明的实体错位、机械可证的同位语污染、
    # 已证实错误的注释定义，以及夹在可靠前后锚点之间的正文段漏译；每条改动
    # 都有 final.json 备份和哈希 manifest。
    # 未决高/严重风险必须让流程中止，不能把“检测到了”继续带到 merge。
    log_info "运行全书终检修复 (book-repair)..."
    if run_cmd "$PYTHON" -m src.translator_agent book-repair --apply; then
        log_ok "全书终检修复通过（详见 output/book_repair_report.md）"
    else
        if [[ "$ALLOW_INCOMPLETE" == "true" ]]; then
            log_warn "全书修复仍有未决问题（--allow-incomplete 放行；详见 output/book_repair_report.md）"
        else
            log_err "全书修复仍有待修/未决高危项，禁止合并（--allow-incomplete 可强放行）"
            exit 1
        fi
    fi

    # 2.8 Round 158: re-audit critic reports made stale by deterministic
    # post-critic name repair.  Only stale/uncalibrated reports are selected;
    # exact/repaired reports are skipped.  Run after book-repair and before
    # merge so gate ⑧ sees evidence bound to the delivered finals.
    if [[ "$DRY_RUN" == "true" ]]; then
        log_info "Dry-run: 跳过 critic 证据重审"
    else
        log_info "重审陈旧/未校准 critic 证据 (recalibrate-critic)..."
        if run_cmd "$PYTHON" -m src.translator_agent recalibrate-critic \
            --all --apply --workers "${SAGATRANS_RECALIBRATE_WORKERS:-2}"; then
            log_ok "critic 证据重审完成（详见 output/recalibrate_critic_report.json）"
        else
            log_warn "仍有 critic 证据未重审通过；gate ⑧ 将硬拦截"
        fi
    fi

    # 3. 合并输出
    if ! merge_output "$CHAPTERS_DIR"; then
        log_err "翻译产出残缺，流程中止（见上方缺失章节提示）。"
        exit 1
    fi
    local merged_file
    merged_file=$(book_output_path) || {
        log_err "无法解析成品译稿路径，无法建立 build manifest"
        exit 1
    }
    log_info "记录 build manifest（source → chunk → final → merged 交付链接）..."
    if run_cmd "$PYTHON" -m src.translator_agent book-link-audit \
        --write-manifest --merged-path "$merged_file"; then
        log_ok "build manifest 已写入 output/build_manifest.json"
    else
        log_err "build manifest 写入失败（交付证据不完整）"
        exit 1
    fi

    # 3.2 Round 168: 考据注确定性补全（消费 Decision DB，零 LLM 调用）
    # Reference Agent 只登记“保留并加注”，不写实际脚注；润色又被禁止自创注。
    # 这个 pass 在 merge 后按首次出现落注，避免整本书重译后注释静默归零。
    log_info "运行考据注补全 (reference-notes)..."
    if run_cmd "$PYTHON" -m src.translator_agent reference-notes --apply; then
        log_ok "考据注补全完成（详见 output/reference_note_coverage.md）"
    else
        log_err "考据注补全失败"
        exit 1
    fi

    # 3.3 Round 121 L5: 章级注释统一（去重/孤儿改锚/顺编号；无 LLM 调用）
    log_info "运行章级注释统一 (notes-normalize)..."
    if run_cmd "$PYTHON" -m src.translator_agent notes-normalize --apply; then
        log_ok "注释统一完成（详见 output/note_policy_diff.md）"
    else
        log_err "注释统一失败"
        exit 1
    fi
    if [[ "$DRY_RUN" != "true" ]]; then
        if run_cmd "$PYTHON" -m src.translator_agent book-link-audit \
            --update-merged --merged-path "$merged_file" --stage notes-normalize; then
            log_info "manifest merged 哈希已记录 notes-normalize 后版本"
        else
            log_err "manifest merged 哈希更新失败（notes-normalize 后）"
            exit 1
        fi
    fi

    # 3.4 Round 168: 注释归并会重编号并可能合并定义，所以覆盖报告必须在
    # notes-normalize 之后以只读方式刷新一次；同时若归并暴露漏注则中止。
    log_info "核验考据注最终覆盖 (reference-notes --verify)..."
    if run_cmd "$PYTHON" -m src.translator_agent reference-notes --verify; then
        log_ok "考据注最终覆盖已核验（报告哈希已绑定 notes-normalize 后成稿）"
    else
        log_err "考据注最终覆盖核验失败（notes-normalize 后出现漏注或报告异常）"
        exit 1
    fi

    # 3.5 Round 155: 成书机械排错。只删除可证明非正文的拼接残留标题和
    # 不可见字符；重复标点/括号/章节壳等问题只报告，由 gate ⑩ 硬拦截。
    log_info "运行成书机械排错 (proofread)..."
    if run_cmd "$PYTHON" -m src.translator_agent proofread --apply; then
        log_ok "机械排错全绿（详见 output/proofread_report.md）"
    else
        log_warn "机械排错仍有阻断项；继续重建 QA/lint 报告，gate ⑩ 将硬拦截（详见 output/proofread_report.md）"
    fi

    # 3.55 Round 176: 成书表层确定性修复。只处理可证明的标题契约、
    # 错锚脚注、重复 marker、内联注转脚注和专名分隔符变体；不改写正文。
    # 即使仍有不可修复阻断项也要先应用已证明的修复，随后由 gate ⑲ 拦截残余。
    if [[ "$DRY_RUN" != "true" ]]; then
        log_info "运行成书表层修复 (book-surface-repair --apply)..."
        if run_cmd "$PYTHON" -m src.translator_agent book-surface-repair --apply; then
            log_ok "成书表层修复通过（详见 output/book_surface_audit.md）"
        else
            log_warn "成书表层仍有不可自动修复项；gate ⑲ 将硬拦截"
        fi
    fi
    if [[ "$DRY_RUN" != "true" ]]; then
        if run_cmd "$PYTHON" -m src.translator_agent book-link-audit \
            --update-merged --merged-path "$merged_file" --stage book-surface-repair; then
            log_info "manifest merged 哈希已记录 proofread + 表层修复后版本"
        else
            log_err "manifest merged 哈希更新失败（表层修复后）"
            exit 1
        fi
    fi

    # proofread + book-surface-repair 会改写成稿字节。reference-notes 的覆盖
    # 报告必须重新绑定最终哈希；否则 gate ⑱ 会（正确地）拒绝过期证据。
    # 这里只读复核，不重新落注。
    if [[ "$DRY_RUN" != "true" ]]; then
        log_info "复核表层收口后的考据注覆盖 (reference-notes --verify)..."
        if ! run_cmd "$PYTHON" -m src.translator_agent reference-notes --verify; then
            log_err "表层收口后考据注复核失败（报告未绑定最终成稿）"
            exit 1
        fi
    fi

    # QA 必须在 final 集合稳定后重建。notes-normalize / proofread 只改
    # merged 成书，不追改 final；这里仍按最终文件重算哈希，避免旧报告残留。
    if [[ "$DRY_RUN" != "true" ]]; then
        if ! run_cmd "$PYTHON" -m src.translator_agent qa-report; then
            log_err "QA_REPORT 重建失败"
            exit 1
        fi
    fi

    # 3.6 T5: 成书级 lint（finals + merged 双跑）
    log_info "运行成书级 lint..."
    if run_cmd "$PYTHON" -m src.translator_agent lint; then
        log_ok "lint 通过（警告不阻断；结论以 output/book_lint.md 为准）"
    else
        if [[ "$ALLOW_INCOMPLETE" == "true" ]]; then
            log_warn "lint 未通过（--allow-incomplete 放行；详见 output/book_lint.md）"
        else
            log_err "lint 未通过（详见 output/book_lint.md）"
            exit 1
        fi
    fi

    # 4. 译后命名一致性校验（可选 --consistency）
    if [[ "$RUN_CONSISTENCY" == "true" ]]; then
        log_info "运行译后命名一致性校验 (consistency)..."
        run_cmd "$PYTHON" -m src.translator_agent consistency || {
            log_warn "consistency 检出命名不一致（详见 output/consistency_diff.md），未自动修正"
        }
    fi

    # 4.5 译后质量门禁（可选 --golden-gate，Round 18 审计接入）
    # 参考人工评分基线的动态阈值，仅 WARN 不阻断（与 consistency 同模式）
    if [[ "$RUN_GOLDEN_GATE" == "true" ]]; then
        log_info "运行 Golden Gate 质量门禁..."
        if run_cmd "$PYTHON" -m src.translator_agent golden-gate; then
            log_ok "golden-gate 通过（pipeline pass_rate 满足人工基线动态阈值）"
        else
            log_warn "golden-gate 未通过（pipeline 质量低于人工基线阈值），详见 output/golden_test_report.json"
        fi
    fi

    # 4.8 T4: 交付门禁 (gate) —— 完成信号不变量化，全绿才打 🎉
    local gate_ok=true
    if [[ "$DRY_RUN" == "true" ]]; then
        log_info "Dry-run: 跳过 gate"
    else
        # Gate ⑫ validates a sealed run log.  Seal before gate so the
        # evidence covers every pre-gate command; gate's own events are an
        # append-only extension and remain valid under prefix-hash checking.
        finalize_task_log
        log_info "运行交付门禁 (gate)..."
        if run_cmd "$PYTHON" -m src.translator_agent gate; then
            log_ok "gate 全绿"
        else
            gate_ok=false
            [[ "$ALLOW_INCOMPLETE" == "true" ]] && log_warn "gate 未通过（--allow-incomplete 放行）"
        fi
    fi

    # 5. 清理中间产物（仅在 --clean 时）——必须在 gate 之后：
    # gate ⑧ 需要扫描 *_critic_report.json 的 _backend_path，先清理会让
    # 校准审计永远缺证。门禁失败时保留中间产物，便于定位。
    if [[ "$CLEAN_INTERMEDIATE" == "true" && "$gate_ok" == "true" ]]; then
        clean_intermediate
    elif [[ "$CLEAN_INTERMEDIATE" == "true" ]]; then
        log_warn "gate 未通过：保留 raw/literary/critic 等中间产物，便于复跑诊断（跳过 --clean）"
    fi

    plain_info "========================================"
    if [[ "$gate_ok" == "true" ]]; then
        log_ok "🎉 翻译全流程完成！"
    else
        log_err "⛔ 交付门禁未通过（失败项见上方 gate 清单；报告: output/book_lint.md / output/proofread_report.md / output/pun_audit.md / input/_conversion_audit.md）"
        [[ "$ALLOW_INCOMPLETE" == "true" ]] || exit 1
        log_warn "--allow-incomplete 放行：产出保留，请人工复核失败项"
    fi
    local final_output
    final_output=$(book_output_path true 2>/dev/null) || final_output="$PROJECT_ROOT/$OUTPUT_DIR/translated_full.md"
    log_info "最终译文: $final_output"
    log_info "Decision DB: $PROJECT_ROOT/db/decision_db.sqlite"
    plain_info "========================================"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
