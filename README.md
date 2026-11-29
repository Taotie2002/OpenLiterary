# SagaTrans

> **OpenLiterary · AI 文学语义编译系统**

[GitHub Repository](https://github.com/Taotie2002/OpenLiterary) · [CI](https://github.com/Taotie2002/OpenLiterary/actions/workflows/tests.yml)

> 代码仓库名为 **OpenLiterary**，系统/产品名为 **SagaTrans**；本文统一使用后者。

SagaTrans 把长篇小说翻译实现为一条**有状态、可审计、可回滚的语义编译流水线**。它不把整本书塞进一次超长对话，而是把翻译拆成章节、chunk、决策、判断注记和交付制品，使每个中间结果都能被检查、重放和定向修复。

```text
切分 → 风格剖面 → 直译 → 文学润色 → 多维审计 → 校准裁决
     → 决策回溯 → 全书收敛 → 终检修复 → 合并
     → 考据注落注/注释归并/机械收口 → QA 重建 → lint
     → 十八项交付门禁 → 可选 EPUB3
```

项目目标是“**零人工值守下的高质量候选稿**”，不是“无人值守的文学定稿”。代码负责守住事实、证据、状态和交付不变量；文学判断仍需要读者。

当前版本：**Round 173**。Python 3.10+，CI 覆盖 3.10 与 3.13；Round 173 双解释器全量回归为 `2735 passed, 11 skipped`。

---

## 1. 快速开始

```bash
git clone https://github.com/Taotie2002/OpenLiterary.git
cd OpenLiterary

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-core.txt
python3 -m pip install -r requirements.txt
python3 -m pip install pytest

cp .env.example .env
# 编辑 .env，填写 LITERAL_TRANSLATOR_API_KEY / PRIMARY_API_KEY /
# SECONDARY_API_KEY / SYSTEM_ONE_API_KEY；四个角色可共用同一 LLM/key。

./scripts/translate_book.sh book.epub
```

常用入口：

```bash
# 已有 input/chXX.md，跳过 EPUB 转换
./scripts/translate_book.sh book.epub --skip-epub

# 已有 final.json，只重做全书收口
./scripts/translate_book.sh --merge-only

# 不调用真实模型，只为流程/结构冒烟；gate 跳过
./scripts/translate_book.sh book.epub --dry-run
```

如果依赖装在 conda 或其他解释器，必须显式指定同一个 Python：

```bash
SAGATRANS_PYTHON=/path/to/python ./scripts/translate_book.sh book.epub
```

发布前请至少确认：

```bash
python3 -m src.main gate
python3 scripts/build_integrated.py --check
python3 scripts/sync_book_lint_mirror.py --check
mkdir -p /var/tmp/sagatrans-pytest
TMPDIR=/var/tmp/sagatrans-pytest python3 -m pytest -q tests/
```

---

## 2. 设计原则

长篇小说翻译同时面对四个断点：

1. **上下文断点**：全书远超单次上下文窗口，后续 chunk 看不到前面的术语、人物关系和语气决定。
2. **一致性断点**：译名、称谓、典故、脚注、叙述声音和章节语气必须在全书范围内稳定。
3. **判断断点**：生成模型既写译文又给自己打分，容易产生同源盲区；未校准分数不能冒充概率裁决。
4. **交付断点**：进程退出 0 或队列看起来跑完，都不等于文本完整、可重建、可交付。

SagaTrans 的回答是：**把翻译当作编译，把一致性当作事实数据库问题，把质量当作证据裁决问题，把交付当作状态机不变量问题。**

| 原则 | 工程实现 |
| --- | --- |
| 文学编译，而不是大 prompt | 每个 chunk 经历 `source → raw → literary → critic_report → final`，主流程只消费制品 |
| 硬约束与软判断分层 | 术语/译名/格式/状态归 Decision DB、lint、gate；叙述声音/弧线/伏笔可作为 advisory 注记 |
| 生成与判断解耦 | 生成模型负责语言候选；System One 校准判断负责概率裁决；未校准路径显式标记 |
| 失败策略不对称 | 判断层、图谱、查询 fail-open；正文交付 fail-closed |
| 不确定性可恢复 | 版本、备份、merit 比较、DIRTY 队列、PF 复活预算和救援账本全部持久化 |
| 交付依赖证据 | 十八项 gate 检查状态、产物、校准、fallback、链接、账本、源文契约与考据注覆盖 |

### 模型分工

默认角色如下；模型名、`api_base` 和密钥值均可替换，角色契约不变。密钥变量按角色命名，不绑定模型厂商；多个角色可以指向同一个 LLM，甚至填同一个 key。

| 角色 | 密钥变量 | 默认后端 | 职责 |
| --- | --- | --- | --- |
| `literal_translator` | `LITERAL_TRANSLATOR_API_KEY` | Qwen | 直译、典故/实体召回、轻量分类、判断层 L2 复核 |
| `secondary` | `SECONDARY_API_KEY` | DeepSeek | 文学润色、考据确认、旧 critic 路径、深读抽取/合并 |
| `primary` | `PRIMARY_API_KEY` | MiniMax | 最终 LLM 裁决、风格剖面、成书审读、困难片段直译、救稿/双稿 |
| System One | `SYSTEM_ONE_API_KEY` | MoArk `d3-flash` | 校准概率裁决；`jev` 是保留的兼容标签 |

“默认后端”只是当前 `config.yaml` 的出厂取值，不是代码约束。替换 provider/model 时只需修改对应角色的 `api_base`、`model_name` 与密钥值。

`confidence_source=jev` / `_backend_path=jev` 表示裁决来自校准 System One；`legacy`、`openai_compat`、`mock` 不得冒充校准结果。

---

## 3. 系统架构

### 3.1 六类持久事实

| 层 | 位置 | 作用 |
| --- | --- | --- |
| 输入层 | `input/chXX.md`、`chapter_structure.json`、`verse_manifest.json`、`_conversion_audit.md` | 切分后的章源、TOC 分部/章层级、韵文清单与转换审计；证据匹配以章源文件为准 |
| 决策层 | `db/decision_db.sqlite`、`db/workflow.db` | 全局术语/译名/典故/风格决策，以及 chunk 状态机 |
| 生成层 | `output/chXX/*_raw/literary/critic_report/final.json` | 每个 chunk 的候选稿、审计、裁决和最终稿 |
| 判断/派生层 | `input/book_profile.json`、`input/story_graph.json`、`output/review_dirty.json` | 全书注记、知识图谱、成书审读问题；可重建，不反向成为术语事实源 |
| 交付证据层 | `output/build_manifest.json`、`output/logs/runs/*` | source → chunk → final → merged 血缘、运行事件与封存哈希 |
| 成本观测层 | `output/ledger/llm_calls.jsonl` | append-only 请求/token 账本，只用于成本与证据对账 |

`src/` 是代码事实源；`src/translator_agent.py` 是自动生成的单文件审计快照，不是脱离仓库独立运行的部署包。构建器会 fail-closed 拒绝同名不同实现的顶层符号，检查自由名完整性和未注册 shim。

### 3.2 Chunk 状态机

```text
PENDING
  └─→ EXTRACTING_TERMS
        └─→ TRANSLATING_RAW
              └─→ REWRITING_LITERARY
                    └─→ AUDITING
                          ├─→ JUDGING ─→ COMPLETED
                          ├─→ COMPLETED             （首轮高分、实体与 CJK 达标）
                          ├─→ REWRITING_LITERARY    （质量问题回流）
                          ├─→ FAILED                （执行/API 失败，可重试）
                          └─→ PERMANENTLY_FAILED    （救援预算耗尽，保留 fallback 稿）

COMPLETED ─→ DIRTY             （决策变更/结构 P0 修复触发定向重跑）
DIRTY     ─→ REWRITING_LITERARY / COMPLETED
FAILED    ─→ 原阶段重试
PERMANENTLY_FAILED ─→ DIRTY    （证据指纹变化或显式预算重置）
```

只有 `COMPLETED` 可以进入合并与交付。`DIRTY`、`PF`、在途阶段、最后一次 reconcile 失败，或任一启用的确定性修复返回 `ok=false`，都会阻止合并和 gate；`--allow-incomplete` 只用于排障，不属于生产流程。

### 3.3 单实例与写事务

- 一键脚本持有 `db/.sagatrans.lock`，Python 写命令通过 `_MUTATING_COMMANDS` 共用同一把锁；
- 额外持有运行期副锁，防御主锁文件被 unlink 后的双实例窗口；
- 所有 DB/制品写入坚持单写者；不要从另一个进程绕过 CLI 直接写 `db/` 或 `output/`；
- `SAGATRANS_ALLOW_CONCURRENT` 只可用于确认无并发风险的手工排障，不得作为生产配置。

---

## 4. 工作流

### 4.1 一键流程

`scripts/translate_book.sh` 按下列顺序执行；任一步硬失败都会停止并保留证据：

```text
preflight → split/EPUB → profile → init → pipeline → rescue
          → consolidate → finalize → book-repair → recalibrate
          → merge → reference-notes → notes-normalize
          → proofread → qa-report → lint → gate → cleanup（可选）
```

### 4.2 输入与切分

- 支持 EPUB、TXT、Markdown；EPUB 保留 TOC 的 Part/章层级；
- `input/chXX.md` 是证据匹配基准，不是模型看到的拼接文本；
- `input/chapter_structure.json` 保存分部与叶章节身份，解决三部同名“第一章”的重名问题；
- `input/_conversion_audit.md` 记录转换覆盖率；结构缺失或覆盖率不足会被 gate ⑤ 拦截。

### 4.3 风格剖面与判断层

`style-profile` 生成 `input/book_profile.json`。深读注记使用统一 envelope：`id, type, chapters, claim, evidence, confidence, status, source_model, created_at`。

- evidence 必须能落回对应章源文件；
- L1 依次做精确、归一化、滑窗相似度匹配，不命中即丢弃；
- L2 用低成本模型小批复核；含术语/译名规范性断言的注记直接 rejected；
- 通过验证的 active 注记可用于故事图与全书终审；是否注入生成 prompt 由 `judgment_injection` 控制，默认关闭；
- 注记是可重建制品，不是隐式 mega-context；判断层失败不阻塞正文。

### 4.4 单 chunk 质量闭环

每个 chunk 依次执行术语/实体提取、直译、文学润色、critic 审计和裁决。质量不达标时：

1. 优先在 `REWRITING_LITERARY` 回流；
2. 达到阈值时可跳过 legacy judge，进入 `AUDITING → COMPLETED` 高分直通；
3. API/执行失败进入 `FAILED`；
4. 质量重试耗尽时保留最佳 fallback 稿并标记 `PERMANENTLY_FAILED`，但 fallback 不是可交付稿；
5. 下次 `pipeline`/`rescue` 会按救援预算从可复用阶段续跑；证据指纹变化可有限重开 PF。

失败分类、续跑阶段、分数和后端写入 `output/rescue/failure_ledger.jsonl`，根因摘要见 `rescue_report.md`。

### 4.5 全书收敛与回溯治理

- `consolidate --max-rounds N` 消费 pending backtrack，并接管所有非 `COMPLETED` 状态；
- 未收敛不只看 DIRTY：PF、FAILED、在途阶段、reconcile 失败或确定性修复失败都会阻止收敛；
- `pending-reconcile` 将遗留 pending 分为 satisfied / covered / outstanding / orphan；默认只读；
- name-only 修复必须同步更新 final、critic 证据、pending 状态与 Decision 锁，不能只替换文本后仍让 chunk 处于 DIRTY。

### 4.6 专名/术语治理

常用确定性路径：

| 命令 | 边界 |
| --- | --- |
| `name-authority-audit` | 只读检查 Decision DB / entity registry / 锁定目标 |
| `name-authority-align --apply` | 执行审计允许的 quarantine/align，不猜译名 |
| `name-only-fastpath --chapter chXX --apply` | 仅处理“纯专名/固定译名且其他评分过关”的 DIRTY |
| `completed-name-repair --all --apply` | 修复 COMPLETED 中可证明的一字 CJK 漂移，并重审 |
| `confirmed-term-drift-repair --apply` | 只修已确认、次数可对齐的具体术语漂移 |
| `consistency [--apply]` | 命名一致性校正；默认只报告 |

所有修复都应保持“文本、critic 证据、pending 状态、Decision 锁”四者一致。

### 4.7 成书规范化、合并与注释

1. `finalize --apply` 统一引号、脚注制式和策略元语；
2. `book-repair --apply` 只修 source/raw/literary 能逐项证明的问题，写前备份并生成 manifest；
3. `recalibrate-critic --all --apply` 重审 deterministic repair 后 stale 的 critic 证据；
4. merge 按章节顺序合并 finals，写 `build_manifest.json`，记录 source → chunk → final → merged 全链路哈希；
5. `reference-notes --apply` 从 Decision DB 的 `RETAIN_AND_ANNOTATE` 决策补全考据注；
6. `notes-normalize --apply` 去重、孤儿改锚、顺编号；
7. `reference-notes --verify` 在归并后只读复核覆盖证据；
8. `proofread --apply` 只清理可证明非正文的拼接残留与不可见字符；
9. `qa-report` 重建带 final_count 与逐块 SHA-256 的 QA_REPORT；
10. `lint` 同时检查 chunk 级 final 与合并成书。

`reference-notes` 的 `_quality_score` 只用于排序，不作为硬淘汰；机械不可交付项才跳过。`footnote_policy` 必须与成书制式一致：当前生产书使用 `markdown_footnote`；非脚注策略下 `reference-notes` 返回 `skipped_by_policy`，gate ⑱ 会对“inline 却出现脚注定义”判红。`max_notes` 固定为 400，gate 不信任报告自报值。

### 4.8 交付门禁：gate（①–⑱ fail-closed）十八项不变量

1. **状态机**：全部 chunk `COMPLETED`，无 DIRTY/PF/FAILED/在途残留。
2. **产物数量**：每章 final 数等于 DB 任务数，且无不应存在的 backup。
3. **QA_REPORT**：无 fallback，`final_count`、chunk 集合和每块哈希与当前 final 一致。
4. **book lint**：无 failure；warning 保留在 `book_lint.md`。
5. **转换审计**：全书覆盖率 ≥99.5% 且单章 ≥90%；EPUB 还必须保留 Part/章层级与唯一标题。
6. **韵文对齐**：`verse_lint` 无失败。
7. **双关 watchlist**：核销覆盖完整，无未解释 uncovered。
8. **校准裁决**：critic 证据与当前 final 形成 `exact/repaired`，或明确标为 legacy；`stale`、缺失、解析失败均判红。
9. **fallback final**：`metadata.fallback`、`quality_waived`、`quality_degraded` 为真直接判红。
10. **机械排错**：proofread 阻断项为 0；gate 独立复核。
11. **全书修复**：book-repair 无待修/未决高危项，final 与修复 manifest 一致。
12. **全书链接**：manifest 的 source/chunk/final/merged 哈希与顺序一致；运行日志封存前缀有效。
13. **回溯队列**：无未解释 outstanding/blocked/orphan pending。
14. **用量账本**：任务内带 `logical_call_id` 的 critic 报告必须有同源 provider token 记录。
15. **⑮ 工作队列源文**：按当前 `input/chXX.md` 重切分后逐块核对 DB 的 `text_content/source_sha256`。
16. **⑯ 风格剖面新鲜度**：`book_profile.generation.inputs.chapters` 必须匹配当前全书每章哈希。
17. **⑰ 决策源文出处**：Decision DB 的每个非空 `source_key` 必须仍能在当前书源观察到。
18. **⑱ 考据注**：脚注制式与 `footnote_policy` 一致；全量重算 `eligible_unique / covered_unique / uncovered_unique`；`not_found > 0` 或任一合格决策未覆盖判红；evidence 必须逐条在成稿中找到“译名 + 同 note_id 标记 + 非空定义”。

gate 全绿证明交付不变量成立，不证明文学质量、脚注密度或叙述声音已经达到出版标准。

---

## 5. 判断层与知识图谱

判断层和故事图是研究工具，不是第二个术语事实源。

- `story-graph` 的实体来自 Decision DB / entity registry；场景来自章源与标题/分隔线；叙事边只来自 L1∧L2 通过的 active 注记；
- 每条边带 provenance，无法解析的 alias 写入 `knowledge_gaps`，不静默合并；
- 图谱记录 fingerprint，可无 LLM 重建，检索结果可回到同一批证据；
- `story-graph-query` 提供有界多跳检索、注记种子、DPP 重排和可选 LLM 证据复核，不写图、不改译文；
- `setup-payoff-audit` 只允许模型从候选 ID 中选择回收场景，evidence 由代码从 setup/payoff 章源组装后再过 L1/L2。

推荐研究顺序：先看 `book_profile.json` 的 evidence 是否落到章源，再看 L2 是否挡掉术语断言，最后看 `story_graph.json` 的 `knowledge_gaps` 与 fingerprint。

---

## 6. 项目结构

```text
SagaTrans/
├── config.yaml                 # 模型、路由、质量门槛、风格基线与 gate 配置
├── .env.example                # 密钥模板
├── requirements-core.txt       # 生产最小依赖（含 typesafe-sdk / httpx2 / PySocks）
├── requirements.txt            # 核心依赖 + EPUB 工具
├── pytest.ini
├── db/
│   ├── workflow.db             # chunk 状态机与治理计数
│   ├── decision_db.sqlite      # 术语/译名/典故/实体权威事实源
│   └── .sagatrans.lock         # 单实例主锁
├── input/
│   ├── chXX.md                 # 切分后的章源
│   ├── chapter_structure.json  # Part/章层级
│   ├── verse_manifest.json
│   ├── _conversion_audit.md
│   ├── book_profile.json       # 风格/叙事剖面（运行产物）
│   └── story_graph.json        # 全书知识图谱（运行产物）
├── output/
│   ├── chXX/                   # raw/literary/critic_report/final 制品
│   ├── <书名>.md               # 合并成书
│   ├── build_manifest.json     # 交付血缘
│   ├── logs/runs/              # run JSONL / log / sha256 / seq
│   ├── rescue/                 # 失败账本与救援摘要
│   ├── ledger/llm_calls.jsonl  # append-only 请求/token 账本
│   ├── QA_REPORT.md
│   ├── book_lint.md
│   ├── proofread_report.*
│   ├── book_repair_report.*
│   └── reference_note_coverage.*
├── scripts/
│   ├── translate_book.sh       # 一键主流程
│   ├── build_integrated.py     # src → translator_agent.py
│   ├── sync_book_lint_mirror.py
│   ├── task_log_tee.py
│   ├── task_log_finalize.py
│   ├── build_epub.py
│   ├── editor_review.py
│   ├── pun_audit.py
│   ├── literary_metrics.py
│   └── probe_role.py / probe_effort_ab.py
└── src/
    ├── translator_agent.py     # 自动生成快照（禁止手改）
    ├── main.py                 # 模块化 CLI
    ├── config.py               # YAML/.env/环境变量覆盖
    ├── pipeline.py             # chunk 状态机、质量闭环、gate
    ├── rescue.py               # 失败分类、救援账本
    ├── judgment_layer.py       # 注记 schema、L1/L2、切片注入
    ├── story_graph.py          # 确定性实体/场景图
    ├── story_graph_query.py
    ├── setup_payoff_audit.py
    ├── style_profiler.py
    ├── recalibrate.py
    ├── reference_notes.py      # 考据注确定性落注
    ├── proofread.py
    ├── book_repair.py
    ├── book_lint.py
    └── usage_ledger.py
```

生成文件纪律：

- 业务代码只改 `src/` 散装模块；不要手改 `src/translator_agent.py` 的生成区；
- 改 `src/book_lint.py` 后必须同步镜像并跑 parity；
- `input/book_profile.json`、`input/story_graph.json`、`db/`、`output/`、`.env` 是本机运行产物，默认不入库；
- `docs/*.md` 默认是本地研究记录；仓库只跟踪少量 `docs/probes/` A/B 报告与基线夹具。

---

## 7. 配置与密钥

### 7.1 `.env` 是正常使用的唯一密钥源

```bash
cp .env.example .env
# LITERAL_TRANSLATOR_API_KEY / PRIMARY_API_KEY /
# SECONDARY_API_KEY / SYSTEM_ONE_API_KEY
```

密钥变量属于角色凭据槽位，不代表必须使用某个厂商。若四个角色都指向同一 LLM，可以给四个变量填同一个值，也可以让多个角色的 `api_key` 共用同一个 `${ROLE_API_KEY}` 占位符。

`config.yaml` 只保存 `${ENV_NAME}` 占位符。`src/config.py` 启动时读取项目根 `.env` 到内存并展开占位符，不会把密钥导出到 `os.environ`。密钥解析顺序：

1. `.env` 中的规范角色名；
2. shell 中的规范角色名；
3. `.env` 中的旧名；
4. shell 中的旧名；仍未解析时在实际调用该角色的客户端或 preflight 处 fail-closed。

兼容旧名：`QWEN_API_KEY` → `LITERAL_TRANSLATOR_API_KEY`、`MINIMAX_API_KEY` → `PRIMARY_API_KEY`、`DEEPSEEK_API_KEY` → `SECONDARY_API_KEY`、`MOARK_API_KEY` / `TYPESAFE_API_KEY` → `SYSTEM_ONE_API_KEY`。旧 `.env` 无需立即迁移；新名称始终优先。

`SAGATRANS__...` 仅用于 CI、排障和一次性实验，不是日常配置方式：

```bash
SAGATRANS__MODELS__PRIMARY__MODEL_NAME=your-model \
SAGATRANS__MODELS__PRIMARY__API_BASE=https://api.example.com/v1 \
python3 -m src.main pipeline --chapter ch01
```

不要把 key 写进 `config.yaml`、README 或测试 fixture。未解析的 `${...}` 不会被当作 Bearer token 发往上游；错误信息只报告角色和变量名，不输出密钥值。

### 7.2 主要配置段

| 段 | 说明 |
| --- | --- |
| `models` | 三个角色的 `api_base`、`api_key`、`model_name`；唯一模型定义处 |
| `llm_backend` | `openai_api` 为生产，`mock` 仅用于 dry-run/回归 |
| `openai_api` | HTTP 重试、退避和超时 |
| `task_routing` | 任务 → 角色、effort、temperature、max_tokens、extra_body |
| `pipeline` | 调度、质量重试、早停、双稿、回溯、救援、name-only fast path、gate ⑧ 阈值 |
| `judgment_injection` | 注记是否注入生成 prompt；默认关闭 |
| `story_graph` | 图谱路径、共现窗口、覆盖率与场景长度 |
| `decision_engine` | 决策回溯触发条件、scope、队列与预算 |
| `critic_thresholds` / `typesafe_thresholds` | critic 与校准 verdict 门槛 |
| `style_guide` | 无 profile 时的中性风格基线 |
| `typesafe` | System One 连接（默认 MoArk `d3-flash`）、批大小、timeout 与实体问题路由 |
| `gate` | `book_link_required` 等交付证据开关 |
| `book` / `verse` | 成书标题/章节制式与韵文对齐参数 |

`book.chapter_titles` 默认 `auto`：编号章节有中文标题时生成“中文主标题（原文）”；命名标题且无可验证“第N章”中文标题时保留章源 H1。`bilingual` / `zh` 是严格制式，`keep` 保留原文。

### 7.3 解释器、依赖与代理

- 支持 Python 3.10+；CI 固定测试 3.10 与 3.13。
- `requirements-core.txt` 显式声明 `typesafe-sdk==0.7.1`、`httpx2>=2.0.0,<3` 与 `PySocks>=1.7.1`。
- 一键脚本按 `SAGATRANS_PYTHON` → 项目 `.venv/bin/python` → `PATH` 的 `python3` 顺序选择解释器。
- preflight 检查 Python 版本、`yaml/requests/psutil/json_repair`；检测到 SOCKS 代理时必须安装 `PySocks`；非 dry-run/非 merge-only 还检查 `typesafe_sdk`、`httpx2` 与全部启用角色的可解析密钥（四个规范变量，旧名兼容）。
- 报错 `Missing dependencies for SOCKS support.` 表示本地解释器缺 `PySocks`，不是上游 LLM 故障。DNS 受限时优先 `socks5h://`。

### 7.4 运行与锁环境变量

| 环境变量 | 作用与边界 |
| --- | --- |
| `SAGATRANS_PYTHON` | 一键脚本选择解释器的最高优先级 |
| `SAGATRANS_ALLOW_BUILTIN` | 仅允许无 `src/` 的审计快照使用 builtin-mock；默认拒绝配置降级 |
| `SAGATRANS__STRICT` | `1` 时禁止任何配置降级 |
| `SAGATRANS__CONFIG_MODULE` | 显式指定配置模块；仅用于 CI/可信排障 |
| `SAGATRANS_LOCK_HELD` | 一键脚本持锁标记；不要手工伪设 |
| `SAGATRANS_LOCK_PATH` / `SAGATRANS_GUARD_LOCK_PATH` | 主锁/运行期副锁路径覆盖 |
| `SAGATRANS_LOCK_RUNTIME_DIR` | 副锁目录，默认 `/tmp` |
| `SAGATRANS_ALLOW_CONCURRENT` | 单实例保护应急旁路；不得用于生产 |

生产仓库模式下，`src.config` 加载失败会直接退出，不会静默切到内建 mock。

---

## 8. 脚本与命令

### 8.1 一键脚本常用选项

| 选项 | 作用 |
| --- | --- |
| `--force` | smart-force：源文未变的 COMPLETED 保留；源文变化或未完成块重置 |
| `--dry-run` | mock 后端，不消耗额度，gate 跳过 |
| `--skip-epub` | 直接使用现有 `input/ch*.md` |
| `--reset` | 破坏性重置 DB（含 WAL/SHM）、`db/chunk_tags.json`、`output/` 和 `input/`；非交互调用直接删除 |
| `--clean` | gate 全绿后清理 raw/literary/critic 等中间文件；失败时跳过 |
| `--clean-only` | 只清理中间文件，不翻译 |
| `--merge-only` | 不翻译，直接收口已有 finals |
| `--no-normalize` | 跳过 finalize 样式规范化 |
| `--skip-deep-profile` | 跳过全书深读，沿用现有/抽样剖面 |
| `--consistency` | 合并后额外运行命名一致性报告 |
| `--golden-gate` | 运行 Golden Gate 质量门禁（失败仅 WARN） |
| `--allow-incomplete` | 调试用，放行 DIRTY/lint/gate 硬闸；不要用于生产 |
| `--auto-merge-on-failure` + `--yes` | API 耗尽时合并已完成章节，适合人工值守恢复 |

`--reset` 会先把当前 run log 快照到仓库外并在清空后恢复；历史日志随 `output/` 一并清除。请先备份 `input/`，避免丢失手工整理章源。

### 8.2 手工 CLI

常用命令均从项目根运行。`src.main` 与 `src.translator_agent` 都可作为入口；生产单体通常用后者。

```bash
# 切分与初始化
python3 -m src.main split --input book.epub --input-dir input
python3 -m src.main init --chapter ch01

# 单章翻译闭环
python3 -m src.main pipeline --chapter ch01

# 全书判断层与图谱
python3 -m src.main style-profile --deep
python3 -m src.main story-graph --require-answerable
python3 -m src.main story-graph-query --query "某人物如何成为某角色？" --top-k 10

# 收敛与成书收口
python3 -m src.main consolidate --max-rounds 3
python3 -m src.main finalize --apply
python3 -m src.main book-repair --apply
python3 -m src.main recalibrate-critic --all --apply --workers 2
python3 -m src.main book-link-audit --require-sealed
./scripts/translate_book.sh --merge-only

# 诊断与交付
python3 -m src.main lint
python3 -m src.main gate
python3 scripts/editor_review.py --global --review-dirty
python3 scripts/pun_audit.py
python3 scripts/pun_audit.py --seed-missing --apply
python3 scripts/literary_metrics.py --print
python3 scripts/build_epub.py --md "output/<书名>.md" --out output/book.epub
```

### 8.3 命令速查

#### 翻译与调度

| 命令 | 用途 |
| --- | --- |
| `pipeline --chapter chXX` | 跑一章的翻译/润色/审计/裁决/回溯闭环 |
| `pipeline --fix-from-review` | 读取 `review_dirty.json`，二次校验锚句后定向重跑 P0 chunk |
| `init --chapter chXX [--force]` | 切 chunk、写 workflow DB、绑定 `source_sha256`；源文一旦变化，同 ID 旧任务会重置；旧 COMPLETED 的 final 也会被作废 |
| `split --input ...` | EPUB/TXT/MD 切章；保留 p/标题/pre 与 blockquote/li/dl/table/cite 兜底内容，生成 `input/chXX.md` 与转换审计 |
| `rescue [--chapter chXX / --all] [--apply]` | 扫描 PF/FAILED/DIRTY/fallback final；默认只读 |
| `requeue --chapter chXX [--chunks ...] [--from-ledger] [--force]` | 将指定 PF 块放回 DIRTY；消耗 `pf_requeue_max` 预算 |
| `consolidate --max-rounds N` | 消费 pending backtrack，接管所有非 COMPLETED 状态 |
| `recalibrate-critic --all [--chunks ...] [--force] [--apply]` | 对现有 final 重跑校准裁决并回写 critic 报告 |

#### 专名/术语治理

| 命令 | 用途 |
| --- | --- |
| `name-authority-audit` / `name-authority-align --apply` | 只读权威审计 / 执行审计允许的隔离与对齐 |
| `pending-reconcile [--apply --safe-only]` | 对遗留 pending backtrack 分诊，只消费已满足行 |
| `name-only-fastpath --chapter chXX --apply` | 纯专名 DIRTY 的受控快速闭环 |
| `completed-name-repair --all --apply` | 修复 COMPLETED 中可证明的一字 CJK 漂移并重审 |
| `confirmed-term-drift-repair --apply` | 只修已确认、次数可对齐的具体术语漂移 |
| `decision-authority-align` / `decision-target-authority-repair` | Decision 权威对齐与 target 修正 |
| `locked-target-authority-audit` / `locked-target-authority-repair` | 锁定 target 的审计与修复 |
| `term-form-audit` / `term-form-contract` | 术语形态审计与合同生成 |
| `consistency [--apply]` | 命名一致性校正；默认只报告 |

#### 判断层与知识图谱

| 命令 | 用途 |
| --- | --- |
| `style-profile [--deep]` | 生成/升级 `book_profile.json` |
| `story-graph [--require-answerable]` | 确定性重建实体/场景/叙事图 |
| `story-graph-query` | 只读场景检索、注记匹配、DPP 重排与 trace |
| `setup-payoff-audit [--llm --l2 --apply]` | 伏笔候选审计；仅 `--apply` 提升已验证配对 |
| `drift-audit` | 章级语域/句长漂移诊断 |
| `query-gold-set` | 生成/维护图谱检索评测集 |
| `reference-repair [--chapter chXX / --all] [--apply]` | 从真实 recall 制品只重跑考据确认；不带 `--apply` 仍调用确认模型，区别是不写 Decision DB |

#### 成书与交付

| 命令 | 用途 |
| --- | --- |
| `finalize --apply` | 统一引号/脚注/策略元语 |
| `book-repair [--apply]` / `book-repair --verify` | 证据门控修复 / 只读复核 manifest |
| `reference-notes [--apply | --verify]` | 确定性补全考据注 / 归并后只读复核覆盖 |
| `notes-normalize --apply` | 注释去重、孤儿改锚、顺编号 |
| `proofread [--apply]` | 机械排错；默认只报告 |
| `qa-report` | 从当前 final 重建机器可核验 QA_REPORT |
| `lint` / `gate` | 成书格式检查 / 十八项交付不变量检查 |
| `book-link-audit [--require-sealed]` | 校验 source → chunk → final → merged 链接与日志封存 |
| `book-link-audit --update-merged --stage ...` | 在 notes-normalize/proofread 后更新 merged 哈希 |
| `golden` / `golden-gate [--ab]` | Golden Set 跑分、模型×effort A/B 与动态门禁 |
| `golden --judgment-ab --chapter chXX` | 只比较判断层注记 off/on |

### 8.4 测试、镜像与发布检查

```bash
# 重点契约
python3 -m pytest -q tests/test_round168_reference_notes.py \
  tests/test_round170_annotation_policy_and_coverage.py

# 全量回归（建议把 pytest 临时目录放到大盘）
mkdir -p /var/tmp/sagatrans-pytest
TMPDIR=/var/tmp/sagatrans-pytest python3 -m pytest -q tests/

# 修改散装代码后重建单体与镜像
python3 scripts/build_integrated.py
python3 scripts/build_integrated.py --check
python3 scripts/sync_book_lint_mirror.py --check
bash -n scripts/translate_book.sh
git diff --check
```

发布时必须同时通过：

- `build_integrated.py --check`：0 顶层冲突、0 自由名缺失；
- `sync_book_lint_mirror.py --check`：镜像一致；
- Python 3.10 与 3.13 全量测试均通过；
- 生产 `gate` ①–⑱ 全绿。

---

## 9. 交付证据链

### 9.1 运行日志

`output/logs/runs/<run_id>.jsonl` 与 `.log` 记录完整运行：

- 有效输出行带秒级 `+08:00` 时间前缀；LOGO、帮助、空行和交互提问不加；
- JSONL 事件保留毫秒级 ISO-8601 时间戳，`seq` 在同一 run 内严格递增；
- 记录 `run_start`、`command_started`、artifact、stage、`gate_passed/gate_failed`、`run_end`；
- `.sha256` 同时记录 `jsonl_bytes`、`jsonl_sha256`、`log_sha256`、`seq_last`；
- 封存后只允许纯追加；截断、改写前缀或换日志都会 fail-closed。

### 9.2 Build manifest

`output/build_manifest.json` 记录 source → chunk → final → merged 的哈希、章节顺序、DB 任务数、profile/graph 新鲜度和运行日志证据。`reference-notes`、`notes-normalize`、`proofread` 改动成书后，必须用 `book-link-audit --update-merged` 更新 merged 哈希；否则 gate ⑫ 会判定成书不可重建。

### 9.3 LLM 用量账本

`output/ledger/llm_calls.jsonl` 一次可计费请求一行，字段包括：

`call_uid, run_id, chapter_id, chunk_id, stage, task_type, scheduler_retry, quality_retry, backtrack_round, rescue_attempt, logical_call_id, batch_index, batch_count, backend, provider, model, role, input_tokens, output_tokens, total_tokens, token_source, status, latency_ms, finish_reason, reasoning_chars, content_chars, error_class`

账本不保存 prompt/response 正文，只保存 SHA-256 与字符数。`_backend_diagnostics` 记录 `logical_call_id`，使 critic 报告能与账本按逻辑调用逐次对账。当前 `typesafe.entity_question_mode: hybrid` 先在本地检查已出现实体，只把未命中实体提交 System One；真实单块对照中问题数下降 46%–73%，判定保持一致。

```bash
python3 -m src.main usage-report --usage-group-by stage
python3 -m src.main usage-report --usage-chapter ch07 --usage-since 2026-11-22 --usage-group-by model
python3 -m src.main usage-reconcile --require-critic --usage-json-out /tmp/usage_reconcile.json
python3 -m src.main usage-reconcile --require-critic \
  --usage-chapter ch03 --usage-chunk ch03_chunk125
```

默认路径可用 `SAGATRANS_USAGE_LEDGER_PATH` 覆盖；`SAGATRANS_USAGE_LEDGER=0` 关闭写入，`SAGATRANS_USAGE_LEDGER_STRICT=1` 让写入失败阻断调用。写入默认 fail-open；`usage-reconcile` fail-closed。pytest 未显式设置账本路径时，模型调用只执行不记账，防止测试污染生产账本。

---

## 10. 质量语义与恢复边界

### 10.1 fallback 与 PERMANENTLY_FAILED

质量重试耗尽时，pipeline 写入当时最佳版本并标记 `fallback=True`。这保证已有产出不丢，但 fallback 不是可交付稿：

- 下次 `pipeline`/`rescue` 会按预算从 `AUDITING`/`REWRITING_LITERARY` 续跑，预算用尽才整块重跑；
- registry、源文、候选稿、critic 报告或规则 epoch 任一变化，会按证据指纹自动有限重开 PF；
- gate ③/⑨ 对 fallback/quality_waived 直接判红；lint 或校准检查不会把降级稿“修成”通过。

### 10.2 gate 能保证什么

`gate` 全绿证明：

- 每个 final 有状态、source 证据、备份和哈希记录，成书可由 finals 重建；
- 没有 fallback、未校准冒充、阻断性机械错误、待修全书问题或陈旧修复凭证；
- manifest 与运行日志封存证据成立；
- 任一硬约束失败都会阻止交付。

它不证明文风成熟、脚注安排合理、人物声音统一，也不证明每条 legacy critic 报告都绑定了最终字节。warning 仍可能保留在 `book_lint`、`proofread` 或 `unbound` 证据中。

### 10.3 何时需要人工介入

建议人工检查而非继续自动重跑的情况：

- 证据变化后的自动救援轮次耗尽且 PF 仍残留；
- 转换审计覆盖率异常；
- entity registry 硬冲突持续不收敛；
- gate ⑧ 校准占比过低或出现 `stale`；
- 连续多章 fallback；
- 终审锚句无法唯一映射；
- 故事图 alias 缺口持续扩大；
- gate ⑩ 报告无法由安全规则自动修复的编码/结构错误。

若目标是文学出版而非内部候选稿，仍需人工双语抽读，重点检查叙述声音、翻译腔、解释性脚注密度、双关与诗性损失、章节标题/编号制式以及跨章人物称谓。

---

## 11. 生产基线

### Round 170 生产运行 · 《一九八四》（Round 173 复验）

- 23 章（3 个 Part：8 / 9 / 6 章）、387 个 chunk；
- `387/387 COMPLETED`，missing 0、orphan 0、`final_backup=0`；
- 校准裁决 100%（`backends={'jev': 387}`；exact=382、repaired=5、stale=0、unbound=0）；
- lint failure 0；proofread blocking 0；book-repair `pending=0/blocking=0`；pending_backtrack 0；
- 用量账本：critic 覆盖 387/387，provider_calls=2581，warnings=0；
- 考据注：164 条 `RETAIN_AND_ANNOTATE` → 132 个机械可交付唯一译名；累计 inserted=90 / existing=42；normalize+verify 后 `verified / existing=132 / not_found=0`；132/132 evidence 有效；
- gate 十八项全绿：⑱ `selected=132 / existing=132 / evidence_checked=132`，`eligible=132 / covered=132 / uncovered=0`；
- 双解释器全量回归（Round 173 当前状态）：Python 3.10 与 3.13 均 `2735 passed, 11 skipped`。

历史基线：《沙丘》953 chunk 重放用于验证大规模分片与注记链路；《化身博士》95 chunk 用于验证 Round 164 交付证据链。两者不替代当前生产基线。

---

## 12. 给研究者与自动化协作者

### 人类研究者

- 先区分四类问题：**生成质量**、**判断可信度**、**一致性治理**、**交付不变量**；
- 研究注记先看 evidence 是否落到章源，再看 L2 是否拒绝术语断言；
- 研究检索先看 `story_graph.json` 的 `knowledge_gaps` 与 fingerprint，再决定是否需要 LLM 复核；
- 评价“零人工干预”时，请明确是“可交付机械候选稿”还是“可直接出版的文学定稿”；本项目自动化边界是前者。

### 自动化协作者

- 只改 `src/` 散装模块；不要手改 `src/translator_agent.py`；
- 改 `src/book_lint.py` 后必须同步镜像并跑 parity；
- 任何写 `db/`、`output/`、`input/book_profile.json` 的生产命令都必须先确认单实例锁；
- 会增加 DB/制品写入的新命令必须进入 `_MUTATING_COMMANDS` 或显式 `--apply` 锁判定；
- 不要为通过测试降低断言；配置清理、schema 兼容、封存语义和 gate 行为都应有回归测试；
- 没有用户明确授权，不要提交、push、清空生产 DB 或启动全量付费翻译。

---

## 13. 边界与声明

- 本项目只应处理**公有领域或已获授权**的作品；译文版权与使用责任由部署者承担。
- 模型端点、代理和配额策略因环境而异；网络受限时可在 shell 层配置代理，但不要在仓库中提交真实代理凭据。
- `.env`、`input/ch*.md`、`input/book_profile.json`、`input/story_graph.json`、`db/`、`output/` 和本地研究文档默认不入库。
- README 描述当前代码契约；历史 Round 计划、审计记录和 A/B 报告用于解释演进，不覆盖当前配置与 gate 语义。

---

**一句话总结：模型提出译文，代码保存事实；判断层提供上下文，交付 gate 决定能否交付。gate 不判断文学是否定稿。**
