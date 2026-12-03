# SagaTrans

> **OpenLiterary · AI 文学语义编译系统**

[GitHub Repository](https://github.com/Taotie2002/OpenLiterary) · [CI](https://github.com/Taotie2002/OpenLiterary/actions/workflows/tests.yml)

仓库名为 **OpenLiterary**，系统名为 **SagaTrans**。SagaTrans 把长篇小说翻译实现为一条有状态、可审计、可回滚的语义编译流水线：不把整本书塞入一次超长对话，而是把翻译拆分为章节、chunk、决策、判断注记和交付制品，让每一步都能检查、重放和定向修复。

```text
切分 → 风格剖面 → 标题契约/源术语表 → 直译 → 文学润色 → 多维审计 → 校准裁决
     → 决策回溯 → 全书收敛 → 终检修复 → 合并
     → 考据注落注/归一/机械排错 → 成书表层修复 → QA 重建 → lint
     → 十九项交付门禁 → 可选 EPUB3
```

项目目标是“**零人工值守下的高质量机械候选稿**”，不是“无人值守的文学定稿”。自动化负责事实、证据、状态和交付不变量；叙述声音、诗性与出版取舍仍需人类读者判断。

当前版本：**Round 176**。支持 Python 3.10+，CI 覆盖 Python 3.10 与 3.13。

---

## 1. 设计立场

长篇小说翻译存在四个天然断点：

| 断点 | 具体问题 | SagaTrans 的处理 |
| --- | --- | --- |
| 上下文 | 全书远超单次上下文窗口 | 章/chunk 制品化，决策与实体跨块持久化 |
| 一致性 | 译名、称谓、典故、脚注和语气跨章漂移 | Decision DB、实体注册表、确定性审计与修复 |
| 判断 | 生成模型自评容易形成同源盲区 | 生成与判断分离，校准概率裁决，降级路径显式标记 |
| 交付 | 进程退出 0 不等于文本完整、可重建 | 状态机、manifest、哈希绑定报告和 fail-closed gate |

核心原则：

- **翻译即编译**：每个 chunk 固定经历 `source → raw → literary → critic_report → final`，主流程只消费制品。
- **硬约束与软判断分层**：术语、译名、格式和状态进入数据库与 gate；声音、弧线和伏笔作为 advisory 注记。
- **失败策略不对称**：研究注记、图谱和查询 fail-open；正文交付 fail-closed。
- **修复必须守恒**：文本、critic 证据、pending 状态、Decision 锁和交付哈希必须同步更新。
- **证据优先于自报**：gate 重新计算哈希和当前阻断项，不信任报告中的 `verified` 字样。

---

## 2. 系统架构

### 2.1 持久事实

| 层 | 位置 | 作用 |
| --- | --- | --- |
| 输入层 | `input/chXX.md`、`chapter_structure.json`、`verse_manifest.json`、`_conversion_audit.md` | 章源、TOC/Parts、韵文清单和转换审计 |
| 决策层 | `db/decision_db.sqlite`、`db/workflow.db` | 全局术语/译名/典故决策与 chunk 状态机 |
| 生成层 | `output/chXX/*_raw/literary/critic_report/final.json` | 候选稿、审计、裁决和最终稿 |
| 判断/派生层 | `input/book_profile.json`、`input/story_graph.json`、`output/review_dirty.json` | 风格注记、知识图谱和全书审读问题；可由供给侧重建 |
| 交付证据层 | `output/build_manifest.json`、`output/logs/runs/*` | source → chunk → final → merged 血缘与日志封存 |
| 成本观测层 | `output/ledger/llm_calls.jsonl` | append-only 请求/token 账本，不保存 prompt/response 正文 |

`src/` 是唯一业务代码事实源。`src/translator_agent.py` 是由 `scripts/build_integrated.py` 生成的单文件审计快照，禁止手改；生成器会拒绝同名不同实现的顶层符号、自由名缺失和未注册 shim。

### 2.2 Chunk 状态机

```text
PENDING
  └→ EXTRACTING_TERMS
       └→ TRANSLATING_RAW
            └→ REWRITING_LITERARY
                 └→ AUDITING
                      ├→ JUDGING → COMPLETED
                      ├→ COMPLETED                 （高分、实体与 CJK 达标）
                      ├→ REWRITING_LITERARY       （质量回流）
                      ├→ FAILED                   （执行/API 失败，可重试）
                      └→ PERMANENTLY_FAILED       （救援预算耗尽，保留 fallback）

COMPLETED → DIRTY                                （决策或结构变化触发定向重跑）
DIRTY     → REWRITING_LITERARY / COMPLETED
PERMANENTLY_FAILED → DIRTY                       （证据变化或显式重置预算）
```

只有 `COMPLETED` 可进入合并与交付。`DIRTY`、`FAILED`、`PERMANENTLY_FAILED`、在途阶段、reconcile 失败或确定性修复失败都会阻止合并；`--allow-incomplete` 仅供排障，不属于生产流程。

fallback 表示“保留已有产出”，但不表示合格：质量重试耗尽时写入当时最佳版本供后续恢复，gate ③/⑨ 会直接拦截 fallback、`quality_waived` 和 `quality_degraded`。

### 2.3 生成与判断分离

默认角色如下。模型、`api_base` 和密钥值均可替换，角色契约不变；多个角色可以指向同一个 LLM，甚至共用同一个 key。

| 角色 | 规范密钥变量 | 默认后端 | 职责 |
| --- | --- | --- | --- |
| `literal_translator` | `LITERAL_TRANSLATOR_API_KEY` | Qwen | 直译、典故/实体召回、轻量分类、判断层 L2 |
| `secondary` | `SECONDARY_API_KEY` | DeepSeek | 文学润色、考据确认、旧 critic 路径、深读 |
| `primary` | `PRIMARY_API_KEY` | MiniMax | 最终裁决、风格剖面、审读、困难片段与救稿 |
| System One | `SYSTEM_ONE_API_KEY` | MoArk `d3-flash` | 校准概率裁决；`jev` 是兼容标签 |

“默认后端”仅是当前 `config.yaml` 的出厂取值，不是代码约束。`confidence_source=jev` / `_backend_path=jev` 才表示校准 System One；`legacy`、`openai_compat`、`mock` 不得冒充校准结果。

### 2.4 单写者与锁

- 一键脚本持有 `db/.sagatrans.lock`，Python 写命令通过 `_MUTATING_COMMANDS` 共用同一把锁。
- 另有运行期副锁，防御主锁文件被 unlink 后出现双实例。
- 不得从另一个进程绕过 CLI 直接写 `db/`、`output/` 或 `input/book_profile.json`。
- `SAGATRANS_ALLOW_CONCURRENT` 只用于确认无并发风险的手工排障，不得用于生产。

---

## 3. 完整工作流

`scripts/translate_book.sh` 的生产顺序如下；任一步硬失败都会停止并保留证据：

```text
preflight → split/EPUB → profile → title-contract/source-glossary
          → init → pipeline → rescue → consolidate
          → finalize → book-repair → recalibrate
          → merge → reference-notes → notes-normalize
          → proofread → book-surface-repair → reference-notes --verify
          → qa-report → lint → gate → cleanup（可选）
```

### 3.1 输入、切分与转换审计

- 支持 EPUB、TXT 和 Markdown；EPUB 保留 TOC 的 Part/章层级。
- `input/chXX.md` 是证据匹配基准；`input/chapter_structure.json` 保存分部与叶章节身份。
- `input_prep.skip_titles` 命中的 Cover、Title Page、Contents、Index 等非正文文档会写入 `input/_skip/`，不参与翻译。
- 这些策略排除章节也会从转换覆盖率分母中剔除，但会在 `input/_conversion_audit.md` 单独列出 ID 与 oracle token 数，避免静默豁免。
- 转换审计要求全书覆盖率 ≥99.5%、每个参与翻译的章节 ≥90%；结构缺失、重复标题无法消歧或覆盖率不足均由 gate ⑤ 拦截。

### 3.2 风格剖面、标题契约与源术语表

- `style-profile` 生成 `input/book_profile.json`。深读注记使用统一 envelope：`id, type, chapters, claim, evidence, confidence, status, source_model, created_at`。
- `input/title_contract.json` 是 merge 的唯一标题权威，绑定章源哈希、书名、分类、编号和中文标题。章节源变化后旧契约 stale，禁止复用。
- 纯编号或罗马数字章节可渲染为“第一百零五章（CV）”；正文题名必须汉化。
- `input/source_glossary.json` 从 EPUB 显式 `TERM: definition` 附录抽取权威术语。未绑定中文名只告警；已绑定但成稿缺失由 gate ⑲ 判红。

### 3.3 单 chunk 质量闭环

1. 提取术语、实体与典故；
2. 直译并注入命中的 Decision；
3. 文学润色；
4. critic 多维审计；
5. 校准 System One 裁决；
6. 未达标时回 `REWRITING_LITERARY`，达到阈值可高分直通；
7. API/执行失败进入 `FAILED`；质量重试耗尽进入 `PERMANENTLY_FAILED`；
8. `pipeline`/`rescue` 按持久救援预算从可复用阶段续跑，证据指纹变化可有限重开 PF。

失败分类、续跑阶段、分数与后端写入 `output/rescue/failure_ledger.jsonl`，摘要见 `rescue_report.md`。

### 3.4 全书收敛与回溯治理

- `init` 把 chunk 与 `source_sha256` 绑定；源文一旦变化，同 ID 旧任务和旧 `COMPLETED` final 会重置。`--force` 的 smart-force 只在源文未变时保留已完成块。
- `consolidate --max-rounds N` 消费 pending backtrack，并接管全部非 `COMPLETED` 状态。
- `pending-reconcile` 将遗留 pending 分为 satisfied / covered / outstanding / orphan；默认只读。
- name-only 修复必须同时更新 final、critic 证据、pending 状态与 Decision 锁，不能只替换文本后仍让 chunk 保持 DIRTY。
- 只有 DIRTY=0 且无其他阻塞状态时才允许合并。

### 3.5 成书装配与注释

1. `finalize --apply` 统一引号、脚注制式和策略元语；
2. `book-repair --apply` 只修 source/raw/literary 能逐项证明的问题；
3. `recalibrate-critic` 重审确定性修复后 stale 的 critic 证据；
4. merge 按章节自然序合并 finals，标题只消费 `title_contract.json`；
5. `reference-notes --apply` 从 Decision DB 的可交付决策补全考据注；
6. `notes-normalize --apply` 去重、孤儿改锚、顺编号；
7. `proofread --apply` 只清理可证明的非正文残留、不可见字符和拼接伪影；
8. `book-surface-repair --apply` 修复标题、错锚脚注、重复 marker、书名页英文题名、内联注制式和专名分隔符变体；
9. `reference-notes --verify` 重新绑定表层修复后的最终字节；
10. `qa-report`、`lint` 和 `gate` 重建并核验交付证据。

脚注 id 允许合法复用。只有同一 id 在不同锚点主题明显不匹配且相隔较远时才判错锚；`book-surface-repair` 只删除错误引用，不改写注文或正文。疑似合法的近邻复用保留为 warning。

`book_surface_audit.json` 同时绑定 merged、title contract 和 source glossary 的 SHA-256。任一文件变化后旧报告立即失效；gate ⑲ 会重新扫描当前成稿，避免“报告自称 verified”造成误放行。

---

## 4. 项目结构

```text
OpenLiterary/
├── config.yaml                  # 路由、模型、质量阈值、流水线与 gate 配置
├── .env.example                 # 角色密钥模板
├── requirements-core.txt        # 生产最小依赖
├── requirements.txt             # 核心依赖 + EPUB 工具
├── db/
│   ├── workflow.db              # chunk 状态机
│   ├── decision_db.sqlite       # 术语、译名、实体与典故权威事实源
│   └── .sagatrans.lock          # 单实例锁
├── input/
│   ├── chXX.md                  # 章源
│   ├── chapter_structure.json   # Part/章层级
│   ├── title_contract.json      # 标题与编号唯一权威
│   ├── source_glossary.json     # 源书显式术语表
│   ├── verse_manifest.json
│   ├── _conversion_audit.md
│   ├── book_profile.json        # 运行产物
│   └── story_graph.json         # 运行产物
├── output/
│   ├── chXX/                    # raw/literary/critic_report/final 制品
│   ├── <中文书名>.md            # 合并成书
│   ├── build_manifest.json      # 交付血缘
│   ├── logs/runs/               # JSONL、日志与 SHA256 封存证据
│   ├── rescue/                  # 救援账本与摘要
│   ├── ledger/llm_calls.jsonl   # 请求/token 账本
│   ├── QA_REPORT.md
│   ├── book_lint.md
│   ├── proofread_report.*
│   ├── book_surface_audit.*
│   └── reference_note_coverage.*
├── scripts/
│   ├── translate_book.sh        # 一键生产流程
│   ├── build_integrated.py      # src → translator_agent.py
│   ├── sync_book_lint_mirror.py # book_lint 镜像同步
│   ├── task_log_tee.py          # 运行日志与时间戳
│   ├── build_epub.py            # 可选 EPUB3 导出
│   ├── editor_review.py
│   ├── pun_audit.py
│   ├── literary_metrics.py
│   └── probe_role.py / probe_effort_ab.py
├── src/
│   ├── main.py                  # 模块化 CLI
│   ├── translator_agent.py      # 自动生成快照，禁止手改
│   ├── pipeline.py              # 状态机、质量闭环、gate
│   ├── splitters.py             # EPUB/TXT/MD 切分与转换审计
│   ├── rescue.py                # 失败分类和救援
│   ├── judgment_layer.py        # 注记 schema、L1/L2 与注入
│   ├── story_graph.py           # 确定性实体/场景图
│   ├── story_graph_query.py
│   ├── setup_payoff_audit.py
│   ├── style_profiler.py
│   ├── recalibrate.py
│   ├── reference_notes.py       # 考据注确定性落注
│   ├── book_surface.py          # 标题/脚注/专名表层契约与修复
│   ├── proofread.py
│   ├── book_repair.py
│   ├── book_lint.py
│   └── usage_ledger.py
└── tests/                       # 契约、回归与事故复现测试
```

生成文件纪律：业务改动只写 `src/`；修改 `src/book_lint.py` 后同步镜像；重建单体后再运行 `--check`。`input/book_profile.json`、`input/story_graph.json`、`db/`、`output/` 与 `.env` 均为本机运行产物，默认不入库。

---

## 5. 安装与配置

### 5.1 安装

```bash
git clone https://github.com/Taotie2002/OpenLiterary.git
cd OpenLiterary

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-core.txt
python3 -m pip install -r requirements.txt
python3 -m pip install pytest

cp .env.example .env
# 编辑 .env，填写四个角色密钥；允许四个角色共用同一 LLM/key。
```

依赖装在 conda 或其他解释器时，必须让脚本使用同一个 Python：

```bash
SAGATRANS_PYTHON=/home/zyu/miniconda3/bin/python \
  ./scripts/translate_book.sh book.epub
```

解释器选择优先级：`SAGATRANS_PYTHON` → 项目 `.venv/bin/python` → `PATH` 中的 `python3`。

### 5.2 密钥来源

`.env` 是正常使用的唯一密钥源：

```dotenv
LITERAL_TRANSLATOR_API_KEY=...
PRIMARY_API_KEY=...
SECONDARY_API_KEY=...
SYSTEM_ONE_API_KEY=...
```

`src/config.py` 启动时读取项目根 `.env` 并在内存中展开 `${...}`，不会把密钥导出到 `os.environ`。解析优先级为：`.env` 规范角色名 → shell 规范角色名 → `.env` 旧名 → shell 旧名。仍未解析时，在实际调用客户端或 preflight 处 fail-closed。

兼容旧名：

| 旧变量 | 规范变量 |
| --- | --- |
| `QWEN_API_KEY` | `LITERAL_TRANSLATOR_API_KEY` |
| `DEEPSEEK_API_KEY` | `SECONDARY_API_KEY` |
| `MINIMAX_API_KEY` | `PRIMARY_API_KEY` |
| `MOARK_API_KEY` / `TYPESAFE_API_KEY` | `SYSTEM_ONE_API_KEY` |

禁止把真实 key 写入 `config.yaml`、README 或测试 fixture。错误信息只报告角色与变量名，不输出密钥值。

### 5.3 主要配置段

| 配置段 | 说明 |
| --- | --- |
| `models` | 三个角色的 `api_base`、`api_key`、`model_name` |
| `llm_backend` / `openai_api` | 后端类型、HTTP 重试、退避和超时 |
| `task_routing` | 任务 → 角色、effort、temperature、max_tokens、extra_body |
| `pipeline` | 调度、质量重试、早停、双稿、回溯、救援、name-only 与 gate 阈值 |
| `judgment_injection` | 注记是否注入生成 prompt，默认关闭 |
| `story_graph` | 图谱路径、共现窗口、覆盖率与场景长度 |
| `decision_engine` | 决策回溯触发、scope、队列与预算 |
| `critic_thresholds` / `typesafe_thresholds` | critic 与校准 verdict 门槛 |
| `typesafe` | System One 连接、批大小、timeout 与实体问题路由 |
| `gate` / `book` / `verse` | 交付开关、书籍制式和韵文参数 |
| `input_prep` | 非正文章节排除与文本伪影修复 |

`SAGATRANS__...` 仅用于 CI、排障和一次性实验：

```bash
SAGATRANS__MODELS__PRIMARY__MODEL_NAME=your-model \
SAGATRANS__MODELS__PRIMARY__API_BASE=https://api.example.com/v1 \
python3 -m src.main pipeline --chapter ch01
```

### 5.4 运行环境变量

| 变量 | 作用 |
| --- | --- |
| `SAGATRANS_PYTHON` | 一键脚本解释器最高优先级 |
| `SAGATRANS_ALLOW_BUILTIN` | 仅允许无 `src/` 的快照使用 builtin-mock；默认拒绝配置降级 |
| `SAGATRANS__STRICT` | `1` 时禁止任何配置降级 |
| `SAGATRANS_LOCK_HELD` | 一键脚本持锁标记；不要手工伪设 |
| `SAGATRANS_LOCK_PATH` / `SAGATRANS_GUARD_LOCK_PATH` | 主锁/副锁路径覆盖 |
| `SAGATRANS_ALLOW_CONCURRENT` | 应急并发旁路；不得用于生产 |
| `SAGATRANS_REQUIRE_BOOK_SURFACE` | `1` 时 gate ⑲ 禁止 `not_applicable`；生产脚本自动设置 |
| `SAGATRANS_USAGE_LEDGER_PATH` | 覆盖用量账本路径 |
| `SAGATRANS_USAGE_LEDGER=0` | 关闭账本写入 |
| `SAGATRANS_USAGE_LEDGER_STRICT=1` | 账本写入失败时阻断调用 |

代理使用 SOCKS 时必须安装 `PySocks`。报错 `Missing dependencies for SOCKS support.` 表示本地解释器缺包，不是上游 LLM 故障；DNS 受限时优先 `socks5h://`。

---

## 6. 使用方式

### 6.1 一键流程

```bash
./scripts/translate_book.sh book.epub
```

常用选项：

| 选项 | 作用 |
| --- | --- |
| `--force` | smart-force：源文未变的 COMPLETED 保留；源文变化或未完成块重置 |
| `--dry-run` | 使用 mock 后端，不消耗额度，gate 跳过 |
| `--skip-epub` | 直接使用现有 `input/ch*.md` |
| `--merge-only` | 跳过翻译调度，直接完成全书收口 |
| `--reset` | 破坏性重置 DB、`output/` 与 `input/`；生产慎用 |
| `--clean` | 成功后删除 raw/literary/critic_report，保留 final JSON 与 DB |
| `--clean-only` | 独立清理模式，无需输入文件 |
| `--consistency` | 合并后追加命名一致性报告 |
| `--golden-gate` | 合并后运行参考基线质量门禁；失败仅 WARN |
| `--allow-incomplete` | 强制放行未收敛合并且跳过硬闸；仅供排障 |
| `--no-normalize` | 跳过 finalize 样式规范化 |
| `--skip-deep-profile` | 跳过全书深读，只使用抽样剖面 |

常用示例：

```bash
# 跳过 EPUB 转换，使用现有章源
./scripts/translate_book.sh book.epub --skip-epub

# 已有 final.json，只重做全书收口
./scripts/translate_book.sh --merge-only

# 低成本验证流程结构
./scripts/translate_book.sh book.epub --dry-run

# 清理中间产物
./scripts/translate_book.sh --clean-only
```

Ctrl+C 第一次给出警示并继续，第二次才中止；DB 保留，可断点续跑。成品默认写到 `output/<中文书名>.md`，书名未识别时回退 `translated_full.md`。

### 6.2 模块化 CLI

```bash
python3 -m src.main --help
```

常用命令：

| 类别 | 命令与用途 |
| --- | --- |
| 翻译调度 | `split`、`init`、`pipeline`、`rescue`、`requeue`、`consolidate`、`recalibrate-critic` |
| 一致性治理 | `consistency`、`name-authority-audit/align`、`pending-reconcile`、`name-only-fastpath`、`completed-name-repair`、`confirmed-term-drift-repair` |
| 成书交付 | `finalize`、`book-repair`、`reference-notes`、`notes-normalize`、`proofread`、`title-contract`、`source-glossary`、`book-surface-audit/repair`、`qa-report`、`lint`、`gate`、`book-link-audit` |
| 研究诊断 | `style-profile`、`story-graph`、`story-graph-query`、`setup-payoff-audit`、`drift-audit`、`query-gold-set`、`golden`、`golden-gate` |
| 成本证据 | `usage-report`、`usage-reconcile` |

典型收口命令：

```bash
python3 -m src.main consolidate --max-rounds 3
python3 -m src.main qa-report
python3 -m src.main lint
python3 -m src.main gate
```

带 `--apply` 的破坏性命令应先在只读或 dry-run 模式检查报告；具体默认行为以命令帮助和实际报告为准。`reference-repair` 即使不加 `--apply` 也会调用确认模型，只是不写 Decision DB。

### 6.3 旧成书重新收口

旧成书不会因为升级自动改写。需要重新通过 Round 176 门禁时，优先使用：

```bash
./scripts/translate_book.sh --merge-only
python3 -m src.main gate
```

`--merge-only` 会自动准备标题契约和源术语表，并执行注释、机械排错、表层修复、QA、lint 与 gate。若个人脚本手工拼装收口步骤，则必须在 `book-surface-repair` 后运行 `book-link-audit --update-merged --stage book-surface-repair`，否则 gate ⑫ 会判定 merged 血缘陈旧。

---

## 7. 交付门禁与证据链

### 7.1 交付门禁：gate（①–⑲ fail-closed）十九项不变量

1. **状态机**：全部 chunk `COMPLETED`，无 DIRTY/PF/FAILED/在途残留。
2. **产物数量**：每章 final 数等于 DB 任务数，且无不应存在的 backup。
3. **QA_REPORT**：无 fallback；`final_count`、chunk 集合和逐块哈希与当前 final 一致。
4. **book lint**：无 failure；warning 保留在 `book_lint.md`。
5. **转换审计**：全书覆盖率 ≥99.5%、每个参与翻译章节 ≥90%；EPUB 结构完整。
6. **韵文对齐**：`verse_lint` 无失败。
7. **双关 watchlist**：核销覆盖完整，无未解释 uncovered。
8. **校准裁决**：critic 证据与当前 final 形成 `exact/repaired`，或明确标为 legacy；`stale`、缺失、解析失败判红。
9. **fallback final**：`metadata.fallback`、`quality_waived`、`quality_degraded` 为真直接判红。
10. **机械排错**：proofread 阻断项为 0；gate 独立复核。
11. **全书修复**：book-repair 无待修/未决高危项，final 与修复 manifest 一致。
12. **全书链接**：source/chunk/final/merged 哈希、顺序与日志封存证据一致。
13. **回溯队列**：无未解释 outstanding/blocked/orphan pending。
14. **用量账本**：带 `logical_call_id` 的 critic 报告必须有同源 provider token 记录。
15. **⑮ 工作队列源文**：按当前章源重切分后核对 DB 的 `text_content/source_sha256`。
16. **⑯ 风格剖面新鲜度**：profile 的输入章哈希匹配当前全书。
17. **⑰ 决策源文出处**：Decision DB 的非空 `source_key` 仍能在当前书源观察到。
18. **⑱ 考据注**：脚注制式与策略一致；全量重算 eligible/covered/uncovered；每条 evidence 必须能在成稿找到“译名 + 同 note_id 标记 + 非空定义”。
19. **⑲ 成书表层**：标题契约新鲜完整；H1 与契约一致；脚注错锚、重复 marker、内联注混制、书名页英文标题、专名分隔符变体和已绑定源术语缺译均为 0；merged/title-contract/source-glossary 三重 SHA-256 必须匹配当前文件。

生产脚本设置 `SAGATRANS_REQUIRE_BOOK_SURFACE=1`，正式交付不能跳过 ⑲。gate 全绿证明交付不变量成立，不证明文风成熟、脚注密度合理或叙述声音统一。

### 7.2 运行日志与 manifest

- `output/logs/runs/<run_id>.jsonl` 和 `.log` 记录 `run_start`、命令、stage、artifact、gate 结果和 `run_end`。
- 有效屏幕输出带秒级 `+08:00` 时间前缀；JSONL 使用毫秒级 ISO-8601，`seq` 在同一 run 内严格递增。
- `.sha256` 记录 JSONL/log 哈希、字节数和最后序号；封存后只允许纯追加。
- `output/build_manifest.json` 记录 source → chunk → final → merged、章节顺序、DB 任务数、profile/graph 新鲜度和日志证据。
- 任何改写 merged 的步骤都必须更新 manifest 哈希，否则 gate ⑫ 判红。

### 7.3 LLM 用量账本

`output/ledger/llm_calls.jsonl` 一次可计费请求一行，记录 run/chunk/stage、逻辑调用 ID、模型与角色、token、状态、延迟、finish reason、reasoning/content 字符数和错误类别。账本不保存正文，只保存哈希与字符数。

```bash
python3 -m src.main usage-report --usage-group-by stage
python3 -m src.main usage-report --usage-chapter ch07 --usage-group-by model
python3 -m src.main usage-reconcile --require-critic \
  --usage-json-out /tmp/usage_reconcile.json
```

账本写入默认 fail-open，`usage-reconcile` fail-closed。pytest 未显式设置账本路径时，模型调用不会污染生产账本。

---

## 8. 测试与发布检查

```bash
# 重点契约
python3 -m pytest -q \
  tests/test_round173_conversion_cite_and_audit_diagnostics.py \
  tests/test_round168_reference_notes.py \
  tests/test_round176_book_surface.py

# 全量回归；/tmp 较小或位于 tmpfs 时必须换临时目录
mkdir -p /var/tmp/sagatrans-pytest
TMPDIR=/var/tmp/sagatrans-pytest python3 -m pytest -q tests/

# 修改 src/ 后的生成物检查
python3 scripts/build_integrated.py
python3 scripts/build_integrated.py --check
python3 scripts/sync_book_lint_mirror.py --check
bash -n scripts/translate_book.sh
git diff --check
```

发布必须同时满足：

- Python 3.10 与 3.13 全量测试通过；
- `build_integrated.py --check` 报告 0 顶层冲突、0 自由名缺失、shim 全覆盖；
- `sync_book_lint_mirror.py --check` 镜像一致；
- 生产 `gate` ①–⑲ 全绿。

---

## 9. 生产基线

### Round 175 · 《白鲸》完整生产运行

- 143 章、875 个 chunk，`875/875 COMPLETED`；fallback 0、missing/orphan 0；
- 成稿 462,975 字符、143 个 H1；594 个脚注定义 / 607 个引用，悬空 0；
- 校准裁决 100%；lint failure 0；全书链接审计 438/438；critic 账本覆盖 875/875；
- 考据注 `verified / existing=400 / not_found=0`；
- 当时 gate ①–⑱ 全绿，转换覆盖率 100%。

### Round 176 · 成书表层复验

- 143/143 个 H1 获得权威标题，正文题名缺译 0；
- 原成稿表层阻断 230 项：143 个标题契约不匹配、84 个英文正文标题、2 个重复 H1/H2、1 个内联注载体；
- `book-surface-repair --apply` 在临时副本执行 147 个确定性操作，阻断项 230 → 0，`unresolved=[]`；
- merged、title contract、source glossary 三重哈希重新核验通过；
- 真实 Moby Dick EPUB 抽取 89 条显式术语表条目；未绑定中文名只告警，不伪造译名。

### 历史基线 · 《一九八四》

23 章、387 chunk；`387/387 COMPLETED`；校准 100%；考据注 132/132 covered；当时十八项 gate 全绿。该基线用于验证多 Part、重名章节、注释覆盖与源文契约链路。

历史项目《沙丘》的 953 chunk 重放用于验证大规模分片与注记链路；《化身博士》用于验证 Round 164 交付证据链。它们不替代当前生产基线。

---

## 10. 判断层、知识图谱与研究边界

判断层和故事图是研究工具，不是第二术语事实源：

- 实体来自 Decision DB / entity registry，场景来自章源与结构；
- 叙事边只来自 L1∧L2 通过的 active 注记，每条边带 provenance；
- 无法解析的 alias 写入 `knowledge_gaps`，不静默合并；
- `story_graph.json` 记录 fingerprint，可无 LLM 重建；
- `story-graph-query` 支持有界多跳、注记种子、DPP 重排与可选 LLM 证据复核，不写图、不改译文；
- `setup-payoff-audit` 只允许模型从候选 ID 中选择回收场景，evidence 由代码从章源组装后重新过 L1/L2。

研究建议：先验证 evidence 是否落到章源，再检查 L2 是否拒绝术语断言，最后查看 `knowledge_gaps` 与 fingerprint。

### 维护规则

- 只修改 `src/` 散装模块，不手改 `src/translator_agent.py`；
- 修改 `src/book_lint.py` 后同步镜像并跑 parity；
- 新增写 DB/制品的命令必须接入 `_MUTATING_COMMANDS` 或显式 `--apply` 锁判定；
- 不为通过测试降低断言；配置清理、schema 兼容、封存语义和 gate 行为必须有回归测试；
- 未经明确授权，不提交、push、清空生产 DB 或启动全量付费翻译。

### 权益边界

本项目只应处理**公有领域或已获授权**的作品；译文版权与使用责任由部署者承担。模型端点、代理和配额因环境而异，不得把真实凭据提交到仓库。

---

**一句话：模型提出译文，代码保存事实；注记提供叙事上下文，交付 gate 决定能否交付。gate 不判断文学是否定稿。**
