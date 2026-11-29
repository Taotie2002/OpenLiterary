"""
SagaTrans 任务状态机（TaskState + TaskScheduler）

源：原整合脚本 §1（枚举）+ §3（调度器），拆分到独立模块。
"""
from __future__ import annotations

import json
import hashlib
import re
import sqlite3
import threading
import time
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

# Round 130: 回溯治理预算读取（config.yaml decision_engine 段）。
# 模块级 import 仅服务散装树；单体内该名字取头部 _config 适配层（与 DecisionEngine 同模式）。
from src.config import config as _config


# Section 1 — 枚举与类型定义
# ────────────────────────────────────────────────────────────────────

class TaskState(Enum):
    """任务生命周期状态"""
    # 基础流程状态
    PENDING = "PENDING"
    EXTRACTING_TERMS = "EXTRACTING_TERMS"
    TRANSLATING_RAW = "TRANSLATING_RAW"
    REWRITING_LITERARY = "REWRITING_LITERARY"
    AUDITING = "AUDITING"
    JUDGING = "JUDGING"

    # 终态与异常态
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"           # 失败，等待重试 (retries < 3)
    PERMANENTLY_FAILED = "PERMANENTLY_FAILED"  # 隔离态：预算耗尽；证据变化可自动重审

    # 回溯专属状态
    DIRTY = "DIRTY"             # 因 Decision DB 变更被标记为已污染，需局部重跑


VALID_TRANSITIONS = {
    TaskState.PENDING:          [TaskState.EXTRACTING_TERMS],
    TaskState.DIRTY:            [TaskState.EXTRACTING_TERMS],
    TaskState.FAILED:           [TaskState.EXTRACTING_TERMS, TaskState.TRANSLATING_RAW,
                                 TaskState.REWRITING_LITERARY, TaskState.AUDITING,
                                 TaskState.JUDGING, TaskState.PERMANENTLY_FAILED],
    TaskState.PERMANENTLY_FAILED: [],  # 终态：不可转移
    TaskState.EXTRACTING_TERMS: [TaskState.TRANSLATING_RAW, TaskState.FAILED],
    TaskState.TRANSLATING_RAW:  [TaskState.REWRITING_LITERARY, TaskState.FAILED],
    TaskState.REWRITING_LITERARY: [TaskState.AUDITING, TaskState.FAILED, TaskState.PERMANENTLY_FAILED],
    # AUDITING 可退回润色：实体硬失败等质量问题无需再走 Judge
    # Round 107: 高分直通 (R101 P1) 从 AUDITING 直接 COMPLETED, 跳过 judge.
    # 之前缺 COMPLETED 导致转移被拒, chunk 卡 AUDITING 死循环, 最终被 NO_PROGRESS_STREAK 误杀.
    TaskState.AUDITING:         [TaskState.JUDGING, TaskState.COMPLETED, TaskState.REWRITING_LITERARY, TaskState.FAILED, TaskState.PERMANENTLY_FAILED],
    TaskState.JUDGING:          [TaskState.COMPLETED, TaskState.REWRITING_LITERARY, TaskState.FAILED, TaskState.PERMANENTLY_FAILED],
    TaskState.COMPLETED:        [TaskState.DIRTY],
}



# T3：回溯触发精度 — 词边界精筛正则。
def _source_term_pattern(source_text: str):
    """构造「词边界」精筛正则（回溯触发精度）。

    - 仅字母参与边界（(?<![A-Za-z])/(?![A-Za-z])），避免 "well" 命中
      "dwelling"/"farewell" 之类子串；数字/CJK 不设边界（保护 "1984"、
      中文短语）。
    - 连字符与空白视作可互换分隔（变形容差：tea-party ≈ tea party）。
    - 大小写不敏感（源文大小写与决策条目常不一致）。
    - 大小写敏感：决策条目按原文摘录，大小写即语义（"Time" 不应命中
      任意小写 time；小写子串型伪匹配已由字母边界拦截）。唯一放宽：
      小写首字母词容忍句首大写（"please your Majesty" ≈ "Please ..."），
      仅放宽首字符、词内其余字符仍严格。
    返回 None 表示归一后为空。
    """
    norm = re.sub(r'\s+', ' ', (source_text or '').strip())
    raw_parts = [p for p in re.split(r'[\s\-]+', norm) if p]
    if not raw_parts:
        return None
    parts = [re.escape(p) for p in raw_parts]
    head = raw_parts[0][:1]
    if head.isalpha() and head.islower():
        parts[0] = (f'[{re.escape(head)}{re.escape(head.upper())}]'
                    f'{re.escape(raw_parts[0][1:])}')
    body = r'[\s\-]+'.join(parts)
    return re.compile(rf'(?<![A-Za-z]){body}(?![A-Za-z])')




# Section 3 — Scheduler 任务调度器
# ────────────────────────────────────────────────────────────────────

class TaskScheduler:
    def __init__(self, db_path="db/workflow.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._db_path_str = str(self.db_path)
        self._init_db()

    @property
    def conn(self):
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = sqlite3.connect(self._db_path_str, check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL;")
        return self._local.conn

    def _init_db(self):
        """初始化任务流转表"""
        cursor = self.conn.cursor()

        # 任务序列表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chunk_tasks (
                chunk_id TEXT PRIMARY KEY,
                chapter_id TEXT,
                text_content TEXT,
                source_sha256 TEXT,
                state TEXT NOT NULL,
                retries INTEGER DEFAULT 0,
                quality_retries INTEGER DEFAULT 0,
                last_error TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # 存量数据库兼容迁移
        try:
            cursor.execute('ALTER TABLE chunk_tasks ADD COLUMN quality_retries INTEGER DEFAULT 0')
            self.conn.commit()
        except sqlite3.OperationalError:
            pass

        # Round 130: 治理计数列（跨 episode 累计回溯轮数，不随质量计数清零）
        try:
            cursor.execute('ALTER TABLE chunk_tasks ADD COLUMN backtrack_rounds INTEGER DEFAULT 0')
            self.conn.commit()
        except sqlite3.OperationalError:
            pass

        # Round 133: 重试适配 override 列（no_content 签名 → 降档/换角救稿，按块持久化 JSON）
        try:
            cursor.execute('ALTER TABLE chunk_tasks ADD COLUMN retry_effort_overrides TEXT')
            self.conn.commit()
        except sqlite3.OperationalError:
            pass

        # Round 135: PF 复活计数列（PERMANENTLY_FAILED → DIRTY 的独立预算，
        # 不随质量计数/回溯计数清零）
        try:
            cursor.execute('ALTER TABLE chunk_tasks ADD COLUMN pf_requeues INTEGER DEFAULT 0')
            self.conn.commit()
        except sqlite3.OperationalError:
            pass

        # Round 147: 定向救援预算与续跑阶段。rescue_attempts 记录 cheap-first
        # 救援次数；rescue_stage 仅在 DIRTY 队列中短暂存在，批处理入口消费后清空。
        try:
            cursor.execute('ALTER TABLE chunk_tasks ADD COLUMN rescue_attempts INTEGER DEFAULT 0')
            self.conn.commit()
        except sqlite3.OperationalError:
            pass
        try:
            cursor.execute('ALTER TABLE chunk_tasks ADD COLUMN rescue_stage TEXT')
            self.conn.commit()
        except sqlite3.OperationalError:
            pass

        # Round 165: 章/块 ID 可复用，必须把任务绑定到它实际消费的源文字节。
        # 旧库先补列，再用当前 text_content 回填；下次 init 遇到同 ID 但不同
        # 源文时据此 fail-closed 重置，而不是把旧书 COMPLETED 当成新书已完成。
        cols = {row[1] for row in cursor.execute('PRAGMA table_info(chunk_tasks)')}
        if 'source_sha256' not in cols:
            cursor.execute('ALTER TABLE chunk_tasks ADD COLUMN source_sha256 TEXT')
            self.conn.commit()
        cursor.execute(
            'SELECT chunk_id, text_content FROM chunk_tasks '
            'WHERE source_sha256 IS NULL OR source_sha256 = ""'
        )
        for chunk_id, text_content in cursor.fetchall():
            digest = hashlib.sha256(str(text_content or '').encode('utf-8')).hexdigest()
            cursor.execute(
                'UPDATE chunk_tasks SET source_sha256 = ? WHERE chunk_id = ?',
                (digest, chunk_id),
            )
        self.conn.commit()
        
        # 批处理支持索引
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_state ON chunk_tasks(state)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_chapter ON chunk_tasks(chapter_id)')
        self.conn.commit()

    def init_chapter_tasks(self, chapter_id: str, chunks: list[str], force: bool = False):
        """批量注入章节任务，并把任务绑定到当前 chunk 源文字节。

        ``chNN_chunkNNN`` is a reusable slot, not proof that an old COMPLETED
        row belongs to the book currently under ``input/``.  A source-text
        mismatch therefore always resets the row, even without ``--force``.
        ``--force`` keeps its Round 11 meaning only for unchanged COMPLETED
        chunks (smart-force); it does not bless changed source bytes.

        Returns a deterministic summary used by init/repair callers.  Existing
        callers that ignore the return value keep their old behaviour.
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT chunk_id, state, text_content, source_sha256 "
            "FROM chunk_tasks WHERE chapter_id = ?",
            (chapter_id,),
        )
        existing = {row[0]: {
            "state": row[1],
            "text_content": row[2] or "",
            "source_sha256": row[3] or "",
        } for row in cursor.fetchall()}

        incoming = {
            f"{chapter_id}_chunk{i:03d}": text
            for i, text in enumerate(chunks)
        }
        source_changed: List[str] = []
        for chunk_id, text in incoming.items():
            row = existing.get(chunk_id)
            if not row:
                continue
            old_hash = row.get("source_sha256") or hashlib.sha256(
                str(row.get("text_content") or "").encode("utf-8")
            ).hexdigest()
            if old_hash != hashlib.sha256(text.encode("utf-8")).hexdigest():
                source_changed.append(chunk_id)
        source_changed_set = set(source_changed)

        skipped = 0
        preserved_completed = 0
        inserted = 0
        reset = 0
        for chunk_id, text in incoming.items():
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            row = existing.get(chunk_id)
            if row is None:
                cursor.execute('''
                    INSERT INTO chunk_tasks
                        (chunk_id, chapter_id, text_content, source_sha256, state)
                    VALUES (?, ?, ?, ?, ?)
                ''', (chunk_id, chapter_id, text, digest, TaskState.PENDING.value))
                inserted += 1
                continue

            changed = chunk_id in source_changed_set
            if force and not changed and row.get("state") == TaskState.COMPLETED.value:
                preserved_completed += 1
                if not row.get("source_sha256"):
                    cursor.execute(
                        "UPDATE chunk_tasks SET source_sha256 = ? WHERE chunk_id = ?",
                        (digest, chunk_id),
                    )
                continue
            if not force and not changed:
                skipped += 1
                continue

            cursor.execute('''
                UPDATE chunk_tasks SET
                    chapter_id = ?,
                    text_content = ?,
                    source_sha256 = ?,
                    state = ?,
                    last_error = NULL,
                    retries = 0,
                    quality_retries = 0,
                    retry_effort_overrides = NULL,
                    backtrack_rounds = 0,
                    pf_requeues = 0,
                    rescue_attempts = 0,
                    rescue_stage = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE chunk_id = ?
            ''', (chapter_id, text, digest, TaskState.PENDING.value, chunk_id))
            reset += 1

        # A changed source contract also invalidates rows beyond the new chunk
        # count.  On an ordinary unchanged init, leave them for the gate to
        # expose rather than mutating a possibly partial explicit chapter task.
        orphan_ids: List[str] = []
        if force or source_changed or len(existing) != len(incoming):
            cursor.execute('SELECT chunk_id FROM chunk_tasks WHERE chapter_id = ?', (chapter_id,))
            orphan_ids = sorted(set(row[0] for row in cursor.fetchall()) - set(incoming))
            if orphan_ids:
                placeholders = ','.join(['?'] * len(orphan_ids))
                cursor.execute(
                    f'DELETE FROM chunk_tasks WHERE chunk_id IN ({placeholders})',
                    tuple(orphan_ids),
                )
        self.conn.commit()

        if source_changed:
            print(f"  ♻️ 源文契约变化：重置 {len(source_changed)} 个同 ID 旧任务"
                  f"（{source_changed[:5]}…）")
        if force and preserved_completed:
            print(f"  🔒 smart-force：保留 {preserved_completed} 个源文未变的 COMPLETED chunk（不重译）")
        if orphan_ids:
            print(f"  🧹 清理 {len(orphan_ids)} 个旧 chunk DB 行: {orphan_ids[:8]}")
        if reset and force:
            print(f"🔄 --force 模式：重置 {reset} 个非 COMPLETED/源文变化 chunk")
        if skipped > 0:
            print(f"⚠️ 跳过 {skipped} 个已存在且源文一致的 chunk")
        print(f"✅ 章节 {chapter_id} 初始化完成，共 {len(chunks)} 个执行块。")
        return {
            "chapter_id": chapter_id,
            "expected": len(incoming),
            "inserted": inserted,
            "reset": reset,
            "skipped": skipped,
            "preserved_completed": preserved_completed,
            "source_changed": source_changed,
            "orphans_removed": orphan_ids,
        }

    def get_tasks_by_state(self, state: TaskState, batch_size: int = 10, chapter_id: str | None = None) -> List[Dict]:
        cursor = self.conn.cursor()
        if chapter_id:
            cursor.execute('''
                SELECT * FROM chunk_tasks
                WHERE state = ? AND chapter_id = ?
                ORDER BY chunk_id ASC LIMIT ?
            ''', (state.value, chapter_id, batch_size))
        else:
            cursor.execute('''
                SELECT * FROM chunk_tasks
                WHERE state = ?
                ORDER BY chunk_id ASC LIMIT ?
            ''', (state.value, batch_size))
        return [dict(row) for row in cursor.fetchall()]

    def update_task_state(self, chunk_id: str, new_state: TaskState, error_msg: str = None,
                          quality_retry: bool = False, allow_terminal_restore: bool = False):
        """更新任务状态（含转移合法性校验）。

        Round 124: allow_terminal_restore — 仅 _restore_dirty_backups 使用的例外：
        回溯重跑失败、恢复旧 final.json 时, PERMANENTLY_FAILED → COMPLETED 是合法
        语义（保留之前已合格的译文）。此前该转移被合法性校验静默拒绝 → 状态残留 PF,
        日志却假报 "已恢复…(COMPLETED)"（ch09 run2 曾出现 8 条）。

        Round 130（审计③）: 返回 bool —— True=已按预期更新；False=被拒绝（非法转移，
        状态未变），调用方可感知，避免日志与状态脱节。
        """
        cursor = self.conn.cursor()
        cursor.execute('SELECT state FROM chunk_tasks WHERE chunk_id = ?', (chunk_id,))
        row = cursor.fetchone()
        if row:
            from_state = TaskState(row[0])
            allowed = VALID_TRANSITIONS.get(from_state, [])
            terminal_restore = (
                allow_terminal_restore
                and from_state == TaskState.PERMANENTLY_FAILED
                and new_state == TaskState.COMPLETED
            )
            if new_state not in allowed and not terminal_restore:
                print(f"⚠️ [Scheduler] 非法转移 {chunk_id}: {row[0]} -> {new_state.value}"
                      f" (允许: {[s.value for s in allowed]})")
                return False
        if error_msg and quality_retry:
            cursor.execute('''
                UPDATE chunk_tasks
                SET state = ?, quality_retries = quality_retries + 1, last_error = ?, updated_at = CURRENT_TIMESTAMP
                WHERE chunk_id = ?
            ''', (new_state.value, error_msg, chunk_id))
        elif error_msg:
            cursor.execute('''
                UPDATE chunk_tasks
                SET state = ?, retries = retries + 1, last_error = ?, updated_at = CURRENT_TIMESTAMP
                WHERE chunk_id = ?
            ''', (new_state.value, error_msg, chunk_id))
        else:
            cursor.execute('''
                UPDATE chunk_tasks
                SET state = ?, last_error = NULL, updated_at = CURRENT_TIMESTAMP
                WHERE chunk_id = ?
            ''', (new_state.value, chunk_id))
        self.conn.commit()
        return True

    # ────────────────────────────────────────────────────────────────
    # Round 133: 块级重试适配 override（no_content 签名 → 降档/换角救稿）
    # payload 例: {"sig":"no_content","stage":"TRANSLATING_RAW","role":"primary",
    #             "effort":"xhigh","used_role":"primary","used_effort":"max",
    #             "down_delta":1,"rescue_used":false,"escalated":false,"applied_at":...}
    # 语义: role/effort = 下一次尝试应使用的角色与档位（apply 侧直接读取）。
    # ────────────────────────────────────────────────────────────────
    def get_retry_override(self, chunk_id: str) -> Optional[Dict]:
        """读取块级重试适配 override（JSON；无记录/列缺失/解析失败 → None）。"""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                'SELECT retry_effort_overrides FROM chunk_tasks WHERE chunk_id = ?',
                (chunk_id,))
            row = cursor.fetchone()
        except sqlite3.OperationalError:
            return None
        if not row or not row[0]:
            return None
        try:
            data = json.loads(row[0])
        except (json.JSONDecodeError, TypeError):
            return None
        return data if isinstance(data, dict) else None

    def set_retry_override(self, chunk_id: str, payload: Dict) -> bool:
        """写块级重试适配 override（JSON 序列化）；返回 True=已更新。"""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                'UPDATE chunk_tasks SET retry_effort_overrides = ?, '
                'updated_at = CURRENT_TIMESTAMP WHERE chunk_id = ?',
                (json.dumps(payload, ensure_ascii=False), chunk_id))
            self.conn.commit()
            return cursor.rowcount > 0
        except sqlite3.OperationalError:
            return False

    def clear_retry_override(self, chunk_id: str) -> bool:
        """清空块级重试适配 override。"""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                'UPDATE chunk_tasks SET retry_effort_overrides = NULL, '
                'updated_at = CURRENT_TIMESTAMP WHERE chunk_id = ?',
                (chunk_id,))
            self.conn.commit()
            return cursor.rowcount > 0
        except sqlite3.OperationalError:
            return False

    def reset_rescue_budget(self, chapter_id: str,
                            chunk_ids: Optional[List[str]] = None) -> List[str]:
        """Round 148: 复位指定章节/块的救援与执行预算（仅用于算法升级后的受控复活）。

        不改变任务状态，只清空救援计数、普通重试计数与旧 override；调用方
        仍需经过 _auto_rescue_existing_failures / queue_rescue 的正常门禁。
        """
        cursor = self.conn.cursor()
        params: List[object] = [chapter_id]
        sql = "SELECT chunk_id FROM chunk_tasks WHERE chapter_id = ?"
        if chunk_ids:
            placeholders = ",".join("?" for _ in chunk_ids)
            sql += f" AND chunk_id IN ({placeholders})"
            params.extend(chunk_ids)
        else:
            sql += " AND state != ?"
            params.append(TaskState.COMPLETED.value)
        cursor.execute(sql, tuple(params))
        targets = [str(row[0]) for row in cursor.fetchall()]
        if not targets:
            return []
        ph = ",".join("?" for _ in targets)
        cursor.execute(f'''
            UPDATE chunk_tasks
            SET rescue_attempts = 0, pf_requeues = 0, retries = 0,
                quality_retries = 0, retry_effort_overrides = NULL,
                updated_at = CURRENT_TIMESTAMP
            WHERE chunk_id IN ({ph})
        ''', tuple(targets))
        self.conn.commit()
        return targets

    def batch_update_state(self, chunk_ids: List[str], new_state: TaskState, error_msgs: Dict[str, str] = None, quality_retry: bool = False, reset_counters: bool = False):
        """批量更新任务状态 - 减少数据库往返开销

        Args:
            chunk_ids: 任务 ID 列表
            new_state: 目标状态
            error_msgs: 可选，按 chunk_id 分错误信息 {chunk_id: error_msg}
            quality_retry: 是否为质量重试（True=增 quality_retries，False=增 retries）
            reset_counters: 是否重置 retries 和 quality_retries 为 0（用于 DIRTY 回溯后重新计数）

        Returns (Round 130, 审计③):
            List[str] — 实际被更新的 chunk_id 列表（非法转移/不存在的 chunk 会被跳过，
            不再无声无息；调用方可据此感知拒绝情况）。
        """
        if not chunk_ids:
            return []
        cursor = self.conn.cursor()
        placeholders = ','.join('?' for _ in chunk_ids)

        # 获取当前状态并校验转移合法性
        cursor.execute(f'''
            SELECT chunk_id, state FROM chunk_tasks WHERE chunk_id IN ({placeholders})
        ''', tuple(chunk_ids))
        current_states = {row[0]: row[1] for row in cursor.fetchall()}

        valid_ids = []
        for cid in chunk_ids:
            cur = current_states.get(cid)
            if cur is None:
                print(f"⚠️ [Scheduler] chunk_id {cid} 不存在，跳过")
                continue
            from_state = TaskState(cur)
            allowed = VALID_TRANSITIONS.get(from_state, [])
            if new_state not in allowed:
                print(f"⚠️ [Scheduler] 非法转移 {cid}: {cur} -> {new_state.value} (允许: {[s.value for s in allowed]})")
                continue
            valid_ids.append(cid)

        if not valid_ids:
            return []

        # 逐条执行以保留各自的 error_msg
        for cid in valid_ids:
            msg = error_msgs.get(cid) if error_msgs else None
            if msg and quality_retry:
                cursor.execute('''
                    UPDATE chunk_tasks
                    SET state = ?, quality_retries = quality_retries + 1, last_error = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE chunk_id = ?
                ''', (new_state.value, msg, cid))
            elif msg:
                cursor.execute('''
                    UPDATE chunk_tasks
                    SET state = ?, retries = retries + 1, last_error = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE chunk_id = ?
                ''', (new_state.value, msg, cid))
            elif reset_counters:
                cursor.execute('''
                    UPDATE chunk_tasks
                    SET state = ?, retries = 0, quality_retries = 0, last_error = NULL, updated_at = CURRENT_TIMESTAMP
                    WHERE chunk_id = ?
                ''', (new_state.value, cid))
            else:
                cursor.execute('''
                    UPDATE chunk_tasks
                    SET state = ?, last_error = NULL, updated_at = CURRENT_TIMESTAMP
                    WHERE chunk_id = ?
                ''', (new_state.value, cid))
        self.conn.commit()
        return valid_ids

    def get_all_tasks_by_chapter(self, chapter_id: str) -> List[Dict]:
        """获取章节所有任务"""
        cursor = self.conn.cursor()
        cursor.execute('SELECT * FROM chunk_tasks WHERE chapter_id = ? ORDER BY chunk_id', (chapter_id,))
        return [dict(row) for row in cursor.fetchall()]

    def get_task(self, chunk_id: str) -> Optional[Dict]:
        """获取单个任务"""
        cursor = self.conn.cursor()
        cursor.execute('SELECT * FROM chunk_tasks WHERE chunk_id = ?', (chunk_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

    def trigger_backtrack(self, chunk_ids: List[str]) -> Dict[str, List[str]]:
        """回溯引擎：仅将已定稿(COMPLETED)的数据块标记为 DIRTY 重跑。

        与 VALID_TRANSITIONS 对齐：只允许 COMPLETED -> DIRTY。
        禁止对 JUDGING/AUDITING 等中间态打 DIRTY（否则会阻断 COMPLETED 并可能死循环）。
        尚未产出译文的 PENDING / EXTRACTING_TERMS 等也不回溯——后续阶段会自然读到新决策。

        Round 130 治理预算（防"回溯→重跑→再回溯"自激长跑）：
        单块累计回溯轮数 backtrack_rounds（跨 episode 持久，不随质量计数清零）达到
        decision_engine.max_backtrack_rounds_per_chunk 即冻结，不再标记 DIRTY。
        0 = 不限制（旧行为，向后兼容）。

        Round 135 PF 复活：被回溯登记触达的 PERMANENTLY_FAILED 终态块给一次重跑机会
        （Round 134 白名单/软通过可治愈实体族死循环；预算 decision_engine.pf_requeue_max，
        默认 1 次/块，0=关闭）。复活走同一 DIRTY 通道（final.json 自动转 backup，
        重跑失败由 _restore_dirty_backups 恢复旧版）；预算由 pf_requeues 单独管控，
        不受 backtrack_rounds 上限约束（终态块否则永久卡死）。

        Returns:
            {"dirty": [...], "over_cap": [...], "skipped_state": [...],
             "pf_requeued": [...], "pf_over_cap": [...]}
        """
        if not chunk_ids:
            return {"dirty": [], "over_cap": [], "skipped_state": [],
                    "pf_requeued": [], "pf_over_cap": []}
        de_cfg = getattr(_config, "decision_engine", {}) or {}
        try:
            cap = int(de_cfg.get("max_backtrack_rounds_per_chunk", 2) or 0)
        except (TypeError, ValueError):
            cap = 2
        try:
            pf_cap = int(de_cfg.get("pf_requeue_max", 1) or 0)
        except (TypeError, ValueError):
            pf_cap = 1
        cursor = self.conn.cursor()
        placeholders = ','.join('?' for _ in chunk_ids)
        cursor.execute(f'''
            SELECT chunk_id, state, COALESCE(backtrack_rounds, 0), COALESCE(pf_requeues, 0)
            FROM chunk_tasks WHERE chunk_id IN ({placeholders})
        ''', tuple(chunk_ids))
        dirty: List[str] = []
        over_cap: List[str] = []
        skipped_state: List[str] = []
        pf_requeued: List[str] = []
        pf_over_cap: List[str] = []
        for cid, state, rounds, pf_n in cursor.fetchall():
            if state == TaskState.PERMANENTLY_FAILED.value:
                if pf_cap > 0 and int(pf_n or 0) < pf_cap:
                    pf_requeued.append(cid)
                else:
                    pf_over_cap.append(cid)
                continue
            if state != TaskState.COMPLETED.value:
                skipped_state.append(cid)
                continue
            if cap > 0 and int(rounds or 0) >= cap:
                over_cap.append(cid)
                continue
            dirty.append(cid)
        if dirty:
            ph2 = ','.join('?' for _ in dirty)
            cursor.execute(f'''
                UPDATE chunk_tasks
                SET state = ?, backtrack_rounds = COALESCE(backtrack_rounds, 0) + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE chunk_id IN ({ph2})
            ''', (TaskState.DIRTY.value,) + tuple(dirty))
        if pf_requeued:
            ph3 = ','.join('?' for _ in pf_requeued)
            cursor.execute(f'''
                UPDATE chunk_tasks
                SET state = ?, pf_requeues = COALESCE(pf_requeues, 0) + 1,
                    backtrack_rounds = COALESCE(backtrack_rounds, 0) + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE chunk_id IN ({ph3})
            ''', (TaskState.DIRTY.value,) + tuple(pf_requeued))
        self.conn.commit()
        msg = f"🔄 已触发 {len(dirty) + len(pf_requeued)} 个数据块的回溯重构（标记 DIRTY）"
        if pf_requeued:
            msg += f"（其中 PF 复活 {len(pf_requeued)} 个）"
        if skipped_state:
            msg += f"（跳过 {len(skipped_state)} 个非 COMPLETED 状态）"
        if over_cap:
            msg += f"（治理冻结 {len(over_cap)} 个超单块预算）"
        if pf_over_cap:
            msg += f"（PF 复活预算用尽 {len(pf_over_cap)} 个）"
        print(msg + "。")
        return {"dirty": dirty + pf_requeued, "over_cap": over_cap,
                "skipped_state": skipped_state, "pf_requeued": pf_requeued,
                "pf_over_cap": pf_over_cap}

    def complete_name_only(
        self,
        chunk_id: str,
        *,
        final_path: str | Path,
        critic_report_path: str | Path,
        evidence_path: str | Path,
        final_sha256: Optional[str] = None,
    ) -> Dict[str, bool | str]:
        """Controlled ``DIRTY -> COMPLETED`` for a verified name-only repair.

        This deliberately does not add ``DIRTY -> COMPLETED`` to the global
        transition table.  The caller must provide all three persisted pieces
        of evidence, and this method CAS-checks the task state while preserving
        ``backtrack_rounds`` (a deterministic repair is not another retry).
        """
        final_p = Path(final_path)
        report_p = Path(critic_report_path)
        evidence_p = Path(evidence_path)

        def _read(path: Path) -> Optional[Dict]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                return None
            return data if isinstance(data, dict) else None

        def _sha_text(text: str) -> str:
            return hashlib.sha256(text.encode("utf-8")).hexdigest()

        def _sha_file(path: Path) -> str:
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for block in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(block)
            return h.hexdigest()

        final = _read(final_p)
        report = _read(report_p)
        evidence = _read(evidence_p)
        if not final or not isinstance(final.get("text"), str):
            return {"ok": False, "reason": "final_missing_or_unreadable"}
        current_final_sha = _sha_text(final["text"])
        if final_sha256 and str(final_sha256) != current_final_sha:
            return {"ok": False, "reason": "final_sha256_mismatch"}
        if not report:
            return {"ok": False, "reason": "critic_report_missing_or_unreadable"}
        if not evidence:
            return {"ok": False, "reason": "name_only_evidence_missing_or_unreadable"}

        expected = {
            "schema_version": 1,
            "chunk_id": str(chunk_id),
            "status": "verified_for_completion",
            "final_sha256_after": current_final_sha,
            "critic_final_sha256": current_final_sha,
            "critic_report_sha256": _sha_file(report_p),
            "pending_checked": True,
        }
        for key, value in expected.items():
            if evidence.get(key) != value:
                return {"ok": False, "reason": f"evidence_mismatch:{key}"}

        try:
            from src.recalibrate import critic_evidence_state
            proof = critic_evidence_state(
                report, final_p, project_root=final_p.parent.parent.parent)
        except Exception as exc:  # noqa: BLE001 - fail closed on verifier failure
            return {"ok": False, "reason": f"critic_binding_check_failed:{exc}"}
        if proof.get("status") != "exact":
            return {"ok": False, "reason": "critic_binding_" + str(proof.get("status"))}

        gate_cfg = getattr(_config, "pipeline", {}) or {}
        gate_cfg = gate_cfg.get("final_gate", {}) or {}
        calibrated = gate_cfg.get("calibrated_backends") or ["jev"]
        if isinstance(calibrated, str):
            calibrated = [calibrated]
        backend = str(report.get("_backend_path") or "")
        if backend not in {str(x) for x in calibrated}:
            return {"ok": False, "reason": f"critic_backend_uncalibrated:{backend}"}
        if not isinstance(report.get("scores"), dict) or not report.get("scores"):
            return {"ok": False, "reason": "critic_scores_missing"}

        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT state, rescue_stage FROM chunk_tasks WHERE chunk_id = ?",
            (chunk_id,))
        row = cursor.fetchone()
        if not row:
            return {"ok": False, "reason": "chunk_missing"}
        if row[0] != TaskState.DIRTY.value:
            return {"ok": False, "reason": f"state_not_dirty:{row[0]}"}
        if row[1]:
            return {"ok": False, "reason": "rescue_stage_present"}
        cursor.execute(
            "UPDATE chunk_tasks SET state = ?, last_error = NULL, "
            "updated_at = CURRENT_TIMESTAMP "
            "WHERE chunk_id = ? AND state = ? AND rescue_stage IS NULL",
            (TaskState.COMPLETED.value, chunk_id, TaskState.DIRTY.value))
        if cursor.rowcount != 1:
            self.conn.rollback()
            return {"ok": False, "reason": "state_cas_failed"}
        self.conn.commit()
        return {"ok": True, "reason": "completed_name_only",
                "final_sha256": current_final_sha}

    def reopen_name_only(self, chunk_id: str) -> Dict[str, bool | str]:
        """Compensate a name-only completion after a cross-DB commit failure.

        This is not a general ``COMPLETED -> DIRTY`` transition.  It exists only
        to undo ``complete_name_only`` when the Decision DB side could not be
        committed, and it deliberately does not consume backtrack budget.
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT state, rescue_stage FROM chunk_tasks WHERE chunk_id = ?",
            (chunk_id,))
        row = cursor.fetchone()
        if not row:
            return {"ok": False, "reason": "chunk_missing"}
        if row[0] != TaskState.COMPLETED.value:
            return {"ok": False, "reason": f"state_not_completed:{row[0]}"}
        if row[1]:
            return {"ok": False, "reason": "rescue_stage_present"}
        cursor.execute(
            "UPDATE chunk_tasks SET state = ?, updated_at = CURRENT_TIMESTAMP "
            "WHERE chunk_id = ? AND state = ? AND rescue_stage IS NULL",
            (TaskState.DIRTY.value, chunk_id, TaskState.COMPLETED.value))
        if cursor.rowcount != 1:
            self.conn.rollback()
            return {"ok": False, "reason": "state_cas_failed"}
        self.conn.commit()
        return {"ok": True, "reason": "reopened_after_decision_commit_failure"}

    def requeue_permanently_failed(self, chapter_id: str,
                                   chunk_ids: Optional[List[str]] = None,
                                   force: bool = False) -> Dict[str, List[str]]:
        """Round 135: 把 PERMANENTLY_FAILED 终态块恢复为 DIRTY（显式重跑通道，CLI 用）。

        预算：decision_engine.pf_requeue_max（默认 1 次/块；0=禁止自动，但 force 仍可）。
        复活后走 DIRTY 批处理：final.json → final_backup.json（重跑失败由
        _restore_dirty_backups 恢复旧版），质量计数在 DIRTY 批次入口清零。

        Returns:
            {"requeued": [...], "over_cap": [...], "skipped": [...]}
        """
        cursor = self.conn.cursor()
        if chunk_ids is None:
            chunk_ids = [t["chunk_id"] for t in self.get_all_tasks_by_chapter(chapter_id)]
        if not chunk_ids:
            return {"requeued": [], "over_cap": [], "skipped": []}
        de_cfg = getattr(_config, "decision_engine", {}) or {}
        try:
            pf_cap = int(de_cfg.get("pf_requeue_max", 1) or 0)
        except (TypeError, ValueError):
            pf_cap = 1
        ph = ','.join('?' for _ in chunk_ids)
        cursor.execute(f'''
            SELECT chunk_id, state, COALESCE(pf_requeues, 0)
            FROM chunk_tasks WHERE chunk_id IN ({ph})
        ''', tuple(chunk_ids))
        requeued: List[str] = []
        over_cap: List[str] = []
        skipped: List[str] = []
        for cid, state, pf_n in cursor.fetchall():
            if state != TaskState.PERMANENTLY_FAILED.value:
                skipped.append(cid)
                continue
            if force or (pf_cap > 0 and int(pf_n or 0) < pf_cap):
                requeued.append(cid)
            else:
                over_cap.append(cid)
        if requeued:
            ph2 = ','.join('?' for _ in requeued)
            cursor.execute(f'''
                UPDATE chunk_tasks
                SET state = ?, pf_requeues = COALESCE(pf_requeues, 0) + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE chunk_id IN ({ph2})
            ''', (TaskState.DIRTY.value,) + tuple(requeued))
        self.conn.commit()
        return {"requeued": requeued, "over_cap": over_cap, "skipped": skipped}

    def queue_rescue(self, chunk_id: str, resume_stage: str, reason: str,
                     increment_attempt: bool = True,
                     increment_full_requeue: bool = False,
                     reset_counters: bool = True) -> Dict:
        """Round 147: 把任意非 COMPLETED 块送入定向救援队列（DIRTY + stage）。

        与普通 requeue 不同，本方法保留 rescue_stage 供 _process_dirty_batch
        决定从 AUDITING / REWRITING / TRANSLATING_RAW 续跑，而不是每次回到术语提取。
        这是受控状态迁移：允许 PF → DIRTY，但预算由调用方（pipeline）校验。
        """
        cursor = self.conn.cursor()
        cursor.execute(
            'SELECT state, COALESCE(rescue_attempts, 0), COALESCE(pf_requeues, 0) '
            'FROM chunk_tasks WHERE chunk_id = ?', (chunk_id,))
        row = cursor.fetchone()
        if not row:
            return {"ok": False, "reason": "missing", "attempt": 0, "full_requeues": 0}
        attempt = int(row[1] or 0)
        full_requeues = int(row[2] or 0)
        attempt_new = attempt + (1 if increment_attempt else 0)
        full_new = full_requeues + (1 if increment_full_requeue else 0)
        if reset_counters:
            cursor.execute('''
                UPDATE chunk_tasks
                SET state = ?, rescue_stage = ?, rescue_attempts = ?,
                    pf_requeues = ?, retries = 0, quality_retries = 0,
                    last_error = ?, updated_at = CURRENT_TIMESTAMP
                WHERE chunk_id = ?
            ''', (TaskState.DIRTY.value, resume_stage, attempt_new, full_new,
                  reason, chunk_id))
        else:
            cursor.execute('''
                UPDATE chunk_tasks
                SET state = ?, rescue_stage = ?, rescue_attempts = ?,
                    pf_requeues = ?, last_error = ?, updated_at = CURRENT_TIMESTAMP
                WHERE chunk_id = ?
            ''', (TaskState.DIRTY.value, resume_stage, attempt_new, full_new,
                  reason, chunk_id))
        self.conn.commit()
        return {
            "ok": True,
            "attempt": attempt_new,
            "full_requeues": full_new,
            "resume_stage": resume_stage,
        }

    def stage_rescue_task(self, chunk_id: str, target_state: TaskState,
                          quality_retries: Optional[int] = None,
                          last_error: Optional[str] = None) -> bool:
        """把 DIRTY(rescue_stage) 落到具体执行阶段，并清空一次性 stage 标记。"""
        cursor = self.conn.cursor()
        cursor.execute(
            'SELECT state, rescue_stage FROM chunk_tasks WHERE chunk_id = ?',
            (chunk_id,))
        row = cursor.fetchone()
        if not row or row[0] != TaskState.DIRTY.value or not row[1]:
            return False
        cursor.execute('''
            UPDATE chunk_tasks
            SET state = ?, rescue_stage = NULL,
                quality_retries = COALESCE(?, quality_retries),
                last_error = COALESCE(?, last_error), updated_at = CURRENT_TIMESTAMP
            WHERE chunk_id = ?
        ''', (target_state.value, quality_retries, last_error, chunk_id))
        self.conn.commit()
        return True

    def find_chunks_containing(
        self,
        source_text: str,
        chapter_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[str]:
        """全文搜索包含 source_text 的 chunk_id（T3：两级筛选）。

        一级：SQL LIKE 粗筛（原样 + 空白归一两种形态，后者用 SQLite
        REPLACE 把块内 \\n/\\r/\\t 折成空格，覆盖跨行折行短语）；二级：
        Python 词边界精筛（见 _source_term_pattern）。limit 在精筛后截断。

        Args:
            source_text: 要匹配的原文片段
            chapter_id: 若给定则仅扫该章；None 表示全书
            limit: 最多返回条数（None=不截断）
        """
        if not source_text:
            return []
        pattern = _source_term_pattern(source_text)
        if pattern is None:
            return []
        norm_term = re.sub(r'\s+', ' ', source_text).strip()

        def _like_esc(s: str) -> str:
            return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

        raw_pat = f"%{_like_esc(source_text)}%"
        norm_pat = f"%{_like_esc(norm_term)}%"
        norm_sql = ("REPLACE(REPLACE(REPLACE(text_content, char(10), ' '), "
                    "char(13), ' '), char(9), ' ')")
        cond = f"text_content LIKE ? ESCAPE '\\' OR {norm_sql} LIKE ? ESCAPE '\\'"
        cursor = self.conn.cursor()
        if chapter_id:
            sql = (
                "SELECT chunk_id, text_content FROM chunk_tasks "
                f"WHERE chapter_id = ? AND ({cond}) "
                "ORDER BY chunk_id ASC"
            )
            params: list = [chapter_id, raw_pat, norm_pat]
        else:
            sql = (
                "SELECT chunk_id, text_content FROM chunk_tasks "
                f"WHERE {cond} "
                "ORDER BY chunk_id ASC"
            )
            params = [raw_pat, norm_pat]
        cursor.execute(sql, tuple(params))
        matched = []
        for chunk_id, text_content in cursor.fetchall():
            norm = re.sub(r'\s+', ' ', text_content or '')
            if pattern.search(norm):
                matched.append(chunk_id)
        if limit is not None and limit > 0:
            matched = matched[:int(limit)]
        return matched

    def get_completed_chunks(self, chapter_id: str) -> List[str]:
        """获取已完成的 chunk_id 列表"""
        cursor = self.conn.cursor()
        cursor.execute('''
            SELECT chunk_id FROM chunk_tasks
            WHERE chapter_id = ? AND state = ?
            ORDER BY chunk_id
        ''', (chapter_id, TaskState.COMPLETED.value))
        return [row['chunk_id'] for row in cursor.fetchall()]

    def delete_tasks(self, chunk_ids: List[str]):
        """永久删除指定任务（用于清理永久失败的任务）"""
        if not chunk_ids:
            return
        cursor = self.conn.cursor()
        placeholders = ','.join('?' for _ in chunk_ids)
        cursor.execute(f'DELETE FROM chunk_tasks WHERE chunk_id IN ({placeholders})', tuple(chunk_ids))
        self.conn.commit()


# ────────────────────────────────────────────────────────────────────
