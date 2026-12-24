"""SQLite state management for clarification sessions and ticket tracking."""
import json
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from config import CONFIG

# Nothing reaches Jira until the author confirms a draft, which moves its row
# from the first state of the pair to the second exactly once.
# A scored preview. "awaiting_confirmation" is what older versions stored.
PREVIEW_PENDING = "awaiting_confirmation"
PREVIEW_CREATING = "creating_ticket"
PREVIEW_STATES = (PREVIEW_PENDING, PREVIEW_CREATING)
# A minimal draft shown after the LLM failed.
RAW_DRAFT_PENDING = "awaiting_raw_confirmation"
RAW_DRAFT_CREATING = "creating_raw"
RAW_DRAFT_STATES = (RAW_DRAFT_PENDING, RAW_DRAFT_CREATING)

# The duplicate check did not finish. The user retries it, declares the
# request new or links it to the suggested issue; one action at a time.
DEDUP_PENDING = "awaiting_dedup_decision"
DEDUP_BUSY = "dedup_in_progress"
DEDUP_STATES = (DEDUP_PENDING, DEDUP_BUSY)


class StateManager:
    def __init__(self, db_path: str = CONFIG.DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    chat_id INTEGER PRIMARY KEY,
                    state TEXT NOT NULL DEFAULT 'idle',
                    original_message TEXT,
                    collected_answers TEXT DEFAULT '[]',
                    round INTEGER DEFAULT 0,
                    analysis_json TEXT,
                    created_at TEXT,
                    updated_at TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS failed_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER,
                    username TEXT,
                    message TEXT,
                    analysis_json TEXT,
                    error TEXT,
                    created_at TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tracked_tickets (
                    issue_key TEXT PRIMARY KEY,
                    chat_id INTEGER NOT NULL,
                    username TEXT,
                    last_status TEXT,
                    created_at TEXT,
                    updated_at TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sent_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    issue_key TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    sent_at TEXT,
                    UNIQUE(issue_key, alert_type)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS admin_chats (
                    chat_id INTEGER PRIMARY KEY,
                    username TEXT NOT NULL,
                    created_at TEXT,
                    updated_at TEXT
                )
            """)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
            if "draft_id" not in columns:
                conn.execute("ALTER TABLE sessions ADD COLUMN draft_id TEXT")
            if "user_id" not in columns:
                conn.execute("ALTER TABLE sessions ADD COLUMN user_id INTEGER")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(tracked_tickets)")}
            if "closed_at" not in columns:
                conn.execute("ALTER TABLE tracked_tickets ADD COLUMN closed_at TEXT")
            conn.commit()

    def _transaction(self):
        """Connection whose ``with`` block holds a write lock from the first read."""
        conn = sqlite3.connect(self.db_path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return closing(conn)

    # ── Sessions ──────────────────────────────────────────────────────────
    def get_session(self, chat_id: int) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM sessions WHERE chat_id = ?", (chat_id,)
            ).fetchone()
            if not row:
                return None
            return {
                "chat_id": row["chat_id"],
                "state": row["state"],
                "original_message": row["original_message"] or "",
                "collected_answers": json.loads(row["collected_answers"] or "[]"),
                "round": row["round"] or 0,
                "analysis_json": json.loads(row["analysis_json"]) if row["analysis_json"] else None,
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "draft_id": row["draft_id"],
                "user_id": row["user_id"],
            }

    def create_session(self, chat_id: int, original_message: str, user_id: Optional[int] = None):
        """``user_id`` is the author. A group chat has one session for all its members."""
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO sessions
                (chat_id, state, original_message, collected_answers, round, analysis_json,
                 created_at, updated_at, user_id)
                VALUES (?, 'analyzing', ?, '[]', 0, NULL, ?, ?, ?)""",
                (chat_id, original_message, now, now, user_id)
            )
            conn.commit()

    def update_session(self, chat_id: int, state: str, collected_answers: list, round_num: int, analysis_json: Optional[dict] = None):
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """UPDATE sessions SET state=?, collected_answers=?, round=?, analysis_json=?, updated_at=?
                WHERE chat_id=?""",
                (
                    state, json.dumps(collected_answers, ensure_ascii=False), round_num,
                    json.dumps(analysis_json, ensure_ascii=False) if analysis_json is not None else None,
                    now, chat_id,
                ),
            )
            conn.commit()

    def clear_session(self, chat_id: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM sessions WHERE chat_id = ?", (chat_id,))
            conn.commit()

    # ── Drafts waiting for confirmation ──────────────────────────────────
    def _save_pending(
        self,
        chat_id: int,
        state: str,
        original_message: str,
        collected_answers: list,
        round_num: int,
        payload: dict,
        token: str,
    ) -> None:
        """Store a decision for the user under a fresh id, which invalidates older buttons."""
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO sessions
                (chat_id, state, original_message, collected_answers, round,
                 analysis_json, created_at, updated_at, draft_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    state = excluded.state,
                    original_message = excluded.original_message,
                    collected_answers = excluded.collected_answers,
                    round = excluded.round,
                    analysis_json = excluded.analysis_json,
                    updated_at = excluded.updated_at,
                    draft_id = excluded.draft_id""",
                (
                    chat_id, state, original_message,
                    json.dumps(collected_answers, ensure_ascii=False), round_num,
                    json.dumps(payload, ensure_ascii=False), now, now, token,
                ),
            )
            conn.commit()

    def save_draft(
        self,
        chat_id: int,
        original_message: str,
        collected_answers: list,
        round_num: int,
        draft: dict,
        states: tuple[str, str] = RAW_DRAFT_STATES,
    ) -> str:
        """
        Store a draft and return the id for its buttons.

        ``request_id`` starts as the same value but never changes. It labels
        the Jira issue, so an issue from a lost attempt can be found.
        """
        draft_id = secrets.token_hex(8)
        payload = dict(draft, attempts=0, request_id=draft_id)
        self._save_pending(
            chat_id, states[0], original_message, collected_answers, round_num, payload, draft_id
        )
        return draft_id

    def claim_draft(
        self, chat_id: int, draft_id: str, states: tuple[str, str] = RAW_DRAFT_STATES
    ) -> Optional[Dict[str, Any]]:
        """
        Move a pending draft to its creating state and return it, or None if
        another press, a cancel or a newer draft got there first.

        The returned draft carries ``previous_attempts``: a non-zero value
        means an earlier creation may have reached Jira.
        """
        pending, creating = states
        now = datetime.now(timezone.utc).isoformat()
        with self._transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT analysis_json FROM sessions"
                " WHERE chat_id = ? AND state = ? AND IFNULL(draft_id, '') = ?",
                (chat_id, pending, draft_id),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return None
            draft = json.loads(row["analysis_json"] or "{}")
            # A preview stored by an older version has no id yet.
            draft.setdefault("request_id", draft_id or secrets.token_hex(8))
            previous = int(draft.get("attempts", 0))
            draft["attempts"] = previous + 1
            conn.execute(
                "UPDATE sessions SET state = ?, analysis_json = ?, updated_at = ? WHERE chat_id = ?",
                (creating, json.dumps(draft, ensure_ascii=False), now, chat_id),
            )
            conn.execute("COMMIT")
        return dict(draft, previous_attempts=previous)

    def release_draft(
        self, chat_id: int, draft_id: str, states: tuple[str, str] = RAW_DRAFT_STATES
    ) -> str:
        """
        Return a claimed draft to pending after a failed or unknown attempt.

        The buttons get a new id. Otherwise a second tap, already queued while
        Jira was timing out, would confirm again before the user saw the result.
        """
        pending, creating = states
        new_id = secrets.token_hex(8)
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE sessions SET state = ?, draft_id = ?, updated_at = ?"
                " WHERE chat_id = ? AND state = ? AND IFNULL(draft_id, '') = ?",
                (pending, new_id, now, chat_id, creating, draft_id),
            )
            conn.commit()
        return new_id

    def reopen_interrupted_draft(
        self, chat_id: int, older_than: timedelta, states: tuple[str, str] = RAW_DRAFT_STATES
    ) -> bool:
        """Reopen a claim left behind by a crash or restart mid-creation."""
        pending, creating = states
        cutoff = (datetime.now(timezone.utc) - older_than).isoformat()
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "UPDATE sessions SET state = ?, updated_at = ? WHERE chat_id = ? AND state = ? AND updated_at < ?",
                (pending, now, chat_id, creating, cutoff),
            )
            conn.commit()
            return cursor.rowcount == 1

    def draft_to_clarifying(
        self, chat_id: int, draft_id: str, states: tuple[str, str] = RAW_DRAFT_STATES
    ) -> bool:
        """Keep the request and answers but wait for one more clarification."""
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """UPDATE sessions SET state = 'clarifying', analysis_json = NULL,
                draft_id = NULL, updated_at = ?
                WHERE chat_id = ? AND state = ? AND IFNULL(draft_id, '') = ?""",
                (now, chat_id, states[0], draft_id),
            )
            conn.commit()
            return cursor.rowcount == 1

    def _delete_session(self, chat_id: int, state: str, token: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM sessions WHERE chat_id = ? AND state = ? AND IFNULL(draft_id, '') = ?",
                (chat_id, state, token),
            )
            conn.commit()
            return cursor.rowcount == 1

    def discard_draft(
        self, chat_id: int, draft_id: str, states: tuple[str, str] = RAW_DRAFT_STATES
    ) -> bool:
        """Delete a pending draft. A draft that is being created is kept."""
        return self._delete_session(chat_id, states[0], draft_id)

    def finish_draft(
        self, chat_id: int, draft_id: str, states: tuple[str, str] = RAW_DRAFT_STATES
    ) -> bool:
        """Delete a draft after Jira accepted it."""
        return self._delete_session(chat_id, states[1], draft_id)

    # ── Decision after an incomplete duplicate check ─────────────────────
    def save_dedup_decision(
        self,
        chat_id: int,
        original_message: str,
        collected_answers: list,
        round_num: int,
        payload: dict,
    ) -> str:
        """Wait for the user's choice under a fresh id, which invalidates older buttons."""
        token = secrets.token_hex(8)
        self._save_pending(
            chat_id, DEDUP_PENDING, original_message, collected_answers, round_num, payload, token
        )
        return token

    def move_dedup_decision(self, chat_id: int, token: str, source: str, target: str) -> bool:
        """Atomic state change for one decision id; False if someone else moved it."""
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "UPDATE sessions SET state = ?, updated_at = ? WHERE chat_id = ? AND state = ? AND draft_id = ?",
                (target, now, chat_id, source, token),
            )
            conn.commit()
            return cursor.rowcount == 1

    def discard_dedup_decision(self, chat_id: int, token: str, state: str) -> bool:
        return self._delete_session(chat_id, state, token)

    def reopen_interrupted_dedup_decision(self, chat_id: int, older_than: timedelta) -> bool:
        """Reopen a decision left in progress by a crash or restart."""
        cutoff = (datetime.now(timezone.utc) - older_than).isoformat()
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "UPDATE sessions SET state = ?, updated_at = ? WHERE chat_id = ? AND state = ? AND updated_at < ?",
                (DEDUP_PENDING, now, chat_id, DEDUP_BUSY, cutoff),
            )
            conn.commit()
            return cursor.rowcount == 1

    def save_failed_request(self, chat_id: int, username: str, message: str, analysis: Optional[dict], error: str):
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO failed_requests (chat_id, username, message, analysis_json, error, created_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    chat_id, username, message,
                    json.dumps(analysis, ensure_ascii=False) if analysis is not None else None,
                    error, now,
                ),
            )
            conn.commit()

    # ── Ticket tracking + ownership ───────────────────────────────────────
    def track_ticket(self, issue_key: str, chat_id: int, username: str, status: str = ""):
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO tracked_tickets
                (issue_key, chat_id, username, last_status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (issue_key, chat_id, username, status, now, now)
            )
            conn.commit()

    def get_ticket_owner(self, issue_key: str) -> Optional[str]:
        """
        Возвращает username создателя тикета (нормализованный, lowercase).
        None если тикет не отслеживается (создан не через этот бот или старый).
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT username FROM tracked_tickets WHERE issue_key = ?",
                (issue_key,)
            ).fetchone()
            if not row or not row["username"]:
                return None
            return row["username"].lstrip("@").lower()

    def get_user_ticket_keys(
        self,
        username: str,
        limit: int = 5,
    ) -> List[str]:
        """
        Возвращает последние тикеты, созданные конкретным пользователем.

        Сравнение без учёта регистра и начального @, как в get_ticket_owner.
        """
        normalized_username = (
            username or ""
        ).lstrip("@").lower()

        if not normalized_username:
            return []

        safe_limit = max(1, min(int(limit), 50))

        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT issue_key
                FROM tracked_tickets
                WHERE LOWER(LTRIM(username, '@')) = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (
                    normalized_username,
                    safe_limit,
                ),
            ).fetchall()

        return [
            row[0]
            for row in rows
            if row and row[0]
        ]

    def get_tracked_tickets(self) -> List[Dict[str, Any]]:
        """Open tickets, whose status the bot still polls."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM tracked_tickets WHERE closed_at IS NULL").fetchall()
            return [
                {
                    "issue_key": r["issue_key"],
                    "chat_id": r["chat_id"],
                    "username": r["username"],
                    "last_status": r["last_status"] or "",
                }
                for r in rows
            ]

    def update_ticket_status(self, issue_key: str, new_status: str):
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE tracked_tickets SET last_status=?, updated_at=? WHERE issue_key=?",
                (new_status, now, issue_key)
            )
            conn.commit()

    def close_ticket(self, issue_key: str, status: str):
        """Stop polling a finished ticket. Its owner, /list and the statistics still need the row."""
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE tracked_tickets SET last_status=?, updated_at=?, closed_at=? WHERE issue_key=?",
                (status, now, now, issue_key),
            )
            conn.execute("DELETE FROM sent_alerts WHERE issue_key = ?", (issue_key,))
            conn.commit()

    def untrack_ticket(self, issue_key: str):
        """Forget a ticket that no longer exists in Jira."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM tracked_tickets WHERE issue_key = ?", (issue_key,))
            conn.execute("DELETE FROM sent_alerts WHERE issue_key = ?", (issue_key,))
            conn.commit()

    # ── Admin chats ─────────────────────────────────────────────────────────
    def register_admin_chat(self, chat_id: int, username: str) -> None:
        """
        Сохраняет Telegram chat_id администратора.

        Запись создаётся или обновляется, когда администратор
        запускает бота через команду /start.
        """
        now = datetime.now(timezone.utc).isoformat()
        normalized_username = (username or "").lstrip("@").lower()

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO admin_chats (
                    chat_id,
                    username,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    username = excluded.username,
                    updated_at = excluded.updated_at
                """,
                (
                    chat_id,
                    normalized_username,
                    now,
                    now,
                ),
            )
            conn.commit()

    def get_registered_admin_chats(self) -> List[Dict[str, Any]]:
        """
        Возвращает сохранённые Telegram-чаты администраторов.
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT chat_id, username
                FROM admin_chats
                ORDER BY updated_at DESC
                """
            ).fetchall()

            return [
                {
                    "chat_id": row["chat_id"],
                    "username": row["username"],
                }
                for row in rows
            ]

    # ── SLA alerts ─────────────────────────────────────────────────────────
    def was_alert_sent(self, issue_key: str, alert_type: str) -> bool:
        """Проверяет был ли уже отправлен алерт данного типа для тикета."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT 1 FROM sent_alerts WHERE issue_key = ? AND alert_type = ?",
                (issue_key, alert_type)
            ).fetchone()
            return row is not None

    def mark_alert_sent(self, issue_key: str, alert_type: str):
        """Помечает что алерт отправлен, чтобы не повторять."""
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR IGNORE INTO sent_alerts (issue_key, alert_type, sent_at)
                VALUES (?, ?, ?)""",
                (issue_key, alert_type, now)
            )
            conn.commit()

    def clear_alert(self, issue_key: str, alert_type: str):
        """Сбрасывает отметку об алерте (если тикет сдвинулся — можно алертить заново)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "DELETE FROM sent_alerts WHERE issue_key = ? AND alert_type = ?",
                (issue_key, alert_type)
            )
            conn.commit()

    # ── Stats ──────────────────────────────────────────────────────────────
    def get_local_stats(self) -> Dict[str, Any]:
        """
        Возвращает локальную статистику за последние 30 дней.
        """
        now = datetime.now(timezone.utc)
    
        period_start = (
            now - timedelta(days=30)
        ).isoformat()
    
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
    
            total = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM tracked_tickets
                """
            ).fetchone()["cnt"]
    
            last_30_days = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM tracked_tickets
                WHERE created_at >= ?
                """,
                (period_start,),
            ).fetchone()["cnt"]
    
            top_users = conn.execute(
                """
                SELECT username, COUNT(*) AS cnt
                FROM tracked_tickets
                WHERE created_at >= ?
                  AND username IS NOT NULL
                  AND username != ''
                GROUP BY username
                ORDER BY cnt DESC
                LIMIT 5
                """,
                (period_start,),
            ).fetchall()
    
            failed = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM failed_requests
                """
            ).fetchone()["cnt"]
    
            failed_30_days = conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM failed_requests
                WHERE created_at >= ?
                """,
                (period_start,),
            ).fetchone()["cnt"]
    
        return {
            "total": total,
            "last_30_days": last_30_days,
            "top_users": [
                {
                    "username": row["username"],
                    "count": row["cnt"],
                }
                for row in top_users
            ],
            "failed": failed,
            "failed_30_days": failed_30_days,
        }


STATE_MANAGER = StateManager()
