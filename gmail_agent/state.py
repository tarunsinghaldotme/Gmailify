"""SQLite state manager for Gmail AI Agent."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from gmail_agent.models import ActionRecord, ActionType, EmailClassification, SenderType

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path.home() / ".gmail-agent" / "agent.db"


class StateManager:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = str(db_path or DEFAULT_DB_PATH)
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        """Create all tables and indexes if they don't exist."""
        with self._get_conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS processed_emails (
                    email_id        TEXT PRIMARY KEY,
                    sender          TEXT,
                    category        TEXT,
                    importance      INTEGER,
                    junk_score      REAL,
                    action_required BOOLEAN,
                    is_subscription BOOLEAN,
                    expired         BOOLEAN,
                    sender_type     TEXT,
                    reasoning       TEXT,
                    processed_at    DATETIME DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS sender_stats (
                    sender_email    TEXT PRIMARY KEY,
                    sender_name     TEXT,
                    total_emails    INTEGER DEFAULT 0,
                    emails_opened   INTEGER DEFAULT 0,
                    emails_replied  INTEGER DEFAULT 0,
                    last_seen       DATETIME,
                    is_vip          BOOLEAN DEFAULT FALSE,
                    updated_at      DATETIME DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS action_log (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id          TEXT NOT NULL,
                    email_id        TEXT NOT NULL,
                    action_type     TEXT NOT NULL,
                    action_detail   TEXT,
                    undone          BOOLEAN DEFAULT FALSE,
                    executed_at     DATETIME DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS runs (
                    run_id          TEXT PRIMARY KEY,
                    started_at      DATETIME,
                    completed_at    DATETIME,
                    emails_scanned  INTEGER,
                    actions_taken   INTEGER,
                    model_used      TEXT,
                    cost_estimate   REAL
                );

                CREATE INDEX IF NOT EXISTS idx_processed_sender
                    ON processed_emails(sender);
                CREATE INDEX IF NOT EXISTS idx_action_log_run
                    ON action_log(run_id);
                CREATE INDEX IF NOT EXISTS idx_processed_date
                    ON processed_emails(processed_at);
            """)

    # --- Processed Emails ---

    def is_processed(self, email_id: str) -> bool:
        """Check if email was already classified in a previous run."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM processed_emails WHERE email_id = ?",
                (email_id,),
            ).fetchone()
            return row is not None

    def save_classifications(self, classifications: list[EmailClassification]) -> None:
        """Bulk insert/replace classification results."""
        with self._get_conn() as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO processed_emails
                   (email_id, sender, category, importance, junk_score,
                    action_required, is_subscription, expired, sender_type, reasoning)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        c.email_id, "", c.category, c.importance, c.junk_score,
                        c.action_required, c.is_subscription, c.expired,
                        c.sender_type.value, c.reasoning,
                    )
                    for c in classifications
                ],
            )

    # --- Sender Stats ---

    def get_sender_stats(self, sender_email: str) -> Optional[dict]:
        """Get stats for a specific sender."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM sender_stats WHERE sender_email = ?",
                (sender_email,),
            ).fetchone()
            return dict(row) if row else None

    def get_all_sender_stats(self) -> dict[str, dict]:
        """Get all sender stats as a dict keyed by sender_email."""
        with self._get_conn() as conn:
            rows = conn.execute("SELECT * FROM sender_stats").fetchall()
            return {row["sender_email"]: dict(row) for row in rows}

    def upsert_sender_stats(
        self,
        sender_email: str,
        sender_name: str,
        total_emails: int,
        emails_opened: int,
        last_seen: str,
        is_vip: bool = False,
    ) -> None:
        """Insert or update sender stats."""
        with self._get_conn() as conn:
            conn.execute(
                """INSERT INTO sender_stats
                   (sender_email, sender_name, total_emails, emails_opened,
                    last_seen, is_vip, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                   ON CONFLICT(sender_email) DO UPDATE SET
                       sender_name = excluded.sender_name,
                       total_emails = sender_stats.total_emails + excluded.total_emails,
                       emails_opened = sender_stats.emails_opened + excluded.emails_opened,
                       last_seen = MAX(sender_stats.last_seen, excluded.last_seen),
                       is_vip = excluded.is_vip,
                       updated_at = CURRENT_TIMESTAMP""",
                (sender_email, sender_name, total_emails, emails_opened, last_seen, is_vip),
            )

    # --- Action Log ---

    def log_action(self, record: ActionRecord) -> None:
        """Log an executed action."""
        with self._get_conn() as conn:
            conn.execute(
                """INSERT INTO action_log
                   (run_id, email_id, action_type, action_detail, executed_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    record.run_id, record.email_id,
                    record.action_type.value, record.action_detail,
                    record.executed_at.isoformat(),
                ),
            )

    def get_run_actions(self, run_id: str) -> list[ActionRecord]:
        """Get all actions for a specific run."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM action_log WHERE run_id = ? ORDER BY executed_at",
                (run_id,),
            ).fetchall()
            return [
                ActionRecord(
                    run_id=row["run_id"],
                    email_id=row["email_id"],
                    action_type=ActionType(row["action_type"]),
                    action_detail=row["action_detail"],
                    executed_at=datetime.fromisoformat(row["executed_at"]),
                )
                for row in rows
            ]

    def mark_action_undone(self, run_id: str, email_id: str) -> None:
        """Mark a specific action as undone."""
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE action_log SET undone = TRUE WHERE run_id = ? AND email_id = ?",
                (run_id, email_id),
            )

    def mark_run_undone(self, run_id: str) -> None:
        """Mark all actions for a run as undone."""
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE action_log SET undone = TRUE WHERE run_id = ?",
                (run_id,),
            )

    # --- Runs ---

    def start_run(self, run_id: str, model: str) -> None:
        """Record the start of a scan run."""
        with self._get_conn() as conn:
            conn.execute(
                "INSERT INTO runs (run_id, started_at, model_used) VALUES (?, ?, ?)",
                (run_id, datetime.now().isoformat(), model),
            )

    def complete_run(
        self,
        run_id: str,
        emails_scanned: int,
        actions_taken: int,
        cost: float,
    ) -> None:
        """Mark a run as complete."""
        with self._get_conn() as conn:
            conn.execute(
                """UPDATE runs SET
                       completed_at = ?,
                       emails_scanned = ?,
                       actions_taken = ?,
                       cost_estimate = ?
                   WHERE run_id = ?""",
                (datetime.now().isoformat(), emails_scanned, actions_taken, cost, run_id),
            )

    def get_recent_runs(self, limit: int = 20) -> list[dict]:
        """Get recent scan runs."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    # --- Cleanup ---

    def purge_old_data(self, days: int = 90) -> int:
        """Delete processed_emails older than N days. Returns count deleted."""
        with self._get_conn() as conn:
            cursor = conn.execute(
                """DELETE FROM processed_emails
                   WHERE processed_at < datetime('now', ? || ' days')""",
                (f"-{days}",),
            )
            return cursor.rowcount
