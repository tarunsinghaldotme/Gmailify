"""Sender reputation tracking and analysis."""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timezone

from gmail_agent.models import EmailMetadata
from gmail_agent.state import StateManager

logger = logging.getLogger(__name__)


class SenderAnalyzer:
    def __init__(self, state: StateManager):
        self.state = state

    def update_sender_stats(self, emails: list[EmailMetadata]) -> None:
        """Update sender_stats table based on fetched emails.

        For each unique sender:
        - Count total emails and read emails
        - Track most recent date (last_seen)
        - Update sender name to the most recent value
        """
        sender_data: dict[str, dict] = defaultdict(lambda: {
            "name": "",
            "total": 0,
            "opened": 0,
            "last_seen": "",
        })

        for email in emails:
            data = sender_data[email.sender_email]
            data["total"] += 1
            if email.is_read:
                data["opened"] += 1
            date_str = email.date.isoformat()
            if not data["last_seen"] or date_str > data["last_seen"]:
                data["last_seen"] = date_str
                data["name"] = email.sender_name

        for sender_email, data in sender_data.items():
            self.state.upsert_sender_stats(
                sender_email=sender_email,
                sender_name=data["name"],
                total_emails=data["total"],
                emails_opened=data["opened"],
                last_seen=data["last_seen"],
            )

    def get_sender_stats(self) -> dict[str, dict]:
        """Return all sender statistics with computed open_rate and days_since_last_open."""
        all_stats = self.state.get_all_sender_stats()
        now = datetime.now(timezone.utc)

        for sender_email, stats in all_stats.items():
            total = stats.get("total_emails", 0)
            opened = stats.get("emails_opened", 0)
            stats["open_rate"] = opened / total if total > 0 else 0.0

            last_seen = stats.get("last_seen")
            if last_seen:
                try:
                    last_seen_dt = datetime.fromisoformat(last_seen)
                    if last_seen_dt.tzinfo is None:
                        last_seen_dt = last_seen_dt.replace(tzinfo=timezone.utc)
                    stats["days_since_last_open"] = (now - last_seen_dt).days
                except (ValueError, TypeError):
                    stats["days_since_last_open"] = 999
            else:
                stats["days_since_last_open"] = 999

        return all_stats

    def get_inactive_senders(
        self, min_emails: int = 10, inactive_days: int = 90
    ) -> list[dict]:
        """Return senders with 0% open rate over inactive_days and at least min_emails."""
        all_stats = self.get_sender_stats()
        inactive = []

        for sender_email, stats in all_stats.items():
            total = stats.get("total_emails", 0)
            open_rate = stats.get("open_rate", 0.0)
            days = stats.get("days_since_last_open", 0)

            if total >= min_emails and open_rate == 0.0 and days >= inactive_days:
                inactive.append({
                    "sender_email": sender_email,
                    "sender_name": stats.get("sender_name", sender_email),
                    "total_emails": total,
                    "open_rate": open_rate,
                    "days_since_last_open": days,
                })

        return inactive
