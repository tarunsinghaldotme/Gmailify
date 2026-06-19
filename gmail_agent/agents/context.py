"""Shared conversation context across all agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from gmail_agent.models import EmailMetadata


@dataclass
class EmailDraft:
    """Stored email draft for review/edit/send workflow."""

    to: str
    subject: str
    body: str  # Original body (may contain markdown)
    cc: str | None = None
    bcc: str | None = None
    reply_to_index: int | None = None


@dataclass
class ConversationContext:
    """Shared mutable state across all agents within a conversation session."""

    # Last search results, keyed by 1-based display index
    search_results: dict[int, EmailMetadata] = field(default_factory=dict)

    # Raw list from most recent search (preserves order)
    last_search_list: list[EmailMetadata] = field(default_factory=list)

    # Email bodies fetched during session, keyed by email_id
    fetched_bodies: dict[str, str] = field(default_factory=dict)

    # Summaries generated during session, keyed by email_id or thread_id
    summaries: dict[str, str] = field(default_factory=dict)

    # Pending actions awaiting user confirmation
    pending_actions: list[dict] = field(default_factory=list)

    # Labels cache (refreshed once per session)
    labels: dict[str, str] = field(default_factory=dict)

    # VIP contacts from rules
    vip_contacts: list[str] = field(default_factory=list)

    # Current session ID for action logging
    session_id: str = ""

    # Conversation history (for orchestrator context)
    conversation_history: list[dict] = field(default_factory=list)

    # Current email draft (for draft → review → send workflow)
    email_draft: Optional[EmailDraft] = None

    def get_email_by_index(self, index: int) -> Optional[EmailMetadata]:
        """Resolve '#3' style references to actual emails."""
        return self.search_results.get(index)

    def get_email_by_id(self, email_id: str) -> Optional[EmailMetadata]:
        """Look up email by Gmail message ID."""
        for em in self.search_results.values():
            if em.email_id == email_id:
                return em
        return None

    def store_search_results(self, emails: list[EmailMetadata]) -> None:
        """Store emails with 1-based display indices."""
        self.last_search_list = emails
        self.search_results = {i + 1: em for i, em in enumerate(emails)}

    def clear_search(self) -> None:
        """Clear search results."""
        self.search_results.clear()
        self.last_search_list.clear()

    def get_context_summary(self) -> str:
        """Build a compact text summary for the orchestrator."""
        parts = []
        if self.search_results:
            parts.append(f"Last search returned {len(self.search_results)} emails:")
            for idx, em in list(self.search_results.items())[:5]:
                read = "" if em.is_read else "[UNREAD] "
                parts.append(f"  #{idx}: {read}{em.sender_name} - {em.subject[:50]}")
            if len(self.search_results) > 5:
                parts.append(f"  ... and {len(self.search_results) - 5} more")
        else:
            parts.append("No previous search results.")

        if self.summaries:
            parts.append(f"Summaries available for {len(self.summaries)} items.")
        if self.pending_actions:
            parts.append(f"Pending actions: {len(self.pending_actions)} awaiting confirmation.")

        # Last few conversation turns (enough for the orchestrator to
        # understand what was discussed and generate context-aware instructions)
        recent = self.conversation_history[-6:]
        if recent:
            parts.append("\nRecent conversation:")
            for msg in recent:
                role = msg.get("role", "?")
                text = msg.get("text", "")
                # Keep user messages longer (they contain important details),
                # truncate assistant responses more aggressively
                if role == "assistant" and len(text) > 300:
                    text = text[:300] + "..."
                elif role == "user" and len(text) > 200:
                    text = text[:200] + "..."
                parts.append(f"  {role}: {text}")

        return "\n".join(parts)
