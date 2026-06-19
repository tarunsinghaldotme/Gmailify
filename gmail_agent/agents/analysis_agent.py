"""Analysis Agent — summarizes, categorizes, and analyzes emails."""

from __future__ import annotations

import logging
from typing import Any

from gmail_agent.agents.base import BaseAgent
from gmail_agent.agents.context import ConversationContext

logger = logging.getLogger(__name__)

# ---------- Tool Schemas ----------

ANALYSIS_TOOLS = [
    {
        "toolSpec": {
            "name": "summarize_email",
            "description": (
                "Summarize a single email. Fetches the body if not already "
                "available. Provide the display index (e.g., 3 for #3)."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_index": {
                            "type": "integer",
                            "description": "Display index of the email to summarize",
                        },
                        "detail_level": {
                            "type": "string",
                            "enum": ["brief", "detailed"],
                            "description": "Level of detail (default: brief)",
                        },
                    },
                    "required": ["email_index"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "summarize_thread",
            "description": (
                "Summarize an email thread, showing conversation progression. "
                "Fetches all messages in the thread."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_index": {
                            "type": "integer",
                            "description": "Display index of any email in the thread",
                        },
                    },
                    "required": ["email_index"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "categorize_results",
            "description": (
                "Categorize and group the current search results by sender, "
                "topic, type, or date."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "group_by": {
                            "type": "string",
                            "enum": ["sender", "topic", "type", "date"],
                            "description": "How to group the results",
                        },
                    },
                    "required": ["group_by"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "get_email_content",
            "description": (
                "Retrieve the body/content of an email for analysis. "
                "Auto-fetches if not cached."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_index": {
                            "type": "integer",
                            "description": "Display index of the email",
                        },
                    },
                    "required": ["email_index"],
                },
            },
        }
    },
]


# ---------- Analysis Agent ----------

class AnalysisAgent(BaseAgent):
    """Specialist agent for email summarization and analysis."""

    def __init__(self, bedrock_client: Any, model_id: str, gmail_client: Any):
        from gmail_agent.agents.prompts import ANALYSIS_SYSTEM_PROMPT

        self.gmail = gmail_client
        handlers = {
            "summarize_email": self._handle_summarize_email,
            "summarize_thread": self._handle_summarize_thread,
            "categorize_results": self._handle_categorize,
            "get_email_content": self._handle_get_content,
        }
        super().__init__(
            bedrock_client=bedrock_client,
            model_id=model_id,
            system_prompt=ANALYSIS_SYSTEM_PROMPT,
            tools=ANALYSIS_TOOLS,
            tool_handlers=handlers,
        )

    def _fetch_body_if_needed(
        self, email_id: str, context: ConversationContext
    ) -> str:
        """Fetch email body from cache or Gmail API."""
        body = context.fetched_bodies.get(email_id)
        if not body:
            try:
                body = self.gmail.fetch_email_body(email_id, length=3000)
                if body:
                    context.fetched_bodies[email_id] = body
            except Exception as e:
                logger.warning("Failed to fetch body for %s: %s", email_id, e)
        return body or ""

    def _handle_summarize_email(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Provide email content for the LLM to summarize."""
        idx = input_dict["email_index"]
        email = context.get_email_by_index(idx)
        if not email:
            return f"Email #{idx} not found in current results."

        body = self._fetch_body_if_needed(email.email_id, context)
        if not body:
            body = email.snippet or "(No content available)"

        detail = input_dict.get("detail_level", "brief")
        return (
            f"Email #{idx} content for {detail} summarization:\n"
            f"From: {email.sender_name} <{email.sender_email}>\n"
            f"Subject: {email.subject}\n"
            f"Date: {email.date.strftime('%Y-%m-%d %H:%M')}\n"
            f"Labels: {', '.join(email.labels)}\n"
            f"---\n{body}"
        )

    def _handle_summarize_thread(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Fetch and return all thread messages for summarization."""
        idx = input_dict["email_index"]
        email = context.get_email_by_index(idx)
        if not email:
            return f"Email #{idx} not found."

        try:
            thread_emails = self.gmail.fetch_thread(
                email.thread_id, body_length=1000
            )
        except Exception as e:
            logger.error("Failed to fetch thread: %s", e)
            return f"Failed to fetch thread: {str(e)}"

        if not thread_emails:
            return "No messages found in this thread."

        lines = [
            f"Thread '{email.subject}' ({len(thread_emails)} messages):\n"
        ]
        for i, em in enumerate(thread_emails, 1):
            body = em.body_preview or ""
            if not body:
                body = self._fetch_body_if_needed(em.email_id, context)
            if not body:
                body = em.snippet or "(No content)"

            lines.append(
                f"[Message {i}] From: {em.sender_name} "
                f"({em.date.strftime('%m/%d %H:%M')}):\n"
                f"{body[:1000]}\n"
            )
        return "\n".join(lines)

    def _handle_categorize(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Group current search results for analysis."""
        group_by = input_dict["group_by"]
        if not context.search_results:
            return "No search results to categorize. Please search first."

        groups: dict[str, list[str]] = {}
        for idx, em in context.search_results.items():
            if group_by == "sender":
                key = f"{em.sender_name} <{em.sender_email}>"
            elif group_by == "date":
                key = em.date.strftime("%Y-%m-%d")
            elif group_by == "type":
                # Classify by labels
                if "UNREAD" not in em.labels:
                    status = "Read"
                else:
                    status = "Unread"
                has_attach = " (with attachments)" if em.has_attachments else ""
                key = f"{status}{has_attach}"
            else:
                # For "topic", we provide raw data for the LLM to group
                key = "all"

            groups.setdefault(key, []).append(
                f"#{idx}: {em.subject[:60]}"
            )

        lines = [f"Results grouped by {group_by}:\n"]
        for key, items in sorted(groups.items(), key=lambda x: -len(x[1])):
            lines.append(f"\n{key} ({len(items)} emails):")
            for item in items:
                lines.append(f"  {item}")
        return "\n".join(lines)

    def _handle_get_content(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Retrieve email body from context or fetch it."""
        idx = input_dict["email_index"]
        email = context.get_email_by_index(idx)
        if not email:
            return f"Email #{idx} not found."

        body = self._fetch_body_if_needed(email.email_id, context)
        if not body:
            body = email.snippet or "(No content available)"

        return (
            f"From: {email.sender_name} <{email.sender_email}>\n"
            f"Subject: {email.subject}\n"
            f"Date: {email.date.strftime('%Y-%m-%d')}\n"
            f"---\n{body}"
        )
