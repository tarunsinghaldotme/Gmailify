"""Search Agent — finds, reads, and retrieves emails."""

from __future__ import annotations

import logging
from typing import Any

from gmail_agent.agents.base import BaseAgent
from gmail_agent.agents.context import ConversationContext

logger = logging.getLogger(__name__)

# ---------- Tool Schemas (Bedrock toolSpec format) ----------

SEARCH_TOOLS = [
    {
        "toolSpec": {
            "name": "search_emails",
            "description": "Search Gmail for emails matching a query. Returns a numbered list of results.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Gmail search query. Examples: "
                                "'from:john@example.com is:unread', "
                                "'subject:invoice after:2024/01/01', "
                                "'category:promotions newer_than:7d'"
                            ),
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Max emails to return (default 20, max 100)",
                            "minimum": 1,
                            "maximum": 100,
                        },
                    },
                    "required": ["query"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "read_email",
            "description": (
                "Fetch the full body of a specific email by its display index "
                "(e.g., 3 for #3 from search results) or by email ID."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_index": {
                            "type": "integer",
                            "description": "Display index number (e.g., 3 for #3)",
                        },
                        "email_id": {
                            "type": "string",
                            "description": "Gmail email ID (alternative to index)",
                        },
                    },
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "read_thread",
            "description": (
                "Fetch all messages in an email thread. Provide either an email "
                "index (to get the thread containing that email) or a thread ID."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_index": {
                            "type": "integer",
                            "description": "Display index of any email in the thread",
                        },
                        "thread_id": {
                            "type": "string",
                            "description": "Gmail thread ID",
                        },
                    },
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "list_labels",
            "description": "List all Gmail labels available in the user's account.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {},
                },
            },
        }
    },
]


# ---------- Search Agent ----------

class SearchAgent(BaseAgent):
    """Specialist agent for email search and retrieval."""

    def __init__(self, bedrock_client: Any, model_id: str, gmail_client: Any):
        from gmail_agent.agents.prompts import SEARCH_SYSTEM_PROMPT

        self.gmail = gmail_client
        handlers = {
            "search_emails": self._handle_search,
            "read_email": self._handle_read_email,
            "read_thread": self._handle_read_thread,
            "list_labels": self._handle_list_labels,
        }
        super().__init__(
            bedrock_client=bedrock_client,
            model_id=model_id,
            system_prompt=SEARCH_SYSTEM_PROMPT,
            tools=SEARCH_TOOLS,
            tool_handlers=handlers,
        )

    def _handle_search(self, input_dict: dict, context: ConversationContext) -> str:
        """Execute Gmail search and store results in context."""
        query = input_dict["query"]
        limit = input_dict.get("limit", 100)

        try:
            emails = self.gmail.fetch_emails(query=query, limit=limit)
        except Exception as e:
            logger.error("Gmail search failed: %s", e)
            return f"Search failed: {str(e)}"

        context.store_search_results(emails)

        if not emails:
            return f"No emails found matching query: {query}"

        lines = [f"Found {len(emails)} emails for query '{query}':\n"]
        for idx, em in enumerate(emails, 1):
            read_marker = "" if em.is_read else "[UNREAD] "
            attach_marker = " [ATTACHMENT]" if em.has_attachments else ""
            labels_str = ", ".join(em.labels[:3]) if em.labels else ""
            lines.append(
                f"#{idx}: {read_marker}{em.sender_name} <{em.sender_email}>\n"
                f"     Subject: {em.subject}\n"
                f"     Date: {em.date.strftime('%Y-%m-%d %H:%M')}\n"
                f"     Snippet: {em.snippet[:100]}{attach_marker}"
            )
            if labels_str:
                lines.append(f"     Labels: {labels_str}")
        return "\n".join(lines)

    def _handle_read_email(self, input_dict: dict, context: ConversationContext) -> str:
        """Fetch full email body by index or ID."""
        email = None
        if input_dict.get("email_index"):
            email = context.get_email_by_index(input_dict["email_index"])
        elif input_dict.get("email_id"):
            email = context.get_email_by_id(input_dict["email_id"])

        if not email:
            return (
                "Email not found. Make sure you search first, then reference "
                "by index (e.g., #3) or provide a valid email ID."
            )

        # Check cache first
        body = context.fetched_bodies.get(email.email_id)
        if not body:
            try:
                body = self.gmail.fetch_email_body(email.email_id, length=3000)
            except Exception as e:
                logger.error("Failed to fetch email body: %s", e)
                return f"Failed to fetch email body: {str(e)}"

            if body:
                context.fetched_bodies[email.email_id] = body

        if not body:
            body = email.snippet or "(No body content available)"

        return (
            f"Email from {email.sender_name} <{email.sender_email}>\n"
            f"Subject: {email.subject}\n"
            f"Date: {email.date.strftime('%Y-%m-%d %H:%M')}\n"
            f"Labels: {', '.join(email.labels)}\n"
            f"{'Read' if email.is_read else 'Unread'}"
            f"{' | Has attachments' if email.has_attachments else ''}\n"
            f"---\n{body}"
        )

    def _handle_read_thread(self, input_dict: dict, context: ConversationContext) -> str:
        """Fetch all messages in a thread."""
        thread_id = input_dict.get("thread_id")

        if not thread_id and input_dict.get("email_index"):
            email = context.get_email_by_index(input_dict["email_index"])
            if email:
                thread_id = email.thread_id

        if not thread_id:
            return "Could not determine thread. Specify an email index or thread ID."

        try:
            thread_emails = self.gmail.fetch_thread(thread_id, body_length=1000)
        except Exception as e:
            logger.error("Failed to fetch thread: %s", e)
            return f"Failed to fetch thread: {str(e)}"

        if not thread_emails:
            return "No messages found in this thread."

        # Cache fetched bodies
        for em in thread_emails:
            if em.body_preview and em.email_id not in context.fetched_bodies:
                context.fetched_bodies[em.email_id] = em.body_preview

        lines = [f"Thread with {len(thread_emails)} messages:\n"]
        for i, em in enumerate(thread_emails, 1):
            body = context.fetched_bodies.get(em.email_id, em.snippet or "")
            lines.append(
                f"--- Message {i} ---\n"
                f"From: {em.sender_name} <{em.sender_email}>\n"
                f"Date: {em.date.strftime('%Y-%m-%d %H:%M')}\n"
                f"{'[UNREAD]' if not em.is_read else ''}\n"
                f"{body[:1000]}\n"
            )
        return "\n".join(lines)

    def _handle_list_labels(self, input_dict: dict, context: ConversationContext) -> str:
        """List all Gmail labels."""
        try:
            labels = self.gmail.get_all_labels()
        except Exception as e:
            logger.error("Failed to fetch labels: %s", e)
            return f"Failed to list labels: {str(e)}"

        context.labels = labels

        if not labels:
            return "No labels found."

        lines = [f"Found {len(labels)} labels:\n"]
        # Group system vs user labels
        system_labels = []
        user_labels = []
        for name in sorted(labels.keys()):
            if name.isupper() or name.startswith("CATEGORY_"):
                system_labels.append(name)
            else:
                user_labels.append(name)

        if user_labels:
            lines.append("User labels:")
            for name in user_labels:
                lines.append(f"  - {name}")

        if system_labels:
            lines.append("\nSystem labels:")
            for name in system_labels:
                lines.append(f"  - {name}")

        return "\n".join(lines)
