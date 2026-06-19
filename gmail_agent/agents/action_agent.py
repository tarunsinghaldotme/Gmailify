"""Action Agent — executes email modifications with safety gates."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from gmail_agent.agents.base import BaseAgent, CONFIRMATION_SENTINEL
from gmail_agent.agents.context import ConversationContext, EmailDraft
from gmail_agent.models import ActionRecord, ActionType

logger = logging.getLogger(__name__)

# ---------- Tool Schemas ----------

ACTION_TOOLS = [
    {
        "toolSpec": {
            "name": "search_emails",
            "description": (
                "Search Gmail for emails matching a query. Use this FIRST when "
                "you need to find emails before acting on them. Returns a numbered "
                "list of results that can be referenced by index in other tools."
            ),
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
                                "'category:promotions newer_than:7d', "
                                "'from:(.amazon.com OR .flipkart.com)'"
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
            "name": "delete_emails",
            "description": (
                "Move emails to trash (recoverable). REQUIRES prior call to "
                "request_confirmation. Provide display indices from search results."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_indices": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Display indices of emails to delete (e.g., [1, 3, 5])",
                        },
                    },
                    "required": ["email_indices"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "archive_emails",
            "description": (
                "Archive emails (remove from inbox but keep in All Mail). "
                "Requires confirmation for more than 10 emails."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_indices": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Display indices of emails to archive",
                        },
                    },
                    "required": ["email_indices"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "label_emails",
            "description": "Add a label to emails. Creates the label if it doesn't exist.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_indices": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Display indices of emails to label",
                        },
                        "label_name": {
                            "type": "string",
                            "description": "Label to apply (will be created if it doesn't exist)",
                        },
                    },
                    "required": ["email_indices", "label_name"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "star_emails",
            "description": "Star or unstar emails.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_indices": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Display indices of emails",
                        },
                        "unstar": {
                            "type": "boolean",
                            "description": "If true, remove star instead of adding",
                        },
                    },
                    "required": ["email_indices"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "mark_read",
            "description": "Mark emails as read or unread.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_indices": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Display indices of emails",
                        },
                        "unread": {
                            "type": "boolean",
                            "description": "If true, mark as unread instead of read",
                        },
                    },
                    "required": ["email_indices"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "unsubscribe",
            "description": (
                "Unsubscribe from a sender's mailing list using RFC 8058 one-click "
                "or URL method. REQUIRES prior call to request_confirmation."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_indices": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Display indices of emails to unsubscribe from",
                        },
                    },
                    "required": ["email_indices"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "request_confirmation",
            "description": (
                "Request user confirmation before a destructive action. "
                "MUST be called before delete_emails or unsubscribe. "
                "The system will pause and show the user what will happen."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "action_description": {
                            "type": "string",
                            "description": "Human-readable description of what will happen",
                        },
                        "action_type": {
                            "type": "string",
                            "enum": ["delete", "archive", "unsubscribe", "bulk_modify"],
                            "description": "Type of action requiring confirmation",
                        },
                        "affected_emails": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "index": {"type": "integer"},
                                    "subject": {"type": "string"},
                                    "sender": {"type": "string"},
                                },
                            },
                            "description": "List of affected emails for user review",
                        },
                    },
                    "required": [
                        "action_description",
                        "action_type",
                        "affected_emails",
                    ],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "move_emails",
            "description": "Move emails to a specific label/folder (removes from inbox).",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "email_indices": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Display indices of emails to move",
                        },
                        "destination": {
                            "type": "string",
                            "description": "Destination label/folder name (e.g., 'Work', 'Finance')",
                        },
                    },
                    "required": ["email_indices", "destination"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "create_filter",
            "description": (
                "Create a Gmail filter/rule to automatically process future emails. "
                "REQUIRES at least one criterion (from_addr/subject/query) AND at least one "
                "action (label_name is most common, or archive/mark_read/star/trash). "
                "Use OR syntax in from_addr for multiple senders: 'domain1.com OR domain2.com'. "
                "Create ONE filter with OR criteria instead of many separate filters."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "from_addr": {
                            "type": "string",
                            "description": (
                                "Filter emails from this sender/domain. "
                                "Use OR for multiple: 'amazon.com OR flipkart.com OR ebay.com'"
                            ),
                        },
                        "to_addr": {
                            "type": "string",
                            "description": "Filter emails sent to this address",
                        },
                        "subject": {
                            "type": "string",
                            "description": "Filter emails with this subject text",
                        },
                        "query": {
                            "type": "string",
                            "description": "Advanced Gmail query for filter criteria",
                        },
                        "has_attachment": {
                            "type": "boolean",
                            "description": "Filter emails that have attachments",
                        },
                        "label_name": {
                            "type": "string",
                            "description": (
                                "REQUIRED for labeling: Apply this label to matching emails. "
                                "Example: 'AI/Finance', 'AI/Work'. At least one action "
                                "(label_name, archive, mark_read, star, trash) must be set."
                            ),
                        },
                        "archive": {
                            "type": "boolean",
                            "description": "Skip inbox (archive) for matching emails",
                        },
                        "mark_read": {
                            "type": "boolean",
                            "description": "Mark matching emails as read",
                        },
                        "star": {
                            "type": "boolean",
                            "description": "Star matching emails",
                        },
                        "trash": {
                            "type": "boolean",
                            "description": "Move matching emails to trash",
                        },
                        "never_spam": {
                            "type": "boolean",
                            "description": "Never send matching emails to spam",
                        },
                        "important": {
                            "type": "boolean",
                            "description": "Mark matching emails as important",
                        },
                        "category": {
                            "type": "string",
                            "enum": ["primary", "social", "promotions", "updates", "forums"],
                            "description": "Categorize matching emails",
                        },
                    },
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "list_filters",
            "description": "List all existing Gmail filters/rules.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {},
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "delete_filter",
            "description": "Delete a Gmail filter/rule by its ID.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "filter_id": {
                            "type": "string",
                            "description": "The filter ID to delete (from list_filters)",
                        },
                    },
                    "required": ["filter_id"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "draft_email",
            "description": (
                "Draft an email for the user to review before sending. ALWAYS use "
                "this instead of send_email when the user asks to 'draft', 'compose', "
                "'write', or 'prepare' an email. The draft is stored and shown to the "
                "user. They can request edits, then say 'send it' to dispatch. "
                "Call this again to update the draft with changes."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "to": {
                            "type": "string",
                            "description": "Recipient email address(es), comma-separated",
                        },
                        "subject": {
                            "type": "string",
                            "description": "Email subject line",
                        },
                        "body": {
                            "type": "string",
                            "description": (
                                "Email body as CLEAN PROFESSIONAL TEXT. "
                                "Write naturally like a real email — do NOT use markdown. "
                                "No ** for bold, no # for headings, no * for bullet points. "
                                "Use plain line breaks for paragraphs. "
                                "For lists, use simple dashes or numbers: '- item' or '1. item'."
                            ),
                        },
                        "cc": {
                            "type": "string",
                            "description": "CC recipients (comma-separated, optional)",
                        },
                        "bcc": {
                            "type": "string",
                            "description": "BCC recipients (comma-separated, optional)",
                        },
                        "reply_to_index": {
                            "type": "integer",
                            "description": "If replying, the display index of the original email",
                        },
                    },
                    "required": ["to", "subject", "body"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "send_draft",
            "description": (
                "Send the previously drafted email. Only works after draft_email "
                "has been called. Use when the user says 'send it', 'looks good, send', "
                "'go ahead and send', etc."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {},
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "send_email",
            "description": (
                "Send an email directly WITHOUT preview. Use ONLY for quick replies "
                "or when the user explicitly says to send immediately. For new emails, "
                "prefer draft_email first so the user can review."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "to": {
                            "type": "string",
                            "description": "Recipient email address",
                        },
                        "subject": {
                            "type": "string",
                            "description": "Email subject line",
                        },
                        "body": {
                            "type": "string",
                            "description": (
                                "Email body as CLEAN PROFESSIONAL TEXT. "
                                "No markdown formatting (no **, no #, no *). "
                                "Write naturally like a real email."
                            ),
                        },
                        "cc": {
                            "type": "string",
                            "description": "CC recipients (comma-separated, optional)",
                        },
                        "bcc": {
                            "type": "string",
                            "description": "BCC recipients (comma-separated, optional)",
                        },
                        "reply_to_index": {
                            "type": "integer",
                            "description": "If replying, the display index of the email to reply to",
                        },
                    },
                    "required": ["to", "subject", "body"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "set_vacation_reply",
            "description": "Enable or disable vacation/out-of-office auto-reply.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "enable": {
                            "type": "boolean",
                            "description": "True to enable, false to disable",
                        },
                        "subject": {
                            "type": "string",
                            "description": "Auto-reply subject line",
                        },
                        "body": {
                            "type": "string",
                            "description": "Auto-reply message body",
                        },
                        "contacts_only": {
                            "type": "boolean",
                            "description": "Only send auto-reply to contacts",
                        },
                    },
                    "required": ["enable"],
                },
            },
        }
    },
    # ---------- Bulk Tools (loop until done) ----------
    {
        "toolSpec": {
            "name": "bulk_delete",
            "description": (
                "DELETE ALL emails matching a Gmail query. Handles hundreds/thousands "
                "of emails in one call. Self-confirming: automatically counts matches "
                "and asks user for confirmation before deleting. Do NOT call "
                "request_confirmation before this tool — it handles confirmation itself. "
                "Use for: 'delete all from X', 'clean up all newsletters older than 30d'."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Gmail search query for emails to delete. "
                                "Example: 'from:(amazon.com OR flipkart.com) older_than:30d'"
                            ),
                        },
                    },
                    "required": ["query"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "bulk_archive",
            "description": (
                "ARCHIVE ALL emails matching a Gmail query. Executes immediately "
                "(non-destructive, no confirmation needed). Loops internally until "
                "every matching email is archived (removed from inbox). "
                "Handles hundreds/thousands of emails in one call."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Gmail search query for emails to archive",
                        },
                    },
                    "required": ["query"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "bulk_label",
            "description": (
                "Apply a label to ALL emails matching a Gmail query. Executes immediately "
                "(non-destructive, no confirmation needed). Loops internally until every "
                "matching email is labeled. Use for 'label all Amazon emails as Shopping'. "
                "Handles hundreds/thousands of emails in one call."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Gmail search query for emails to label",
                        },
                        "label_name": {
                            "type": "string",
                            "description": "Label to apply (e.g., 'AI/Finance', 'Work')",
                        },
                    },
                    "required": ["query", "label_name"],
                },
            },
        }
    },
    {
        "toolSpec": {
            "name": "bulk_move",
            "description": (
                "MOVE ALL emails matching a Gmail query to a label/folder. Executes "
                "immediately (non-destructive, no confirmation needed). Loops internally "
                "until every matching email is moved (adds label + removes from inbox). "
                "Use for 'move all bank emails to Finance'. Handles hundreds/thousands."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Gmail search query. Use OR for multiple senders: "
                                "'from:(bank.in OR icicibank.com OR axisbank.com)'"
                            ),
                        },
                        "destination": {
                            "type": "string",
                            "description": "Destination label/folder (e.g., 'AI/Finance')",
                        },
                    },
                    "required": ["query", "destination"],
                },
            },
        }
    },
]


# ---------- Action Agent ----------


class ActionAgent(BaseAgent):
    """Specialist agent for email modifications with safety gates."""

    def __init__(
        self,
        bedrock_client: Any,
        model_id: str,
        gmail_client: Any,
        rules_engine: Any,
        state_manager: Any,
        unsub_handler: Any,
    ):
        from gmail_agent.agents.prompts import ACTION_SYSTEM_PROMPT

        self.gmail = gmail_client
        self.rules_engine = rules_engine
        self.state = state_manager
        self.unsub = unsub_handler

        # Format VIP contacts into the system prompt
        vip_list = rules_engine.get_vip_contacts()
        vip_str = (
            "\n".join(f"  - {v}" for v in vip_list)
            if vip_list
            else "  (none configured)"
        )
        system_prompt = ACTION_SYSTEM_PROMPT.format(vip_contacts=vip_str)

        handlers = {
            "search_emails": self._handle_search,
            "delete_emails": self._handle_delete,
            "archive_emails": self._handle_archive,
            "label_emails": self._handle_label,
            "star_emails": self._handle_star,
            "mark_read": self._handle_mark_read,
            "unsubscribe": self._handle_unsubscribe,
            "request_confirmation": self._handle_request_confirmation,
            "move_emails": self._handle_move,
            "create_filter": self._handle_create_filter,
            "list_filters": self._handle_list_filters,
            "delete_filter": self._handle_delete_filter,
            "draft_email": self._handle_draft_email,
            "send_draft": self._handle_send_draft,
            "send_email": self._handle_send_email,
            "set_vacation_reply": self._handle_vacation,
            "bulk_delete": self._handle_bulk_delete,
            "bulk_archive": self._handle_bulk_archive,
            "bulk_label": self._handle_bulk_label,
            "bulk_move": self._handle_bulk_move,
        }
        super().__init__(
            bedrock_client=bedrock_client,
            model_id=model_id,
            system_prompt=system_prompt,
            tools=ACTION_TOOLS,
            tool_handlers=handlers,
        )

    # ---------- Search (self-serve) ----------

    def _handle_search(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Search Gmail and store results in context so other tools can act on them."""
        query = input_dict["query"]
        limit = input_dict.get("limit", 100)

        try:
            emails = self.gmail.fetch_emails(query=query, limit=limit)
        except Exception as e:
            logger.error("Search failed: %s", e)
            return f"Search failed: {str(e)}"

        context.store_search_results(emails)

        if not emails:
            return f"No emails found matching query: {query}"

        lines = [f"Found {len(emails)} emails for query '{query}':\n"]
        for idx, em in enumerate(emails, 1):
            read_marker = "" if em.is_read else "[UNREAD] "
            lines.append(
                f"#{idx}: {read_marker}{em.sender_name} <{em.sender_email}>\n"
                f"     Subject: {em.subject}\n"
                f"     Date: {em.date.strftime('%Y-%m-%d %H:%M')}\n"
                f"     Snippet: {em.snippet[:100]}"
            )
        return "\n".join(lines)

    # ---------- Helpers ----------

    def _resolve_emails(self, indices: list[int], context: ConversationContext):
        """Resolve display indices to EmailMetadata objects."""
        emails = []
        missing = []
        for idx in indices:
            em = context.get_email_by_index(idx)
            if em:
                emails.append(em)
            else:
                missing.append(idx)
        return emails, missing

    def _check_vip(self, emails) -> list:
        """Return list of VIP emails that should be protected."""
        return [em for em in emails if self.rules_engine.is_vip(em.sender_email)]

    def _log_actions(
        self,
        emails,
        action_type: ActionType,
        context: ConversationContext,
        detail: str | None = None,
    ):
        """Log actions to state manager."""
        now = datetime.now(timezone.utc)
        for em in emails:
            try:
                self.state.log_action(
                    ActionRecord(
                        run_id=context.session_id,
                        email_id=em.email_id,
                        action_type=action_type,
                        action_detail=detail,
                        executed_at=now,
                    )
                )
            except Exception as e:
                logger.warning(
                    "Failed to log action for %s: %s", em.email_id, e
                )

    # ---------- Tool Handlers ----------

    def _handle_request_confirmation(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Store pending action and return confirmation sentinel."""
        context.pending_actions.append(
            {
                "action_description": input_dict["action_description"],
                "action_type": input_dict["action_type"],
                "affected_emails": input_dict["affected_emails"],
            }
        )
        return CONFIRMATION_SENTINEL

    def _handle_delete(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Move emails to trash."""
        emails, missing = self._resolve_emails(
            input_dict["email_indices"], context
        )
        if not emails:
            indices_str = ", ".join(
                f"#{i}" for i in input_dict["email_indices"]
            )
            return f"No valid emails found for indices {indices_str}. Search first."

        # VIP protection
        vip = self._check_vip(emails)
        if vip:
            vip_names = ", ".join(
                f"{e.sender_name} <{e.sender_email}>" for e in vip
            )
            return (
                f"BLOCKED: Cannot delete emails from VIP contacts: {vip_names}. "
                "These contacts are protected."
            )

        email_ids = [em.email_id for em in emails]
        try:
            self.gmail.batch_trash(email_ids)
        except Exception as e:
            logger.error("Delete failed: %s", e)
            return f"Failed to delete emails: {str(e)}"

        self._log_actions(emails, ActionType.DELETE, context)

        result = f"Moved {len(emails)} email(s) to trash."
        if missing:
            result += f" (indices {missing} were not found)"
        return result

    def _handle_archive(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Archive emails (remove from inbox)."""
        emails, missing = self._resolve_emails(
            input_dict["email_indices"], context
        )
        if not emails:
            return "No valid emails found for those indices."

        email_ids = [em.email_id for em in emails]
        try:
            self.gmail.batch_modify(email_ids, remove_labels=["INBOX"])
        except Exception as e:
            logger.error("Archive failed: %s", e)
            return f"Failed to archive emails: {str(e)}"

        self._log_actions(emails, ActionType.ARCHIVE, context)

        result = f"Archived {len(emails)} email(s)."
        if missing:
            result += f" (indices {missing} were not found)"
        return result

    def _handle_label(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Apply label to emails."""
        emails, missing = self._resolve_emails(
            input_dict["email_indices"], context
        )
        if not emails:
            return "No valid emails found for those indices."

        label_name = input_dict["label_name"]
        try:
            label_id = self.gmail.get_or_create_label(label_name)
            email_ids = [em.email_id for em in emails]
            self.gmail.batch_modify(email_ids, add_labels=[label_id])
        except Exception as e:
            logger.error("Label failed: %s", e)
            return f"Failed to apply label: {str(e)}"

        self._log_actions(
            emails, ActionType.LABEL, context, detail=label_name
        )

        result = f"Applied label '{label_name}' to {len(emails)} email(s)."
        if missing:
            result += f" (indices {missing} were not found)"
        return result

    def _handle_star(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Star or unstar emails."""
        emails, missing = self._resolve_emails(
            input_dict["email_indices"], context
        )
        if not emails:
            return "No valid emails found for those indices."

        email_ids = [em.email_id for em in emails]
        unstar = input_dict.get("unstar", False)

        try:
            if unstar:
                self.gmail.batch_modify(
                    email_ids, remove_labels=["STARRED"]
                )
            else:
                self.gmail.batch_modify(email_ids, add_labels=["STARRED"])
        except Exception as e:
            logger.error("Star/unstar failed: %s", e)
            return (
                f"Failed to {'unstar' if unstar else 'star'} emails: {str(e)}"
            )

        self._log_actions(emails, ActionType.STAR, context)

        action = "Unstarred" if unstar else "Starred"
        return f"{action} {len(emails)} email(s)."

    def _handle_mark_read(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Mark emails as read or unread."""
        emails, missing = self._resolve_emails(
            input_dict["email_indices"], context
        )
        if not emails:
            return "No valid emails found for those indices."

        email_ids = [em.email_id for em in emails]
        mark_unread = input_dict.get("unread", False)

        try:
            if mark_unread:
                self.gmail.batch_modify(email_ids, add_labels=["UNREAD"])
            else:
                self.gmail.batch_modify(email_ids, remove_labels=["UNREAD"])
        except Exception as e:
            logger.error("Mark read/unread failed: %s", e)
            return f"Failed to mark emails: {str(e)}"

        self._log_actions(emails, ActionType.MARK_READ, context)

        action = "unread" if mark_unread else "read"
        return f"Marked {len(emails)} email(s) as {action}."

    def _handle_unsubscribe(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Unsubscribe from senders."""
        emails, missing = self._resolve_emails(
            input_dict["email_indices"], context
        )
        if not emails:
            return "No valid emails found for those indices."

        # VIP protection
        vip = self._check_vip(emails)
        if vip:
            vip_names = ", ".join(
                f"{e.sender_name} <{e.sender_email}>" for e in vip
            )
            return (
                f"BLOCKED: Cannot unsubscribe from VIP contacts: {vip_names}."
            )

        try:
            result = self.unsub.batch_unsubscribe(emails)
        except Exception as e:
            logger.error("Unsubscribe failed: %s", e)
            return f"Failed to unsubscribe: {str(e)}"

        self._log_actions(
            emails, ActionType.UNSUBSCRIBE, context, detail=str(result)
        )

        parts = []
        if result.get("one_click_success"):
            parts.append(
                f"One-click unsubscribed: {', '.join(result['one_click_success'])}"
            )
        if result.get("opened_in_browser"):
            parts.append(
                f"Opened in browser: {', '.join(result['opened_in_browser'])}"
            )
        if result.get("no_unsub_found"):
            parts.append(
                f"No unsubscribe method found: {', '.join(result['no_unsub_found'])}"
            )

        return "\n".join(parts) if parts else "Unsubscribe processed."

    # ---------- Filter, Send, Move, Vacation Handlers ----------

    def _handle_move(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Move emails to a specific label/folder."""
        emails, missing = self._resolve_emails(
            input_dict["email_indices"], context
        )
        if not emails:
            return "No valid emails found for those indices."

        destination = input_dict["destination"]
        email_ids = [em.email_id for em in emails]
        try:
            self.gmail.move_emails(email_ids, destination)
        except Exception as e:
            logger.error("Move failed: %s", e)
            return f"Failed to move emails: {str(e)}"

        self._log_actions(
            emails, ActionType.LABEL, context, detail=f"moved to {destination}"
        )
        result = f"Moved {len(emails)} email(s) to '{destination}'."
        if missing:
            result += f" (indices {missing} were not found)"
        return result

    def _handle_create_filter(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Create a Gmail filter."""
        # Resolve label name to label ID if provided
        label_name = input_dict.pop("label_name", None)
        add_labels = None
        if label_name:
            try:
                label_id = self.gmail.get_or_create_label(label_name)
                add_labels = [label_id]
            except Exception as e:
                return f"Failed to get/create label '{label_name}': {str(e)}"

        # Validate: at least one action must be specified
        has_action = (
            add_labels
            or input_dict.get("archive")
            or input_dict.get("mark_read")
            or input_dict.get("star")
            or input_dict.get("trash")
            or input_dict.get("never_spam")
            or input_dict.get("important") is not None
            or input_dict.get("category")
        )
        if not has_action:
            return (
                "ERROR: Filter must have at least one action. "
                "You must specify one or more of: label_name (to apply a label), "
                "archive, mark_read, star, trash, never_spam, important, or category. "
                "Please call create_filter again with the label_name parameter set."
            )

        # Validate: at least one criterion must be specified
        has_criteria = (
            input_dict.get("from_addr")
            or input_dict.get("to_addr")
            or input_dict.get("subject")
            or input_dict.get("query")
            or input_dict.get("has_attachment") is not None
        )
        if not has_criteria:
            return (
                "ERROR: Filter must have at least one criterion. "
                "Specify from_addr, to_addr, subject, query, or has_attachment."
            )

        try:
            result = self.gmail.create_filter(
                from_addr=input_dict.get("from_addr"),
                to_addr=input_dict.get("to_addr"),
                subject=input_dict.get("subject"),
                query=input_dict.get("query"),
                has_attachment=input_dict.get("has_attachment"),
                add_labels=add_labels,
                archive=input_dict.get("archive", False),
                mark_read=input_dict.get("mark_read", False),
                star=input_dict.get("star", False),
                trash=input_dict.get("trash", False),
                never_spam=input_dict.get("never_spam", False),
                important=input_dict.get("important"),
                category=input_dict.get("category"),
            )
            filter_id = result.get("id", "unknown")
            criteria = result.get("criteria", {})
            criteria_str = ", ".join(f"{k}={v}" for k, v in criteria.items())
            return (
                f"Filter created successfully (ID: {filter_id}).\n"
                f"Criteria: {criteria_str}\n"
                f"Actions applied to matching emails."
            )
        except Exception as e:
            logger.error("Create filter failed: %s", e)
            return f"Failed to create filter: {str(e)}"

    def _handle_list_filters(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """List all Gmail filters."""
        try:
            filters = self.gmail.list_filters()
        except Exception as e:
            logger.error("List filters failed: %s", e)
            return f"Failed to list filters: {str(e)}"

        if not filters:
            return "No filters found."

        lines = [f"Found {len(filters)} filters:\n"]
        for i, f in enumerate(filters, 1):
            criteria = f.get("criteria", {})
            action = f.get("action", {})
            criteria_parts = []
            if criteria.get("from"):
                criteria_parts.append(f"from:{criteria['from']}")
            if criteria.get("to"):
                criteria_parts.append(f"to:{criteria['to']}")
            if criteria.get("subject"):
                criteria_parts.append(f"subject:{criteria['subject']}")
            if criteria.get("query"):
                criteria_parts.append(f"query:{criteria['query']}")
            if criteria.get("hasAttachment"):
                criteria_parts.append("has:attachment")

            action_parts = []
            if action.get("addLabelIds"):
                action_parts.append(f"add labels: {action['addLabelIds']}")
            if action.get("removeLabelIds"):
                action_parts.append(f"remove labels: {action['removeLabelIds']}")

            lines.append(
                f"#{i} (ID: {f.get('id', '?')})\n"
                f"   Criteria: {' AND '.join(criteria_parts) or 'none'}\n"
                f"   Actions: {', '.join(action_parts) or 'none'}"
            )
        return "\n".join(lines)

    def _handle_delete_filter(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Delete a Gmail filter."""
        filter_id = input_dict["filter_id"]
        try:
            self.gmail.delete_filter(filter_id)
            return f"Filter {filter_id} deleted successfully."
        except Exception as e:
            logger.error("Delete filter failed: %s", e)
            return f"Failed to delete filter: {str(e)}"

    def _handle_draft_email(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Store an email draft in context and return a preview for the user."""
        to = input_dict["to"]
        subject = input_dict["subject"]
        body = input_dict["body"]
        cc = input_dict.get("cc")
        bcc = input_dict.get("bcc")
        reply_to_index = input_dict.get("reply_to_index")

        # Strip any markdown the LLM may have added despite instructions
        clean_body = self.gmail.markdown_to_plain(body)

        # Store the draft in context
        context.email_draft = EmailDraft(
            to=to,
            subject=subject,
            body=clean_body,
            cc=cc,
            bcc=bcc,
            reply_to_index=reply_to_index,
        )

        # Build a preview for the user
        preview_lines = [
            "Email draft ready for review:\n",
            f"To: {to}",
        ]
        if cc:
            preview_lines.append(f"Cc: {cc}")
        if bcc:
            preview_lines.append(f"Bcc: {bcc}")
        preview_lines.append(f"Subject: {subject}")
        preview_lines.append(f"\n--- Body ---\n{clean_body}\n--- End ---")
        preview_lines.append(
            "\nYou can ask me to edit the subject, body, recipients, or tone. "
            "When you're happy with it, say 'send it'."
        )

        return "\n".join(preview_lines)

    def _handle_send_draft(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Send the stored email draft."""
        draft = context.email_draft
        if not draft:
            return (
                "No email draft found. Use draft_email first to compose an "
                "email, then say 'send it' to dispatch."
            )

        reply_to_id = None
        thread_id = None

        # Handle reply-to
        if draft.reply_to_index:
            email = context.get_email_by_index(draft.reply_to_index)
            if email:
                reply_to_id = email.email_id
                thread_id = email.thread_id
                if not draft.subject.lower().startswith("re:"):
                    draft.subject = f"Re: {email.subject}"

        # Store as pending for confirmation (sending is irreversible)
        context.pending_actions.append({
            "action_description": (
                f"Send email to {draft.to}\n"
                f"Subject: {draft.subject}\n"
                f"Body preview: {draft.body[:150]}..."
                if len(draft.body) > 150 else
                f"Send email to {draft.to}\n"
                f"Subject: {draft.subject}\n"
                f"Body: {draft.body}"
            ),
            "action_type": "send_email",
            "affected_emails": [],
            "draft_data": {
                "to": draft.to,
                "subject": draft.subject,
                "body": draft.body,
                "cc": draft.cc,
                "bcc": draft.bcc,
                "reply_to_id": reply_to_id,
                "thread_id": thread_id,
            },
        })
        return CONFIRMATION_SENTINEL

    def _handle_send_email(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Send an email directly (without draft preview)."""
        to = input_dict["to"]
        subject = input_dict["subject"]
        body = input_dict["body"]
        cc = input_dict.get("cc")
        bcc = input_dict.get("bcc")
        reply_to_id = None
        thread_id = None

        # Strip markdown from body
        clean_body = self.gmail.markdown_to_plain(body)

        # Handle reply-to
        reply_idx = input_dict.get("reply_to_index")
        if reply_idx:
            email = context.get_email_by_index(reply_idx)
            if email:
                reply_to_id = email.email_id
                thread_id = email.thread_id
                if not subject.lower().startswith("re:"):
                    subject = f"Re: {email.subject}"

        try:
            result = self.gmail.send_email(
                to=to,
                subject=subject,
                body=clean_body,
                cc=cc,
                bcc=bcc,
                reply_to_id=reply_to_id,
                thread_id=thread_id,
            )
            return f"Email sent to {to} (ID: {result.get('id', 'unknown')})."
        except Exception as e:
            logger.error("Send email failed: %s", e)
            return f"Failed to send email: {str(e)}"

    def _handle_vacation(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Set vacation/auto-reply settings."""
        enable = input_dict["enable"]
        try:
            result = self.gmail.set_vacation_settings(
                enable=enable,
                subject=input_dict.get("subject", ""),
                body=input_dict.get("body", ""),
                restrict_to_contacts=input_dict.get("contacts_only", False),
            )
            if enable:
                return (
                    f"Vacation auto-reply enabled.\n"
                    f"Subject: {result.get('responseSubject', 'N/A')}"
                )
            else:
                return "Vacation auto-reply disabled."
        except Exception as e:
            logger.error("Vacation settings failed: %s", e)
            return f"Failed to update vacation settings: {str(e)}"

    # ---------- Bulk Handlers (loop until done) ----------

    def _handle_bulk_delete(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Count matching emails, store as pending action, return confirmation sentinel.

        The actual deletion happens in execute_pending() after user confirms.
        """
        query = input_dict["query"]
        try:
            ids = self.gmail._get_message_ids_by_query(query, limit=500)
        except Exception as e:
            logger.error("Bulk delete count failed: %s", e)
            return f"Bulk delete failed: {str(e)}"

        count = len(ids)
        if count == 0:
            return f"No emails found matching query: {query}"

        count_label = f"{count}+" if count >= 500 else str(count)

        # Store as pending with bulk_query — execute_pending will run bulk_trash_by_query
        context.pending_actions.append({
            "action_description": (
                f"Delete {count_label} emails matching '{query}' "
                f"(moved to trash, recoverable for 30 days)"
            ),
            "action_type": "delete",
            "bulk_query": query,
            "affected_emails": [],
        })
        return CONFIRMATION_SENTINEL

    def _handle_bulk_archive(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Archive ALL emails matching a query in a loop."""
        query = input_dict["query"]
        try:
            total = self.gmail.bulk_archive_by_query(query)
        except Exception as e:
            logger.error("Bulk archive failed: %s", e)
            return f"Bulk archive failed: {str(e)}"

        if total == 0:
            return f"No emails found matching query: {query}"
        return f"Archived {total} email(s) matching '{query}'."

    def _handle_bulk_label(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Apply a label to ALL emails matching a query in a loop."""
        query = input_dict["query"]
        label_name = input_dict["label_name"]
        try:
            total = self.gmail.bulk_label_by_query(query, label_name)
        except Exception as e:
            logger.error("Bulk label failed: %s", e)
            return f"Bulk label failed: {str(e)}"

        if total == 0:
            return f"No unlabeled emails found matching query: {query}"
        return f"Applied label '{label_name}' to {total} email(s) matching '{query}'."

    def _handle_bulk_move(
        self, input_dict: dict, context: ConversationContext
    ) -> str:
        """Move ALL emails matching a query to a label in a loop."""
        query = input_dict["query"]
        destination = input_dict["destination"]
        try:
            total = self.gmail.bulk_move_by_query(query, destination)
        except Exception as e:
            logger.error("Bulk move failed: %s", e)
            return f"Bulk move failed: {str(e)}"

        if total == 0:
            return f"No emails found matching query: {query}"
        return f"Moved {total} email(s) matching '{query}' to '{destination}'."

    # ---------- Pending Action Execution ----------

    def execute_pending(self, context: ConversationContext) -> str:
        """Execute pending actions after user confirmation."""
        if not context.pending_actions:
            return "No pending actions to execute."

        results = []
        for action in context.pending_actions:
            action_type = action["action_type"]
            affected = action.get("affected_emails", [])

            # Support bulk query-based actions
            bulk_query = action.get("bulk_query")
            if bulk_query and action_type == "delete":
                try:
                    total = self.gmail.bulk_trash_by_query(bulk_query)
                    results.append(f"Trashed {total} email(s) matching '{bulk_query}'.")
                except Exception as e:
                    results.append(f"Bulk delete failed: {str(e)}")
                continue

            # Support send_email (from draft workflow)
            draft_data = action.get("draft_data")
            if draft_data and action_type == "send_email":
                try:
                    send_result = self.gmail.send_email(
                        to=draft_data["to"],
                        subject=draft_data["subject"],
                        body=draft_data["body"],
                        cc=draft_data.get("cc"),
                        bcc=draft_data.get("bcc"),
                        reply_to_id=draft_data.get("reply_to_id"),
                        thread_id=draft_data.get("thread_id"),
                    )
                    msg_id = send_result.get("id", "unknown")
                    results.append(
                        f"Email sent to {draft_data['to']} (ID: {msg_id})."
                    )
                    context.email_draft = None  # Clear draft after sending
                except Exception as e:
                    results.append(f"Failed to send email: {str(e)}")
                continue

            indices = [e["index"] for e in affected]

            if action_type == "delete":
                result = self._handle_delete(
                    {"email_indices": indices}, context
                )
            elif action_type == "archive":
                result = self._handle_archive(
                    {"email_indices": indices}, context
                )
            elif action_type == "unsubscribe":
                result = self._handle_unsubscribe(
                    {"email_indices": indices}, context
                )
            elif action_type == "bulk_modify":
                result = (
                    "Bulk modify not directly supported. Use specific actions."
                )
            else:
                result = f"Unknown action type: {action_type}"
            results.append(result)

        context.pending_actions.clear()
        return "\n".join(results)
