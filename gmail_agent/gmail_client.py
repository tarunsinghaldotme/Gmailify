"""Gmail API wrapper for the Gmail AI Agent."""

from __future__ import annotations

import base64
import email.utils
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from gmail_agent.models import EmailMetadata

logger = logging.getLogger(__name__)

MAX_BATCH_MODIFY = 1000
MAX_RETRIES = 3
INITIAL_BACKOFF = 1.0


class GmailClient:
    def __init__(self, credentials_dir: str | Path):
        self.credentials_dir = Path(credentials_dir)
        self.service = None
        self._label_cache: dict[str, str] = {}

    def authenticate(self, scopes: list[str] | None = None) -> None:
        """Run OAuth flow if no token exists, or refresh if expired."""
        if scopes is None:
            scopes = [
                "https://www.googleapis.com/auth/gmail.readonly",
                "https://www.googleapis.com/auth/gmail.labels",
                "https://www.googleapis.com/auth/gmail.modify",
            ]

        token_path = self.credentials_dir / "token.json"
        client_secret_path = self.credentials_dir / "client_secret.json"
        creds = None

        if token_path.exists():
            creds = Credentials.from_authorized_user_file(str(token_path), scopes)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not client_secret_path.exists():
                    raise FileNotFoundError(
                        f"client_secret.json not found at {client_secret_path}. "
                        "Download it from Google Cloud Console."
                    )
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(client_secret_path), scopes
                )
                creds = flow.run_local_server(port=0)

            # Save token with restricted permissions
            token_path.write_text(creds.to_json())
            os.chmod(token_path, 0o600)
            logger.info("Token saved to %s", token_path)

        self.service = build("gmail", "v1", credentials=creds)
        self._refresh_label_cache()

    def _retry_api_call(self, func, *args, **kwargs):
        """Execute an API call with exponential backoff on retryable errors."""
        backoff = INITIAL_BACKOFF
        for attempt in range(MAX_RETRIES):
            try:
                return func(*args, **kwargs)
            except HttpError as e:
                if e.resp.status in (429, 503) and attempt < MAX_RETRIES - 1:
                    logger.warning(
                        "API error %s (attempt %d/%d), retrying in %.1fs",
                        e.resp.status, attempt + 1, MAX_RETRIES, backoff,
                    )
                    time.sleep(backoff)
                    backoff *= 2
                else:
                    raise

    def fetch_emails(
        self,
        query: str = "is:inbox",
        limit: int = 200,
        include_body: bool = False,
        body_length: int = 500,
    ) -> list[EmailMetadata]:
        """Fetch emails matching query with batch-fetched metadata."""
        assert self.service is not None, "Call authenticate() first"

        # Step 1: Get message IDs via messages.list
        message_ids = []
        page_token = None
        remaining = limit

        while remaining > 0:
            batch_size = min(remaining, 500)
            request = self.service.users().messages().list(
                userId="me", q=query, maxResults=batch_size, pageToken=page_token,
            )
            response = self._retry_api_call(request.execute)
            messages = response.get("messages", [])
            message_ids.extend(msg["id"] for msg in messages)
            remaining -= len(messages)
            page_token = response.get("nextPageToken")
            if not page_token or not messages:
                break

        if not message_ids:
            return []

        # Step 2: Batch-fetch message details
        fmt = "full" if include_body else "metadata"
        metadata_headers = [
            "From", "Subject", "Date", "List-Unsubscribe", "List-Unsubscribe-Post",
        ]
        emails = []
        batch_results = {}

        failed_ids = []

        def _handle_response(request_id, response, exception):
            if exception:
                logger.warning("Batch fetch error for %s: %s", request_id, exception)
                failed_ids.append(request_id)
                return
            batch_results[request_id] = response

        # Process in small batches of 10 with delays to avoid 429 rate limits
        BATCH_CHUNK_SIZE = 10
        for i in range(0, len(message_ids), BATCH_CHUNK_SIZE):
            batch_chunk = message_ids[i : i + BATCH_CHUNK_SIZE]
            batch = self.service.new_batch_http_request(callback=_handle_response)
            for msg_id in batch_chunk:
                batch.add(
                    self.service.users().messages().get(
                        userId="me",
                        id=msg_id,
                        format=fmt,
                        metadataHeaders=metadata_headers if fmt == "metadata" else None,
                    ),
                    request_id=msg_id,
                )
            self._retry_api_call(batch.execute)
            # Throttle between batches to avoid "Too many concurrent requests"
            if i + BATCH_CHUNK_SIZE < len(message_ids):
                time.sleep(2)

        # Retry failed IDs with exponential backoff
        if failed_ids:
            logger.info("Retrying %d failed message fetches...", len(failed_ids))
            retry_backoff = 2.0
            for retry_attempt in range(MAX_RETRIES):
                time.sleep(retry_backoff)
                retry_ids = list(failed_ids)
                failed_ids.clear()
                for i in range(0, len(retry_ids), BATCH_CHUNK_SIZE):
                    batch_chunk = retry_ids[i : i + BATCH_CHUNK_SIZE]
                    batch = self.service.new_batch_http_request(callback=_handle_response)
                    for msg_id in batch_chunk:
                        batch.add(
                            self.service.users().messages().get(
                                userId="me",
                                id=msg_id,
                                format=fmt,
                                metadataHeaders=metadata_headers if fmt == "metadata" else None,
                            ),
                            request_id=msg_id,
                        )
                    try:
                        batch.execute()
                    except Exception as e:
                        logger.warning("Retry batch failed: %s", e)
                    time.sleep(1)
                if not failed_ids:
                    break
                retry_backoff *= 2
                logger.info(
                    "Still %d failed after retry %d, backing off %.0fs",
                    len(failed_ids), retry_attempt + 1, retry_backoff,
                )

            if failed_ids:
                logger.warning("Could not fetch %d messages after retries", len(failed_ids))

        # Step 3: Parse results into EmailMetadata
        for msg_id in message_ids:
            msg = batch_results.get(msg_id)
            if not msg:
                continue
            try:
                email_meta = self._parse_message(msg, include_body, body_length)
                emails.append(email_meta)
            except Exception as e:
                logger.warning("Failed to parse message %s: %s", msg_id, e)

        return emails

    def _parse_message(
        self, msg: dict, include_body: bool, body_length: int
    ) -> EmailMetadata:
        """Parse a Gmail API message into EmailMetadata."""
        headers = {}
        payload = msg.get("payload", {})
        for header in payload.get("headers", []):
            headers[header["name"].lower()] = header["value"]

        # Parse sender
        from_header = headers.get("from", "")
        sender_name, sender_email = email.utils.parseaddr(from_header)
        if not sender_name:
            sender_name = sender_email.split("@")[0] if sender_email else "Unknown"

        # Parse date
        date_str = headers.get("date", "")
        try:
            date = email.utils.parsedate_to_datetime(date_str)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            date = datetime.now(timezone.utc)

        # Labels
        label_ids = msg.get("labelIds", [])

        # Attachments
        has_attachments = False
        parts = payload.get("parts", [])
        for part in parts:
            if part.get("filename"):
                has_attachments = True
                break

        # Body preview
        body_preview = None
        if include_body:
            body_preview = self._extract_body(payload, body_length)

        return EmailMetadata(
            email_id=msg["id"],
            thread_id=msg.get("threadId", msg["id"]),
            sender_email=sender_email,
            sender_name=sender_name,
            subject=headers.get("subject", "(no subject)"),
            snippet=msg.get("snippet", ""),
            date=date,
            labels=label_ids,
            is_read="UNREAD" not in label_ids,
            has_attachments=has_attachments,
            list_unsubscribe=headers.get("list-unsubscribe"),
            body_preview=body_preview,
        )

    def _extract_body(self, payload: dict, length: int) -> Optional[str]:
        """Extract text/plain body from message payload."""
        mime_type = payload.get("mimeType", "")

        # Direct text/plain
        if mime_type == "text/plain":
            data = payload.get("body", {}).get("data", "")
            if data:
                text = base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")
                return text[:length]

        # Multipart — find text/plain part
        for part in payload.get("parts", []):
            if part.get("mimeType") == "text/plain":
                data = part.get("body", {}).get("data", "")
                if data:
                    text = base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")
                    return text[:length]
            # Nested multipart
            if part.get("parts"):
                result = self._extract_body(part, length)
                if result:
                    return result

        return None

    def fetch_email_body(self, email_id: str, length: int = 500) -> Optional[str]:
        """Fetch body preview for a single email."""
        assert self.service is not None, "Call authenticate() first"
        msg = self._retry_api_call(
            self.service.users().messages().get(
                userId="me", id=email_id, format="full"
            ).execute
        )
        return self._extract_body(msg.get("payload", {}), length)

    def fetch_thread(self, thread_id: str, body_length: int = 500) -> list[EmailMetadata]:
        """Fetch all messages in a thread by thread_id."""
        assert self.service is not None, "Call authenticate() first"
        result = self._retry_api_call(
            self.service.users().threads().get(
                userId="me", id=thread_id, format="full"
            ).execute
        )
        emails = []
        for msg in result.get("messages", []):
            try:
                email_meta = self._parse_message(msg, include_body=True, body_length=body_length)
                emails.append(email_meta)
            except Exception as e:
                logger.warning("Failed to parse thread message %s: %s", msg.get("id"), e)
        return emails

    def _refresh_label_cache(self) -> None:
        """Refresh the internal label name→id cache."""
        self._label_cache = self.get_all_labels()

    def get_all_labels(self) -> dict[str, str]:
        """Return {label_name: label_id} mapping for all labels."""
        assert self.service is not None, "Call authenticate() first"
        response = self._retry_api_call(
            self.service.users().labels().list(userId="me").execute
        )
        labels = response.get("labels", [])
        return {label["name"]: label["id"] for label in labels}

    def get_or_create_label(self, label_name: str) -> str:
        """Get label ID by name, or create it. Returns label ID."""
        assert self.service is not None, "Call authenticate() first"

        # Check cache
        if label_name in self._label_cache:
            return self._label_cache[label_name]

        # Refresh cache and re-check
        self._refresh_label_cache()
        if label_name in self._label_cache:
            return self._label_cache[label_name]

        # Create the label
        label_body = {
            "name": label_name,
            "labelListVisibility": "labelShow",
            "messageListVisibility": "show",
        }
        result = self._retry_api_call(
            self.service.users().labels().create(
                userId="me", body=label_body
            ).execute
        )
        label_id = result["id"]
        self._label_cache[label_name] = label_id
        logger.info("Created label '%s' (id=%s)", label_name, label_id)
        return label_id

    def batch_modify(
        self,
        email_ids: list[str],
        add_labels: list[str] | None = None,
        remove_labels: list[str] | None = None,
    ) -> None:
        """Batch modify up to 1000 emails per API call."""
        assert self.service is not None, "Call authenticate() first"
        if not email_ids:
            return

        body = {"ids": email_ids}
        if add_labels:
            body["addLabelIds"] = add_labels
        if remove_labels:
            body["removeLabelIds"] = remove_labels

        for i in range(0, len(email_ids), MAX_BATCH_MODIFY):
            chunk = email_ids[i : i + MAX_BATCH_MODIFY]
            chunk_body = {**body, "ids": chunk}
            self._retry_api_call(
                self.service.users().messages().batchModify(
                    userId="me", body=chunk_body
                ).execute
            )

    def batch_trash(self, email_ids: list[str]) -> None:
        """Move emails to Trash. NEVER permanent delete."""
        self.batch_modify(email_ids, add_labels=["TRASH"])

    def batch_untrash(self, email_ids: list[str]) -> None:
        """Restore emails from Trash."""
        self.batch_modify(email_ids, remove_labels=["TRASH"])

    # ---------- Filter Management ----------

    def list_filters(self) -> list[dict]:
        """List all Gmail filters. Returns list of filter dicts."""
        assert self.service is not None, "Call authenticate() first"
        response = self._retry_api_call(
            self.service.users().settings().filters().list(userId="me").execute
        )
        return response.get("filter", [])

    def create_filter(
        self,
        from_addr: str | None = None,
        to_addr: str | None = None,
        subject: str | None = None,
        query: str | None = None,
        has_attachment: bool | None = None,
        add_labels: list[str] | None = None,
        remove_labels: list[str] | None = None,
        forward_to: str | None = None,
        archive: bool = False,
        mark_read: bool = False,
        star: bool = False,
        never_spam: bool = False,
        trash: bool = False,
        important: bool | None = None,
        category: str | None = None,
    ) -> dict:
        """Create a Gmail filter with given criteria and actions.

        Returns the created filter dict.
        """
        assert self.service is not None, "Call authenticate() first"

        # Build criteria
        criteria: dict = {}
        if from_addr:
            criteria["from"] = from_addr
        if to_addr:
            criteria["to"] = to_addr
        if subject:
            criteria["subject"] = subject
        if query:
            criteria["query"] = query
        if has_attachment is not None:
            criteria["hasAttachment"] = has_attachment

        # Build action
        action: dict = {}
        if add_labels:
            action["addLabelIds"] = add_labels
        if remove_labels:
            action["removeLabelIds"] = remove_labels
        if forward_to:
            action["forward"] = forward_to

        # Convenience boolean actions
        if archive:
            action.setdefault("removeLabelIds", []).append("INBOX")
        if mark_read:
            action.setdefault("removeLabelIds", []).append("UNREAD")
        if star:
            action.setdefault("addLabelIds", []).append("STARRED")
        if never_spam:
            action.setdefault("removeLabelIds", []).append("SPAM")
        if trash:
            action.setdefault("addLabelIds", []).append("TRASH")
        if important is True:
            action.setdefault("addLabelIds", []).append("IMPORTANT")
        elif important is False:
            action.setdefault("removeLabelIds", []).append("IMPORTANT")
        if category:
            cat_label = f"CATEGORY_{category.upper()}"
            action.setdefault("addLabelIds", []).append(cat_label)

        if not action:
            raise ValueError(
                "Filter must have at least one action (add_labels, archive, "
                "mark_read, star, trash, never_spam, important, forward_to, "
                "or category). Got no actions."
            )

        if not criteria:
            raise ValueError(
                "Filter must have at least one criterion (from_addr, to_addr, "
                "subject, query, or has_attachment). Got no criteria."
            )

        filter_body = {"criteria": criteria, "action": action}
        result = self._retry_api_call(
            self.service.users().settings().filters().create(
                userId="me", body=filter_body
            ).execute
        )
        logger.info("Created filter: %s", result.get("id"))
        return result

    def delete_filter(self, filter_id: str) -> None:
        """Delete a Gmail filter by ID."""
        assert self.service is not None, "Call authenticate() first"
        self._retry_api_call(
            self.service.users().settings().filters().delete(
                userId="me", id=filter_id
            ).execute
        )
        logger.info("Deleted filter: %s", filter_id)

    # ---------- Forwarding & Vacation ----------

    def get_vacation_settings(self) -> dict:
        """Get current vacation/auto-reply settings."""
        assert self.service is not None, "Call authenticate() first"
        return self._retry_api_call(
            self.service.users().settings().getVacation(userId="me").execute
        )

    def set_vacation_settings(
        self,
        enable: bool,
        subject: str = "",
        body: str = "",
        restrict_to_contacts: bool = False,
        restrict_to_domain: bool = False,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> dict:
        """Set vacation/auto-reply settings."""
        assert self.service is not None, "Call authenticate() first"
        settings: dict = {
            "enableAutoReply": enable,
            "responseSubject": subject,
            "responseBodyPlainText": body,
            "restrictToContacts": restrict_to_contacts,
            "restrictToDomain": restrict_to_domain,
        }
        if start_time_ms is not None:
            settings["startTime"] = str(start_time_ms)
        if end_time_ms is not None:
            settings["endTime"] = str(end_time_ms)

        return self._retry_api_call(
            self.service.users().settings().updateVacation(
                userId="me", body=settings
            ).execute
        )

    # ---------- Email Formatting Helpers ----------

    @staticmethod
    def markdown_to_html(text: str) -> str:
        """Convert simple markdown to HTML for email bodies.

        Handles: **bold**, *italic*, bullet lists, numbered lists,
        line breaks, paragraphs. Does NOT use external libraries.
        """
        import html as html_mod

        # Escape HTML entities first so raw <, > are safe
        text = html_mod.escape(text)

        # Bold: **text** or __text__
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"__(.+?)__", r"<strong>\1</strong>", text)

        # Italic: *text* or _text_ (but not inside words like file_name)
        text = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"<em>\1</em>", text)
        text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"<em>\1</em>", text)

        # Process line by line for lists and paragraphs
        lines = text.split("\n")
        html_lines = []
        in_ul = False
        in_ol = False

        for line in lines:
            stripped = line.strip()

            # Bullet list: - item or * item
            bullet_match = re.match(r"^[\-\*]\s+(.+)$", stripped)
            if bullet_match:
                if not in_ul:
                    if in_ol:
                        html_lines.append("</ol>")
                        in_ol = False
                    html_lines.append("<ul>")
                    in_ul = True
                html_lines.append(f"  <li>{bullet_match.group(1)}</li>")
                continue

            # Numbered list: 1. item or 1) item
            num_match = re.match(r"^\d+[\.\)]\s+(.+)$", stripped)
            if num_match:
                if not in_ol:
                    if in_ul:
                        html_lines.append("</ul>")
                        in_ul = False
                    html_lines.append("<ol>")
                    in_ol = True
                html_lines.append(f"  <li>{num_match.group(1)}</li>")
                continue

            # Close any open lists
            if in_ul:
                html_lines.append("</ul>")
                in_ul = False
            if in_ol:
                html_lines.append("</ol>")
                in_ol = False

            # Empty line = paragraph break
            if not stripped:
                html_lines.append("<br>")
            else:
                html_lines.append(f"{stripped}<br>")

        # Close any remaining open lists
        if in_ul:
            html_lines.append("</ul>")
        if in_ol:
            html_lines.append("</ol>")

        return "\n".join(html_lines)

    @staticmethod
    def markdown_to_plain(text: str) -> str:
        """Strip markdown formatting from text for plain-text version."""
        # Remove bold markers
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        text = re.sub(r"__(.+?)__", r"\1", text)
        # Remove italic markers
        text = re.sub(r"(?<!\w)\*(.+?)\*(?!\w)", r"\1", text)
        text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)
        return text

    @staticmethod
    def wrap_html_email(html_body: str) -> str:
        """Wrap HTML content in a professional email template."""
        return f"""\
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto,
                 'Helvetica Neue', Arial, sans-serif;
    font-size: 14px;
    line-height: 1.6;
    color: #333333;
    max-width: 600px;
  }}
  strong {{ font-weight: 600; }}
  ul, ol {{ padding-left: 20px; margin: 8px 0; }}
  li {{ margin: 4px 0; }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""

    def send_email(
        self,
        to: str,
        subject: str,
        body: str,
        html_body: str | None = None,
        cc: str | None = None,
        bcc: str | None = None,
        reply_to_id: str | None = None,
        thread_id: str | None = None,
    ) -> dict:
        """Send an email or reply to a thread.

        If html_body is provided, sends a multipart email (plain + HTML).
        If body contains markdown-style formatting (** etc.), it is
        auto-converted to HTML for proper display.

        Args:
            to: Recipient email address.
            subject: Email subject line.
            body: Email body text (may contain markdown).
            html_body: Pre-rendered HTML body (optional).
            cc: CC recipients (comma-separated).
            bcc: BCC recipients (comma-separated).
            reply_to_id: Message ID to reply to (for threading).
            thread_id: Thread ID to add this message to.

        Returns:
            Sent message metadata.
        """
        assert self.service is not None, "Call authenticate() first"
        from email.mime.multipart import MIMEMultipart
        from email.mime.text import MIMEText

        # Auto-detect markdown and convert to HTML if no html_body provided
        has_markdown = bool(re.search(r"\*\*.+?\*\*|^[\-\*]\s+", body, re.MULTILINE))
        if html_body is None and has_markdown:
            html_content = self.markdown_to_html(body)
            html_body = self.wrap_html_email(html_content)
            plain_body = self.markdown_to_plain(body)
        else:
            plain_body = body

        if html_body:
            # Multipart: text/plain fallback + text/html preferred
            message = MIMEMultipart("alternative")
            message.attach(MIMEText(plain_body, "plain"))
            message.attach(MIMEText(html_body, "html"))
        else:
            message = MIMEText(plain_body, "plain")

        message["to"] = to
        message["subject"] = subject
        if cc:
            message["cc"] = cc
        if bcc:
            message["bcc"] = bcc

        if reply_to_id:
            message["In-Reply-To"] = reply_to_id
            message["References"] = reply_to_id

        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        send_body: dict = {"raw": raw}
        if thread_id:
            send_body["threadId"] = thread_id

        return self._retry_api_call(
            self.service.users().messages().send(
                userId="me", body=send_body
            ).execute
        )

    def move_emails(self, email_ids: list[str], destination_label: str) -> None:
        """Move emails to a specific label/folder (add label + remove INBOX)."""
        assert self.service is not None, "Call authenticate() first"
        label_id = self.get_or_create_label(destination_label)
        self.batch_modify(
            email_ids,
            add_labels=[label_id],
            remove_labels=["INBOX"],
        )

    # ---------- Bulk Operations (loop until done) ----------

    def _get_message_ids_by_query(
        self, query: str, limit: int = 500
    ) -> list[str]:
        """Get just message IDs matching a query (lightweight, no metadata fetch)."""
        assert self.service is not None, "Call authenticate() first"
        ids: list[str] = []
        page_token = None
        remaining = limit

        while remaining > 0:
            batch_size = min(remaining, 500)
            request = self.service.users().messages().list(
                userId="me", q=query, maxResults=batch_size, pageToken=page_token,
            )
            response = self._retry_api_call(request.execute)
            messages = response.get("messages", [])
            if not messages:
                break
            ids.extend(msg["id"] for msg in messages)
            remaining -= len(messages)
            page_token = response.get("nextPageToken")
            if not page_token:
                break

        return ids

    def bulk_trash_by_query(
        self, query: str, batch_size: int = 200
    ) -> int:
        """Trash ALL emails matching a query in a loop until none remain.

        Returns total number of emails trashed.
        """
        total = 0
        while True:
            ids = self._get_message_ids_by_query(query, limit=batch_size)
            if not ids:
                break
            self.batch_trash(ids)
            total += len(ids)
            logger.info("Bulk trash: processed %d emails (total %d)", len(ids), total)
            time.sleep(1)  # Rate limit courtesy
        return total

    def bulk_modify_by_query(
        self,
        query: str,
        add_labels: list[str] | None = None,
        remove_labels: list[str] | None = None,
        batch_size: int = 200,
    ) -> int:
        """Modify ALL emails matching a query in a loop until none match.

        Returns total number of emails modified.
        """
        total = 0
        while True:
            ids = self._get_message_ids_by_query(query, limit=batch_size)
            if not ids:
                break
            self.batch_modify(ids, add_labels=add_labels, remove_labels=remove_labels)
            total += len(ids)
            logger.info("Bulk modify: processed %d emails (total %d)", len(ids), total)
            time.sleep(1)
        return total

    def bulk_move_by_query(
        self, query: str, destination_label: str, batch_size: int = 200
    ) -> int:
        """Move ALL emails matching a query to a label in a loop.

        Returns total number of emails moved.
        """
        assert self.service is not None, "Call authenticate() first"
        label_id = self.get_or_create_label(destination_label)
        total = 0
        while True:
            ids = self._get_message_ids_by_query(query, limit=batch_size)
            if not ids:
                break
            self.batch_modify(ids, add_labels=[label_id], remove_labels=["INBOX"])
            total += len(ids)
            logger.info(
                "Bulk move to '%s': processed %d emails (total %d)",
                destination_label, len(ids), total,
            )
            time.sleep(1)
        return total

    def bulk_archive_by_query(
        self, query: str, batch_size: int = 200
    ) -> int:
        """Archive ALL emails matching a query in a loop.

        Returns total number of emails archived.
        """
        total = 0
        while True:
            ids = self._get_message_ids_by_query(query, limit=batch_size)
            if not ids:
                break
            self.batch_modify(ids, remove_labels=["INBOX"])
            total += len(ids)
            logger.info("Bulk archive: processed %d emails (total %d)", len(ids), total)
            time.sleep(1)
        return total

    def bulk_label_by_query(
        self, query: str, label_name: str, batch_size: int = 200
    ) -> int:
        """Apply a label to ALL emails matching a query in a loop.

        Returns total number of emails labeled.
        """
        assert self.service is not None, "Call authenticate() first"
        label_id = self.get_or_create_label(label_name)
        total = 0
        while True:
            # For labeling, we search for emails NOT having this label yet
            label_query = f"({query}) AND -label:{label_name.replace('/', '-')}"
            ids = self._get_message_ids_by_query(label_query, limit=batch_size)
            if not ids:
                break
            self.batch_modify(ids, add_labels=[label_id])
            total += len(ids)
            logger.info(
                "Bulk label '%s': processed %d emails (total %d)",
                label_name, len(ids), total,
            )
            time.sleep(1)
        return total
