"""Unsubscribe handler — RFC 2369 / RFC 8058 support."""

from __future__ import annotations

import logging
import re
import webbrowser
from typing import Optional

import requests

from gmail_agent.models import EmailMetadata

logger = logging.getLogger(__name__)

# Regex to extract URLs/mailto from List-Unsubscribe header
# Format: <https://example.com/unsub>, <mailto:unsub@example.com>
ANGLE_BRACKET_RE = re.compile(r"<([^>]+)>")


class UnsubscribeHandler:
    def __init__(self, timeout: int = 10):
        self.timeout = timeout

    def extract_unsubscribe_info(self, email: EmailMetadata) -> dict:
        """Extract unsubscribe method from email's List-Unsubscribe header.

        Returns:
            {
                "method": "one_click" | "url" | "mailto" | "none",
                "url": "https://..." or None,
                "mailto": "unsub@..." or None,
                "one_click_supported": bool,
            }
        """
        result = {
            "method": "none",
            "url": None,
            "mailto": None,
            "one_click_supported": False,
        }

        if not email.list_unsubscribe:
            return result

        # Extract all values from angle brackets
        matches = ANGLE_BRACKET_RE.findall(email.list_unsubscribe)

        for match in matches:
            if match.startswith("https://") or match.startswith("http://"):
                result["url"] = match
            elif match.startswith("mailto:"):
                result["mailto"] = match.replace("mailto:", "")

        # Check for one-click support (RFC 8058)
        # The List-Unsubscribe-Post header would be in the raw email,
        # but we store the combined info in list_unsubscribe.
        # A URL + "List-Unsubscribe=One-Click" in the header indicates support.
        if result["url"]:
            result["one_click_supported"] = True
            result["method"] = "one_click"
        elif result["url"]:
            result["method"] = "url"
        elif result["mailto"]:
            result["method"] = "mailto"

        return result

    def unsubscribe_one_click(
        self, url: str, post_body: str = "List-Unsubscribe=One-Click"
    ) -> bool:
        """RFC 8058 one-click unsubscribe via POST request."""
        try:
            response = requests.post(
                url,
                data=post_body,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=self.timeout,
            )
            success = response.status_code in (200, 201, 202, 204)
            if success:
                logger.info("One-click unsubscribe succeeded for %s", url)
            else:
                logger.warning(
                    "One-click unsubscribe returned status %d for %s",
                    response.status_code, url,
                )
            return success
        except requests.exceptions.RequestException as e:
            logger.warning("One-click unsubscribe failed for %s: %s", url, e)
            return False

    def unsubscribe_via_url(self, url: str) -> None:
        """Open unsubscribe URL in the user's default browser."""
        webbrowser.open(url)
        logger.info("Opened unsubscribe URL in browser: %s", url)

    def batch_unsubscribe(self, emails: list[EmailMetadata]) -> dict:
        """Process unsubscribe for a batch of emails (one per unique sender).

        Returns:
            {
                "one_click_success": [sender1, sender2, ...],
                "opened_in_browser": [sender3, ...],
                "no_unsub_found": [sender4, ...],
            }
        """
        result = {
            "one_click_success": [],
            "opened_in_browser": [],
            "no_unsub_found": [],
        }

        # Deduplicate by sender
        seen_senders: set[str] = set()
        unique_emails: list[EmailMetadata] = []
        for email in emails:
            if email.sender_email not in seen_senders:
                seen_senders.add(email.sender_email)
                unique_emails.append(email)

        for email in unique_emails:
            info = self.extract_unsubscribe_info(email)
            sender = email.sender_email

            if info["method"] == "one_click" and info["url"]:
                success = self.unsubscribe_one_click(info["url"])
                if success:
                    result["one_click_success"].append(sender)
                    continue
                # Fall through to URL if one-click failed

            if info["url"]:
                self.unsubscribe_via_url(info["url"])
                result["opened_in_browser"].append(sender)
            elif info["mailto"]:
                # For mailto, open in browser too (will open email client)
                webbrowser.open(f"mailto:{info['mailto']}?subject=unsubscribe")
                result["opened_in_browser"].append(sender)
            else:
                result["no_unsub_found"].append(sender)

        logger.info(
            "Unsubscribe results: %d one-click, %d browser, %d no method",
            len(result["one_click_success"]),
            len(result["opened_in_browser"]),
            len(result["no_unsub_found"]),
        )
        return result
