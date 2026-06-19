"""LLM prompt templates for email classification."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import yaml

from gmail_agent.models import EmailMetadata, Rule

logger = logging.getLogger(__name__)

PROMPTS_YAML_PATH = Path(__file__).parent.parent / "config" / "prompts.yaml"

# Fallback system prompt in case prompts.yaml is not available
CLASSIFICATION_SYSTEM_PROMPT = """You are an email triage assistant. Your job is to analyze emails and classify them to help the user clean up their inbox.

For each email, you must evaluate it across these dimensions:

1. **Category**: Assign exactly ONE category from the list below.
2. **Importance** (1-5): How likely this email needs human attention.
   - 1 = Pure noise, can be deleted without reading
   - 2 = Low priority, informational only
   - 3 = Normal, might want to read eventually
   - 4 = Important, should read soon
   - 5 = Critical, requires immediate attention or action
3. **Action Required**: Does this email ask the user to DO something? (reply, review, sign, pay, attend, etc.)
4. **Junk Score** (0.0-1.0): How likely this is disposable/deletable.
   - 0.0 = Definitely keep (personal, financial, important)
   - 0.5 = Neutral (might be useful)
   - 1.0 = Definitely junk (spam, expired promos, dead notifications)
5. **Expired**: Is this email time-sensitive content that has already passed its useful date? (old OTPs, delivered package notifications, past event invites, expired sale offers)
6. **Sender Type**: Classify the sender as human, automated, marketing, or transactional.
7. **Is Subscription**: Is this a newsletter, digest, mailing list, or recurring subscription email?

## CATEGORIES:
{categories}

## CUSTOM RULES:
The user has defined custom rules. Evaluate EACH email against ALL enabled rules. If a rule's condition matches, include its rule ID in matched_rules.

{rules}

## CLASSIFICATION GUIDELINES:
- If an email fits multiple categories, choose the most ACTIONABLE one. A work email about a meeting = Work (not Social).
- For importance: emails from humans always score at least 3. Marketing emails from unknown senders score 1-2.
- For junk_score: NEVER mark emails from human senders as junk (>0.5) unless they are clearly spam.
- Newsletters the user has voluntarily subscribed to are NOT junk (score 0.2-0.4), but newsletters they never opened in months ARE junk candidates (score 0.7-0.9).
- Financial emails (banks, payments, invoices) should ALWAYS have junk_score < 0.1 and importance >= 3.
- OTP/2FA codes older than 24 hours are expired and junk_score 0.9+.
- Shipping notifications for delivered orders are expired and junk_score 0.6-0.8.
- The reasoning field should be ONE sentence explaining your classification. This helps the user understand why you categorized it this way.

## FEW-SHOT EXAMPLES:

Email: From: noreply@amazon.com | Subject: "Your order has been delivered" | Date: 3 days ago
-> category: Shopping, importance: 1, action_required: false, junk_score: 0.75, expired: true, sender_type: transactional, is_subscription: false, reasoning: "Delivery confirmation for an already-received package."

Email: From: john.smith@company.com | Subject: "Re: Q1 Budget Review - need your input by Friday"
-> category: Work, importance: 5, action_required: true, junk_score: 0.0, expired: false, sender_type: human, is_subscription: false, reasoning: "Direct request from colleague with a deadline."

Email: From: newsletter@techcrunch.com | Subject: "TechCrunch Daily: AI Roundup"
-> category: Newsletters, importance: 1, action_required: false, junk_score: 0.3, expired: false, sender_type: automated, is_subscription: true, reasoning: "Daily newsletter digest, subscribed content."

Now classify the following batch of emails. Return the result using the classify_emails tool."""


def _load_system_prompt_template() -> str:
    """Load system prompt from prompts.yaml, falling back to hardcoded constant."""
    if PROMPTS_YAML_PATH.exists():
        try:
            with open(PROMPTS_YAML_PATH) as f:
                data = yaml.safe_load(f)
            if data and "system_prompt" in data:
                return data["system_prompt"]
        except Exception as e:
            logger.warning("Failed to load prompts.yaml: %s, using fallback", e)
    return CLASSIFICATION_SYSTEM_PROMPT


def build_system_prompt(categories: list[dict], rules: list[Rule]) -> str:
    """Build the full system prompt by injecting categories and rules."""
    template = _load_system_prompt_template()

    cat_text = "\n".join(
        f"- **{c['name']}**: {c['description']}"
        for c in categories
    )

    if rules:
        rules_text = "\n".join(
            f"- Rule ID: {r.id} | Name: {r.name}\n  Condition: {r.condition.strip()}"
            for r in rules if r.enabled
        )
    else:
        rules_text = "No custom rules defined."

    return template.format(categories=cat_text, rules=rules_text)


def build_email_batch_message(emails: list[EmailMetadata]) -> str:
    """Serialize email batch for the user message."""
    email_entries = []
    for e in emails:
        entry = (
            f"Email ID: {e.email_id}\n"
            f"From: {e.sender_name} <{e.sender_email}>\n"
            f"Subject: {e.subject}\n"
            f"Date: {e.date.isoformat()}\n"
            f"Snippet: {e.snippet}\n"
            f"Read: {e.is_read}\n"
            f"Labels: {', '.join(e.labels)}"
        )
        if e.list_unsubscribe:
            entry += f"\nList-Unsubscribe: {e.list_unsubscribe}"
        if e.body_preview:
            entry += f"\nBody Preview: {e.body_preview}"
        email_entries.append(entry)

    return (
        f"Classify these {len(emails)} emails:\n\n"
        + "\n---\n".join(email_entries)
    )
