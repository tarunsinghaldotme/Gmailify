# Gmail AI Agent — Full Implementation Prompt

> **What this is:** A complete, copy-paste-ready developer prompt to build a human-in-the-loop Gmail inbox management agent. Hand this to Claude Code, Cursor, or use it as your own build guide.

---

## PROJECT OVERVIEW

Build a Python CLI tool called `gmail-agent` that scans a user's Gmail inbox, classifies emails using AWS Bedrock (Claude), and presents interactive recommendations for cleanup — all requiring user confirmation before any action is taken.

**Core principle: Scan → Recommend → Confirm → Act**

The agent NEVER takes autonomous action. It analyzes, groups, recommends, and waits for explicit user approval. Deletion, unsubscribe, labeling — everything goes through the user.

---

## TECH STACK

```
Python 3.11+
google-api-python-client    # Gmail API
google-auth-oauthlib        # OAuth 2.0 flow
boto3                       # AWS Bedrock
pydantic >= 2.0             # Data models + validation
typer                       # CLI framework
rich                        # Terminal UI (tables, progress, colors)
pyyaml                      # Config files
requests                    # Hitting unsubscribe URLs
sqlite3                     # stdlib — state management
```

---

## PROJECT STRUCTURE

```
gmail-agent/
├── gmail_agent/
│   ├── __init__.py
│   ├── cli.py                 # Typer CLI — all commands defined here
│   ├── gmail_client.py        # Gmail API wrapper
│   ├── classifier.py          # AWS Bedrock Claude integration
│   ├── recommendation.py      # Groups emails into actionable buckets
│   ├── interactive.py         # Rich TUI — interactive review/approval flow
│   ├── unsubscribe.py         # List-Unsubscribe handler + browser fallback
│   ├── action_executor.py     # Executes ONLY user-approved actions
│   ├── rules_engine.py        # Loads + injects YAML rules into prompt
│   ├── sender_analysis.py     # Tracks sender patterns over time
│   ├── state.py               # SQLite operations
│   ├── models.py              # Pydantic models
│   ├── prompts.py             # All LLM prompt templates
│   └── config.py              # Loads config.yaml + rules.yaml
├── config/
│   ├── config.yaml            # Default settings
│   ├── rules.yaml             # User rules + VIP list
│   └── prompts.yaml           # Versioned prompt templates
├── tests/
│   ├── test_classifier.py
│   ├── test_recommendation.py
│   ├── test_gmail_client.py
│   └── test_rules_engine.py
├── setup.py
├── pyproject.toml
└── README.md
```

**User data directory:** `~/.gmail-agent/`
```
~/.gmail-agent/
├── config.yaml               # User's copy of config (created on `init`)
├── rules.yaml                # User's custom rules
├── agent.db                  # SQLite database
└── credentials/
    ├── client_secret.json     # Google OAuth client credentials
    └── token.json             # OAuth refresh/access tokens (chmod 600)
```

---

## MODULE-BY-MODULE IMPLEMENTATION

---

### 1. `models.py` — Data Models

```python
from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum
from datetime import datetime

class SenderType(str, Enum):
    HUMAN = "human"
    AUTOMATED = "automated"
    MARKETING = "marketing"
    TRANSACTIONAL = "transactional"

class ActionType(str, Enum):
    LABEL = "label"
    ARCHIVE = "archive"
    DELETE = "delete"
    STAR = "star"
    MARK_READ = "mark_read"
    UNSUBSCRIBE = "unsubscribe"

class SafetyLevel(str, Enum):
    LOW = "low"       # label, star, mark_read
    MEDIUM = "medium"  # archive
    HIGH = "high"      # delete, unsubscribe

class EmailMetadata(BaseModel):
    """Extracted from Gmail API — this is what we pass to the LLM."""
    email_id: str
    thread_id: str
    sender_email: str
    sender_name: str
    subject: str
    snippet: str                          # First ~160 chars from Gmail
    date: datetime
    labels: list[str]                     # Gmail label IDs
    is_read: bool
    has_attachments: bool
    list_unsubscribe: Optional[str] = None  # List-Unsubscribe header value
    body_preview: Optional[str] = None      # First 500 chars if needed

class EmailClassification(BaseModel):
    """Returned by Bedrock Claude for each email."""
    email_id: str
    category: str
    importance: int = Field(ge=1, le=5)   # 1=ignore, 5=critical
    action_required: bool
    junk_score: float = Field(ge=0.0, le=1.0)
    expired: bool                          # Time-sensitive and past date?
    sender_type: SenderType
    is_subscription: bool
    reasoning: str                         # 1-sentence explanation

class RuleAction(BaseModel):
    label: Optional[str] = None
    archive: bool = False
    star: bool = False
    mark_read: bool = False
    importance_override: Optional[int] = None
    junk_score_override: Optional[float] = None
    never_delete: bool = False

class Rule(BaseModel):
    id: str
    name: str
    condition: str                         # Natural language condition
    action: RuleAction
    priority: int = 10
    enabled: bool = True

class RecommendationGroup(BaseModel):
    """A group of emails with a suggested action."""
    group_id: str
    title: str                             # e.g., "TechCrunch Daily (23 emails)"
    description: str                       # Why this is recommended
    emails: list[EmailMetadata]
    classifications: list[EmailClassification]
    suggested_action: ActionType
    safety_level: SafetyLevel
    sender_key: Optional[str] = None       # Grouping key (sender email)

class ActionRecord(BaseModel):
    """Logged to SQLite after execution."""
    run_id: str
    email_id: str
    action_type: ActionType
    action_detail: Optional[str] = None    # Label name, unsub URL, etc.
    executed_at: datetime
```

---

### 2. `config.py` — Configuration Loader

Load from `~/.gmail-agent/config.yaml` with fallback to bundled defaults.

```yaml
# config/config.yaml — DEFAULT CONFIGURATION
bedrock:
  region: us-east-1
  model_primary: anthropic.claude-sonnet-4-20250514
  model_fast: anthropic.claude-haiku-4-20250901
  batch_size: 12                    # Emails per Bedrock call
  max_parallel_batches: 4           # Concurrent Bedrock calls
  temperature: 0.1                  # Low temp for consistent classification

classification:
  confidence_threshold: 0.7         # Below this → "Needs Review"
  junk_threshold: 0.8               # Above this → suggest deletion
  importance_attention_threshold: 4  # >= this → surface as "needs attention"
  use_body_preview: false           # Set true if snippet isn't enough
  body_preview_length: 500

gmail:
  label_prefix: "AI/"              # All agent labels start with this
  default_scan_limit: 200
  inactive_sender_days: 90          # Sender with 0 opens in N days = inactive
  scopes:
    - "https://www.googleapis.com/auth/gmail.readonly"
    - "https://www.googleapis.com/auth/gmail.labels"
    - "https://www.googleapis.com/auth/gmail.modify"

categories:
  - name: Finance
    description: "Bank statements, invoices, payments, tax docs, receipts"
    label: "AI/Finance"
  - name: Work
    description: "Work domain emails, project updates, meeting invites, Jira/Slack notifications"
    label: "AI/Work"
  - name: Newsletters
    description: "Subscribed content, digests, weekly roundups, RSS-style emails"
    label: "AI/Newsletters"
  - name: Shopping
    description: "Order confirmations, shipping/delivery updates, purchase receipts"
    label: "AI/Shopping"
  - name: Notifications
    description: "App alerts, 2FA/OTP codes, service notices, password resets"
    label: "AI/Notifications"
  - name: Social
    description: "Social media notifications, friend requests, event invites, community updates"
    label: "AI/Social"
  - name: Travel
    description: "Flight confirmations, hotel bookings, itineraries, travel alerts"
    label: "AI/Travel"
  - name: Promotions
    description: "Marketing emails, sales offers, coupons, unsolicited commercial"
    label: "AI/Promotions"
  - name: Personal
    description: "From known contacts, personal conversations, family/friends"
    label: "AI/Personal"
  - name: Urgent
    description: "Time-sensitive, deadline mentions, requires immediate action"
    label: "AI/Urgent"

safety:
  require_confirmation: always       # always | high_only
  delete_to_trash: true              # NEVER set to false
  log_all_actions: true
  protected_labels:
    - STARRED
    - IMPORTANT
```

```yaml
# config/rules.yaml — DEFAULT RULES
vip_contacts:
  - "boss@company.com"
  # Add your important contacts here
  # Supports wildcards: "*@importantclient.com"

rules:
  - id: r_default_001
    name: "Protect financial emails"
    condition: |
      Email is from a bank, credit card company, payment processor,
      tax authority, or insurance company. Also matches if the email
      contains an invoice, receipt, or payment confirmation.
    action:
      never_delete: true
      label: "AI/Finance"
    priority: 1
    enabled: true

  - id: r_default_002
    name: "Flag expired OTP/2FA codes"
    condition: |
      Email contains a one-time password, verification code, 2FA code,
      or login confirmation that is more than 24 hours old.
    action:
      junk_score_override: 0.95
    priority: 5
    enabled: true

  - id: r_default_003
    name: "Flag delivered packages"
    condition: |
      Shipping notification where the package has already been delivered,
      or a delivery confirmation email.
    action:
      junk_score_override: 0.7
    priority: 5
    enabled: true
```

The config loader should:
- On `gmail-agent init`, copy default configs to `~/.gmail-agent/`
- Always load user config from `~/.gmail-agent/` if it exists
- Deep-merge user config over defaults (user values override defaults)
- Validate with Pydantic

---

### 3. `gmail_client.py` — Gmail API Wrapper

This module handles ALL Gmail API interactions.

**Key methods:**

```python
class GmailClient:
    def __init__(self, credentials_dir: str):
        """Initialize with OAuth credentials from ~/.gmail-agent/credentials/"""

    def authenticate(self) -> None:
        """
        Run OAuth flow if no token exists.
        - Uses InstalledAppFlow for desktop OAuth
        - Saves token to credentials_dir/token.json
        - Set file permissions to 0o600
        - Auto-refreshes expired access tokens using saved refresh token
        """

    def fetch_emails(
        self,
        query: str = "is:inbox",
        limit: int = 200,
        include_body: bool = False,
        body_length: int = 500,
    ) -> list[EmailMetadata]:
        """
        Fetch emails matching query.

        Implementation:
        1. Call messages.list(q=query, maxResults=limit)
        2. Batch-fetch message details using messages.get(format='metadata')
        3. Extract headers: From, Subject, Date, List-Unsubscribe
        4. If include_body=True, fetch with format='full' and extract
           first body_length chars from text/plain part
        5. Build EmailMetadata for each

        Handle pagination if limit > 500 (Gmail returns max 500 per page).
        Use exponential backoff for rate limiting (google-api-python-client
        has built-in retry, but add custom backoff for 429s).
        """

    def fetch_email_body(self, email_id: str, length: int = 500) -> str:
        """Fetch body preview for a single email when snippet isn't enough."""

    def get_or_create_label(self, label_name: str) -> str:
        """
        Get label ID by name, or create it if it doesn't exist.
        Handles nested labels (e.g., "AI/Finance" creates "AI" parent if needed).
        Returns the label ID.
        """

    def batch_modify(
        self,
        email_ids: list[str],
        add_labels: list[str] = None,
        remove_labels: list[str] = None,
    ) -> None:
        """
        Batch modify up to 1000 emails in a single API call.
        Uses messages.batchModify endpoint.

        For labeling: add_labels = [label_id]
        For archiving: remove_labels = ["INBOX"]
        For starring: add_labels = ["STARRED"]
        For mark-read: remove_labels = ["UNREAD"]
        """

    def batch_trash(self, email_ids: list[str]) -> None:
        """
        Move emails to Trash (NOT permanent delete).
        Uses messages.batchModify with add_labels=["TRASH"].

        NEVER use messages.delete — that's permanent and unrecoverable.
        Trash auto-purges after 30 days, giving the user a recovery window.
        """

    def batch_untrash(self, email_ids: list[str]) -> None:
        """Restore emails from Trash. Used by the 'undo' command."""

    def get_all_labels(self) -> dict[str, str]:
        """Return {label_name: label_id} mapping for all labels."""
```

**Gmail API query examples:**
```
is:inbox is:unread                    # Unread inbox emails
is:inbox                              # All inbox emails
is:inbox after:2026/01/01             # After specific date
is:inbox from:techcrunch.com          # From specific sender
-label:AI-processed is:inbox          # Not yet processed by agent
```

**Important implementation notes:**
- `List-Unsubscribe` header: Extract from message headers. It can be a URL (`<https://...>`) or mailto (`<mailto:unsub@...>`). Parse both formats.
- Gmail labels are hierarchical using `/` separator. "AI/Finance" appears as a nested label in Gmail UI.
- `messages.batchModify` accepts up to 1000 email IDs. Chunk larger lists.
- Always use `format='metadata'` for listing (5 quota units per call vs. 20 for 'full'). Only fetch body when specifically needed.

---

### 4. `classifier.py` — Bedrock Claude Integration

This is the brain of the agent. Uses AWS Bedrock to classify emails across multiple dimensions.

```python
class EmailClassifier:
    def __init__(self, config: dict):
        """
        Initialize Bedrock client.
        Uses boto3 with standard AWS credential chain:
        ~/.aws/credentials → env vars → IAM role
        """
        self.client = boto3.client(
            "bedrock-runtime",
            region_name=config["bedrock"]["region"]
        )
        self.model_id = config["bedrock"]["model_primary"]
        self.batch_size = config["bedrock"]["batch_size"]

    def classify_batch(
        self,
        emails: list[EmailMetadata],
        categories: list[dict],
        rules: list[Rule],
    ) -> list[EmailClassification]:
        """
        Classify a batch of emails using Bedrock Claude.

        Implementation:
        1. Build the system prompt with categories + rules
        2. Build user message with email batch (serialize to JSON)
        3. Call Bedrock InvokeModel with tool_use for structured output
        4. Parse response into EmailClassification objects
        5. Apply rule overrides (importance_override, junk_score_override, never_delete)
        """

    def classify_all(
        self,
        emails: list[EmailMetadata],
        categories: list[dict],
        rules: list[Rule],
        max_parallel: int = 4,
    ) -> list[EmailClassification]:
        """
        Classify all emails with parallel batching.

        1. Split emails into batches of self.batch_size
        2. Use concurrent.futures.ThreadPoolExecutor(max_workers=max_parallel)
        3. Submit all batches concurrently
        4. Collect results, flatten into single list
        5. Show Rich progress bar during processing
        """
```

**CRITICAL: The Bedrock Call Implementation**

```python
def _invoke_bedrock(self, system_prompt: str, user_message: str) -> dict:
    """
    Call Bedrock Claude with tool_use for structured output.

    Use the Converse API (bedrock-runtime.converse), NOT the legacy
    invoke_model API. Converse handles tool_use natively.
    """
    response = self.client.converse(
        modelId=self.model_id,
        messages=[
            {"role": "user", "content": [{"text": user_message}]}
        ],
        system=[{"text": system_prompt}],
        toolConfig={
            "tools": [{
                "toolSpec": {
                    "name": "classify_emails",
                    "description": "Classify a batch of emails",
                    "inputSchema": {
                        "json": {
                            "type": "object",
                            "properties": {
                                "classifications": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "email_id": {"type": "string"},
                                            "category": {"type": "string"},
                                            "importance": {
                                                "type": "integer",
                                                "minimum": 1,
                                                "maximum": 5
                                            },
                                            "action_required": {"type": "boolean"},
                                            "junk_score": {
                                                "type": "number",
                                                "minimum": 0.0,
                                                "maximum": 1.0
                                            },
                                            "expired": {"type": "boolean"},
                                            "sender_type": {
                                                "type": "string",
                                                "enum": ["human", "automated",
                                                         "marketing", "transactional"]
                                            },
                                            "is_subscription": {"type": "boolean"},
                                            "matched_rules": {
                                                "type": "array",
                                                "items": {"type": "string"}
                                            },
                                            "reasoning": {"type": "string"}
                                        },
                                        "required": [
                                            "email_id", "category", "importance",
                                            "action_required", "junk_score", "expired",
                                            "sender_type", "is_subscription", "reasoning"
                                        ]
                                    }
                                }
                            },
                            "required": ["classifications"]
                        }
                    }
                }
            }],
            "toolChoice": {"tool": {"name": "classify_emails"}}
        },
        inferenceConfig={
            "temperature": 0.1,
            "maxTokens": 4096
        }
    )

    # Extract tool_use result from response
    tool_use_block = next(
        block for block in response["output"]["message"]["content"]
        if "toolUse" in block
    )
    return tool_use_block["toolUse"]["input"]
```

---

### 5. `prompts.py` — LLM Prompt Templates

**THE CLASSIFICATION SYSTEM PROMPT:**

```python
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
→ category: Shopping, importance: 1, action_required: false, junk_score: 0.75, expired: true, sender_type: transactional, is_subscription: false, reasoning: "Delivery confirmation for an already-received package."

Email: From: john.smith@company.com | Subject: "Re: Q1 Budget Review - need your input by Friday"
→ category: Work, importance: 5, action_required: true, junk_score: 0.0, expired: false, sender_type: human, is_subscription: false, reasoning: "Direct request from colleague with a deadline."

Email: From: newsletter@techcrunch.com | Subject: "TechCrunch Daily: AI Roundup"
→ category: Newsletters, importance: 1, action_required: false, junk_score: 0.3, expired: false, sender_type: automated, is_subscription: true, reasoning: "Daily newsletter digest, subscribed content."

Now classify the following batch of emails. Return the result using the classify_emails tool."""


def build_system_prompt(categories: list[dict], rules: list[Rule]) -> str:
    """Build the full system prompt by injecting categories and rules."""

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

    return CLASSIFICATION_SYSTEM_PROMPT.format(
        categories=cat_text,
        rules=rules_text
    )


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
```

---

### 6. `recommendation.py` — Recommendation Engine

Pure Python logic. No LLM call. Groups classified emails into actionable recommendations.

```python
class RecommendationEngine:
    def __init__(self, config: dict):
        self.junk_threshold = config["classification"]["junk_threshold"]
        self.attention_threshold = config["classification"]["importance_attention_threshold"]
        self.inactive_days = config["gmail"]["inactive_sender_days"]

    def build_recommendations(
        self,
        emails: list[EmailMetadata],
        classifications: list[EmailClassification],
        sender_stats: dict,   # from sender_analysis.py
        vip_contacts: list[str],
    ) -> list[RecommendationGroup]:
        """
        Build grouped, actionable recommendations.

        Process order:
        1. Merge emails with their classifications
        2. Apply VIP protection (never recommend delete/archive for VIP senders)
        3. Group into recommendation buckets (see below)
        4. Sort: attention-required first, then by group size descending

        Return list of RecommendationGroup objects.
        """

    def _build_attention_group(self, ...) -> Optional[RecommendationGroup]:
        """
        ATTENTION REQUIRED
        Trigger: importance >= 4 OR action_required == True
        Action: Surface to user (no automated action, just highlight)

        Group by: individual emails (no sender grouping — each one matters)
        """

    def _build_dead_newsletter_groups(self, ...) -> list[RecommendationGroup]:
        """
        DEAD NEWSLETTERS
        Trigger: is_subscription=True AND sender has 3+ emails AND
                 sender open_rate < 10% over inactive_sender_days
        Action: Suggest unsubscribe + delete

        Group by: sender (one group per newsletter sender)
        Title: "TechCrunch Daily (23 emails, never opened)"
        """

    def _build_junk_groups(self, ...) -> list[RecommendationGroup]:
        """
        LIKELY JUNK
        Trigger: junk_score >= junk_threshold AND sender_type in [marketing, automated]
                 AND NOT protected by never_delete rule AND NOT from VIP
        Action: Suggest bulk delete

        Group by: sender first, then lump remaining into "Other junk"
        """

    def _build_expired_group(self, ...) -> Optional[RecommendationGroup]:
        """
        EXPIRED CONTENT
        Trigger: expired == True
        Action: Suggest delete

        Includes: old OTPs, delivered packages, past events, expired coupons
        Group as single bucket with sub-groups by type
        """

    def _build_category_groups(self, ...) -> list[RecommendationGroup]:
        """
        CATEGORY LABELING
        Trigger: 3+ emails in same category that don't already have the AI/ label
        Action: Suggest apply label

        Group by: category
        Title: "89 Work emails → Label as AI/Work"
        """

    def _build_inactive_sender_groups(self, ...) -> list[RecommendationGroup]:
        """
        INACTIVE SENDERS
        Trigger: Sender has 10+ emails in inbox AND 0% open rate in 90 days
                 AND sender_type != human AND NOT VIP
        Action: Suggest unsubscribe + delete all

        Group by: sender
        Title: "ProductHunt (34 emails, 0% opened in 90 days)"
        """
```

**Recommendation priority order (how they're displayed to the user):**
1. Attention Required (importance >= 4)
2. Dead Newsletters (unsub candidates)
3. Inactive Senders
4. Junk Pile (high junk_score)
5. Expired Content
6. Category Labeling

---

### 7. `interactive.py` — Rich Terminal UI

This is the user-facing interactive review experience. Uses the `rich` library for beautiful terminal output.

```python
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.progress import Progress

class InteractiveReview:
    def __init__(self, console: Console):
        self.console = console

    def show_scan_report(
        self,
        recommendations: list[RecommendationGroup],
        total_emails: int,
        scan_time: float,
        cost_estimate: float,
    ) -> None:
        """
        Display the main scan report dashboard.

        Show:
        - Category breakdown with bar chart
        - Numbered list of recommendations
        - Total stats (emails scanned, time, cost)

        Then enter interactive loop where user types a number
        to drill into a recommendation.
        """

    def review_recommendation(
        self, group: RecommendationGroup
    ) -> dict:
        """
        Show detailed view of a recommendation group.
        Return user's decision.

        Display:
        - Group title + description
        - Emails grouped by sender with counts
        - For each sender sub-group: latest email subject, open history
        - Available actions based on safety level

        For HIGH safety actions (delete, unsubscribe):
        - Show full email list (subject, sender, date)
        - Require explicit "yes" confirmation
        - Allow per-sender selection (e.g., "delete Group A and C but not B")

        Returns:
        {
            "action": ActionType,
            "email_ids": [list of confirmed email IDs],
            "sub_actions": {
                "sender@email.com": ActionType,  # per-sender overrides
            }
        }
        """

    def show_action_summary(
        self, actions_taken: list[ActionRecord]
    ) -> None:
        """
        After execution, show what was done.
        Include the run_id for undo reference.
        """

    def show_undo_preview(
        self, run_id: str, actions: list[ActionRecord]
    ) -> bool:
        """
        Show what an undo would reverse. Return True if user confirms.
        """
```

**Key UX patterns:**

The interactive flow should work like this:
```
1. Show dashboard → user types number
2. Show recommendation detail → user picks action
3. If HIGH safety → show full list → ask "are you sure? [y/N]"
4. Execute → show summary
5. Return to dashboard (or exit)
```

For the Rich UI:
- Use `rich.table.Table` for email listings with columns: Sender, Subject, Date, Category
- Use `rich.panel.Panel` for recommendation summaries
- Use `rich.progress.Progress` during classification (shows batches being processed)
- Color code by safety level: GREEN for LOW, YELLOW for MEDIUM, RED for HIGH
- Use `rich.prompt.Confirm` for deletion confirmations

---

### 8. `unsubscribe.py` — Unsubscribe Handler

```python
class UnsubscribeHandler:
    def __init__(self):
        pass

    def extract_unsubscribe_info(
        self, email: EmailMetadata
    ) -> dict:
        """
        Extract unsubscribe method from email.

        Check in order:
        1. List-Unsubscribe header (RFC 2369)
           - Can be URL: <https://example.com/unsub?id=123>
           - Can be mailto: <mailto:unsub@example.com?subject=unsubscribe>
           - Can be both (comma separated)
        2. List-Unsubscribe-Post header (RFC 8058)
           - If present with "List-Unsubscribe=One-Click", supports one-click unsub

        Returns:
        {
            "method": "one_click" | "url" | "mailto" | "browser" | "none",
            "url": "https://...",              # If URL available
            "mailto": "unsub@...",             # If mailto available
            "one_click_supported": True/False,  # RFC 8058
        }
        """

    def unsubscribe_one_click(self, url: str, post_body: str = "List-Unsubscribe=One-Click") -> bool:
        """
        RFC 8058 one-click unsubscribe.
        Send POST request to the URL with the specified body.
        Returns True if successful (2xx response).
        """

    def unsubscribe_via_url(self, url: str) -> None:
        """
        Open unsubscribe URL in user's default browser.
        Uses webbrowser.open(url).
        User completes the process manually.
        """

    def batch_unsubscribe(
        self,
        emails: list[EmailMetadata],
    ) -> dict:
        """
        Process unsubscribe for a batch of emails (one per unique sender).

        1. Deduplicate by sender (only unsub once per sender)
        2. For each sender, try one-click first
        3. If one-click fails or unavailable, open in browser
        4. Return summary:
           {
               "one_click_success": ["sender1@...", "sender2@..."],
               "opened_in_browser": ["sender3@..."],
               "no_unsub_found": ["sender4@..."],
           }
        """
```

---

### 9. `action_executor.py` — Executes Approved Actions

```python
class ActionExecutor:
    def __init__(self, gmail_client: GmailClient, state: StateManager):
        self.gmail = gmail_client
        self.state = state

    def execute(
        self,
        run_id: str,
        approved_actions: list[dict],   # From interactive.py review
    ) -> list[ActionRecord]:
        """
        Execute ONLY user-approved actions.

        For each approved action:
        1. Validate the action is safe (check protected labels, VIP, never_delete)
        2. Execute via Gmail API (batch where possible)
        3. Log to SQLite action_log
        4. Return list of ActionRecords

        Execution order:
        - Labels first (non-destructive)
        - Stars and mark-read
        - Archives
        - Unsubscribes (may open browser)
        - Deletes LAST (most destructive)

        If any batch fails, log the error but continue with remaining actions.
        Never leave the system in a half-executed state without logging.
        """

    def undo_run(self, run_id: str) -> list[ActionRecord]:
        """
        Reverse all actions from a specific run.

        Reversal mapping:
        - label → remove label
        - archive → move back to inbox (add INBOX label)
        - delete → untrash
        - star → unstar
        - mark_read → mark_unread
        - unsubscribe → CANNOT undo (log warning)

        Mark each action_log entry as undone=True.
        """
```

---

### 10. `sender_analysis.py` — Sender Reputation

```python
class SenderAnalyzer:
    def __init__(self, state: StateManager):
        self.state = state

    def update_sender_stats(
        self, emails: list[EmailMetadata]
    ) -> None:
        """
        Update sender_stats table based on fetched emails.

        For each unique sender:
        - Increment total_emails
        - Count read vs unread (is_read flag)
        - Update last_seen date
        """

    def get_sender_stats(self) -> dict[str, dict]:
        """
        Return sender statistics.
        {
            "sender@email.com": {
                "name": "TechCrunch",
                "total_emails": 45,
                "emails_opened": 2,
                "open_rate": 0.044,
                "emails_replied": 0,
                "last_seen": "2026-02-20",
                "is_vip": False,
                "days_since_last_open": 67,
            }
        }
        """

    def get_inactive_senders(
        self, min_emails: int = 10, inactive_days: int = 90
    ) -> list[dict]:
        """
        Return senders with 0% open rate over inactive_days
        and at least min_emails total emails.
        These are prime unsubscribe candidates.
        """
```

---

### 11. `state.py` — SQLite State Manager

```python
class StateManager:
    def __init__(self, db_path: str = "~/.gmail-agent/agent.db"):
        """
        Initialize SQLite connection.
        Create tables if they don't exist.
        """

    def init_db(self) -> None:
        """Create all tables. See schema below."""

    # --- Processed Emails ---
    def is_processed(self, email_id: str) -> bool:
        """Check if email was already classified in a previous run."""

    def save_classifications(
        self, classifications: list[EmailClassification]
    ) -> None:
        """Bulk insert classification results."""

    # --- Sender Stats ---
    def get_sender_stats(self, sender_email: str) -> Optional[dict]:
    def upsert_sender_stats(self, sender_email: str, stats: dict) -> None:

    # --- Action Log ---
    def log_action(self, record: ActionRecord) -> None:
    def get_run_actions(self, run_id: str) -> list[ActionRecord]:
    def mark_action_undone(self, action_id: int) -> None:

    # --- Runs ---
    def start_run(self, run_id: str, model: str) -> None:
    def complete_run(self, run_id: str, emails_scanned: int,
                     actions_taken: int, cost: float) -> None:
    def get_recent_runs(self, limit: int = 20) -> list[dict]:

    # --- Cleanup ---
    def purge_old_data(self, days: int = 90) -> None:
        """Delete processed_emails older than N days."""
```

**SQLite Schema:**
```sql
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

CREATE INDEX IF NOT EXISTS idx_processed_sender ON processed_emails(sender);
CREATE INDEX IF NOT EXISTS idx_action_log_run ON action_log(run_id);
CREATE INDEX IF NOT EXISTS idx_processed_date ON processed_emails(processed_at);
```

---

### 12. `cli.py` — CLI Commands

```python
import typer
from rich.console import Console

app = typer.Typer(name="gmail-agent", help="AI-powered Gmail inbox manager")
console = Console()

@app.command()
def init():
    """First-time setup wizard.

    1. Create ~/.gmail-agent/ directory
    2. Copy default config.yaml and rules.yaml
    3. Prompt user to place client_secret.json in credentials/
    4. Run OAuth flow to get initial token
    5. Verify Bedrock access (test InvokeModel call)
    6. Run a mini scan (10 emails) to verify everything works
    """

@app.command()
def auth():
    """Re-authenticate with Gmail. Refreshes OAuth tokens."""

@app.command()
def scan(
    unread: bool = typer.Option(True, help="Only unread emails"),
    all_mail: bool = typer.Option(False, "--all", help="All inbox emails"),
    after: str = typer.Option(None, help="After date (YYYY-MM-DD)"),
    limit: int = typer.Option(200, help="Max emails to scan"),
    model: str = typer.Option("sonnet", help="Model: sonnet or haiku"),
):
    """Scan inbox and present interactive recommendations.

    This is the main command. Flow:
    1. Fetch emails from Gmail
    2. Filter out already-processed (check SQLite)
    3. Classify with Bedrock (show progress bar)
    4. Update sender stats
    5. Build recommendations
    6. Show interactive dashboard
    7. Process user decisions
    8. Execute approved actions
    9. Log results
    """

@app.command(name="clean-newsletters")
def clean_newsletters(
    limit: int = typer.Option(500, help="Max emails to scan"),
):
    """Focus scan on newsletter cleanup only.

    Fetches all emails, but only shows newsletter-related
    recommendations (dead newsletters, inactive senders).
    """

@app.command(name="find-junk")
def find_junk(
    limit: int = typer.Option(500, help="Max emails to scan"),
):
    """Show likely-junk emails for bulk deletion."""

@app.command()
def attention():
    """Show emails that need your attention (importance >= 4)."""

@app.command(name="label-inbox")
def label_inbox(
    limit: int = typer.Option(200, help="Max emails"),
):
    """Categorize and label emails only (no delete/archive suggestions)."""

@app.command()
def rules(
    action: str = typer.Argument(help="list | add | test | toggle"),
    rule_id: str = typer.Argument(None, help="Rule ID for test/toggle"),
):
    """Manage custom rules."""

@app.command()
def history(
    limit: int = typer.Option(20, help="Number of recent runs"),
):
    """Show past scan results and actions taken."""

@app.command()
def undo(
    run_id: str = typer.Argument(help="Run ID to undo"),
):
    """Undo all actions from a specific run.

    Shows what will be reversed and asks for confirmation.
    """

@app.command()
def stats():
    """Show category distribution and sender stats over time."""

if __name__ == "__main__":
    app()
```

---

## SECURITY CHECKLIST

- [ ] Gmail OAuth tokens stored at `~/.gmail-agent/credentials/token.json` with `chmod 600`
- [ ] `client_secret.json` also `chmod 600`
- [ ] AWS credentials via standard `~/.aws/credentials` — NEVER stored in the project
- [ ] IAM policy: ONLY `bedrock:InvokeModel` on the specific model ARN
- [ ] Gmail scopes: only `readonly`, `labels`, `modify` — NOT `compose` or `send`
- [ ] Email body/subject NEVER written to SQLite — only metadata (email_id, sender, category)
- [ ] All deletions go to Trash (30-day recovery), NEVER `messages.delete` (permanent)
- [ ] `~/.gmail-agent/` added to global `.gitignore`
- [ ] VIP contacts and `never_delete` rules are checked BEFORE presenting delete recommendations
- [ ] Protected labels (STARRED, IMPORTANT) are never suggested for deletion
- [ ] Every action logged to `action_log` table for audit and undo capability

---

## TESTING STRATEGY

```
tests/
├── test_classifier.py         # Mock Bedrock responses, verify parsing
├── test_recommendation.py     # Test grouping logic with fixture data
├── test_gmail_client.py       # Mock Gmail API, verify batch operations
├── test_rules_engine.py       # Test rule loading and override application
├── test_unsubscribe.py        # Test header parsing, URL extraction
├── test_action_executor.py    # Test execution order, undo logic
├── test_state.py              # SQLite operations
└── fixtures/
    ├── sample_emails.json     # 50 diverse email fixtures
    ├── sample_classifications.json
    └── sample_rules.yaml
```

**Key test scenarios:**
1. VIP contact email should NEVER appear in delete/junk recommendations
2. Financial email with `never_delete=true` rule should be protected
3. Undo should reverse all actions from a run correctly
4. Batch size splitting should handle edge cases (1 email, 100 emails, empty batch)
5. Bedrock timeout/error should not crash — log error, skip batch, continue
6. Gmail rate limiting should trigger backoff, not failure
7. Duplicate email IDs across runs should be deduplicated
8. Unsubscribe header parsing should handle all RFC 2369 formats

---

## BUILD ORDER (Phase by Phase)

**Phase 1: Foundation (3-4 days)**
```
models.py → config.py → state.py → gmail_client.py → cli.py (init + auth)
```
Test: `gmail-agent init`, authenticate, fetch 50 emails, print metadata.

**Phase 2: Classification (3-4 days)**
```
prompts.py → classifier.py → rules_engine.py
```
Test: Classify 100 emails, print results as JSON. Verify accuracy manually.

**Phase 3: Recommendations (2-3 days)**
```
sender_analysis.py → recommendation.py
```
Test: Feed classified emails into recommendation engine, print groups.

**Phase 4: Interactive TUI (3-4 days)**
```
interactive.py → action_executor.py → wire up cli.py scan command
```
Test: Full `gmail-agent scan` flow with real inbox.

**Phase 5: Unsubscribe + Undo (2-3 days)**
```
unsubscribe.py → undo logic in action_executor.py → cli.py undo command
```
Test: Unsubscribe from a test newsletter. Undo a run.

---

## COMMON PITFALLS TO AVOID

1. **Don't fetch full email bodies by default.** Snippet + subject + sender covers 90% of classification. Body fetching should be opt-in and only for emails where snippet confidence is low.

2. **Don't hardcode the classification prompt.** Store it in prompts.yaml with a version number. You WILL iterate on it, and you need to track which version produced which results.

3. **Don't skip the tool_use schema.** Free-form JSON from Claude will eventually produce unparseable output. tool_use with a schema guarantees structure.

4. **Don't use `messages.delete`.** Always use `messages.trash`. The only difference is recoverability, and there's zero reason to permanently delete.

5. **Don't process already-processed emails.** Check SQLite first. Without dedup, running the agent twice labels everything twice.

6. **Don't make Bedrock calls synchronously.** With 500 emails at batch_size=12, that's 42 sequential calls at ~2 sec each = 84 seconds. With 4 parallel workers = 21 seconds. Use ThreadPoolExecutor.

7. **Don't skip VIP checks in recommendation engine.** If your boss's email ends up in a "suggested delete" list, trust in the tool is instantly gone.

8. **Don't forget error handling on Bedrock calls.** Bedrock can return ThrottlingException, ModelTimeoutException, or ValidationException. Catch each, log, and retry with exponential backoff (max 3 retries).

9. **Don't store email content in SQLite.** Only store metadata. Email content in a local DB is a security liability.

10. **Don't skip the undo feature.** It's the safety net that lets users trust the agent. Every action must be logged and reversible.
