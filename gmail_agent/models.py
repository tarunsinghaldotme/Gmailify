"""Pydantic data models for the Gmail AI Agent."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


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
    LOW = "low"        # label, star, mark_read
    MEDIUM = "medium"  # archive
    HIGH = "high"      # delete, unsubscribe


class EmailMetadata(BaseModel):
    """Extracted from Gmail API — this is what we pass to the LLM."""

    email_id: str
    thread_id: str
    sender_email: str
    sender_name: str
    subject: str
    snippet: str
    date: datetime
    labels: list[str]
    is_read: bool
    has_attachments: bool
    list_unsubscribe: Optional[str] = None
    body_preview: Optional[str] = None


class EmailClassification(BaseModel):
    """Returned by Bedrock Claude for each email."""

    email_id: str
    category: str
    importance: int = Field(ge=1, le=5)
    action_required: bool
    junk_score: float = Field(ge=0.0, le=1.0)
    expired: bool
    sender_type: SenderType
    is_subscription: bool
    matched_rules: list[str] = Field(default_factory=list)
    reasoning: str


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
    condition: str
    action: RuleAction
    priority: int = 10
    enabled: bool = True


class RecommendationGroup(BaseModel):
    """A group of emails with a suggested action."""

    group_id: str
    title: str
    description: str
    emails: list[EmailMetadata]
    classifications: list[EmailClassification]
    suggested_action: ActionType
    safety_level: SafetyLevel
    sender_key: Optional[str] = None


class ActionRecord(BaseModel):
    """Logged to SQLite after execution."""

    run_id: str
    email_id: str
    action_type: ActionType
    action_detail: Optional[str] = None
    executed_at: datetime


class RoutingStep(BaseModel):
    """A single step in the orchestrator's routing plan."""
    agent: str  # SEARCH, ANALYSIS, ACTION, DIRECT_RESPONSE
    instruction: str
    parallel_with_previous: bool = False


class RoutingPlan(BaseModel):
    """Orchestrator's routing decision."""
    plan: str
    steps: list[RoutingStep]
    direct_response: Optional[str] = None


class AgentResult(BaseModel):
    """Result from a specialist agent's execution."""
    text: str
    tool_calls_made: int = 0
    success: bool = True
    needs_confirmation: bool = False
    confirmation_prompt: str = ""
    pending_actions: list[dict] = Field(default_factory=list)
