"""Recommendation engine — groups classified emails into actionable buckets."""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from typing import Optional

from gmail_agent.config import AppConfig
from gmail_agent.models import (
    ActionType,
    EmailClassification,
    EmailMetadata,
    RecommendationGroup,
    SafetyLevel,
    SenderType,
)
from gmail_agent.rules_engine import RulesEngine

logger = logging.getLogger(__name__)


class RecommendationEngine:
    def __init__(self, config: AppConfig):
        self.junk_threshold = config.classification.junk_threshold
        self.attention_threshold = config.classification.importance_attention_threshold
        self.inactive_days = config.gmail.inactive_sender_days

    def build_recommendations(
        self,
        emails: list[EmailMetadata],
        classifications: list[EmailClassification],
        sender_stats: dict[str, dict],
        vip_contacts: list[str],
    ) -> list[RecommendationGroup]:
        """Build grouped, actionable recommendations.

        Process order:
        1. Merge emails with their classifications
        2. Apply VIP protection
        3. Group into recommendation buckets (priority order)
        4. Deduplicate — each email only appears in the first matching group
        """
        # Build lookup maps
        email_map = {e.email_id: e for e in emails}
        class_map = {c.email_id: c for c in classifications}

        # Merge emails with classifications
        pairs = []
        for email_id, email in email_map.items():
            classification = class_map.get(email_id)
            if classification:
                pairs.append((email, classification))

        rules_engine = RulesEngine([], vip_contacts)
        assigned: set[str] = set()  # Track which emails are already in a group
        recommendations: list[RecommendationGroup] = []

        # Build in priority order
        # 1. Attention Required
        group = self._build_attention_group(pairs, assigned)
        if group:
            recommendations.append(group)

        # 2. Dead Newsletters
        groups = self._build_dead_newsletter_groups(
            pairs, assigned, sender_stats, rules_engine
        )
        recommendations.extend(groups)

        # 3. Inactive Senders
        groups = self._build_inactive_sender_groups(
            pairs, assigned, sender_stats, rules_engine
        )
        recommendations.extend(groups)

        # 4. Junk Pile
        groups = self._build_junk_groups(pairs, assigned, rules_engine)
        recommendations.extend(groups)

        # 5. Expired Content
        group = self._build_expired_group(pairs, assigned, rules_engine)
        if group:
            recommendations.append(group)

        # 6. Category Labeling
        groups = self._build_category_groups(pairs, assigned)
        recommendations.extend(groups)

        return recommendations

    def _build_attention_group(
        self,
        pairs: list[tuple[EmailMetadata, EmailClassification]],
        assigned: set[str],
    ) -> Optional[RecommendationGroup]:
        """Attention Required: importance >= threshold OR action_required."""
        attention_emails = []
        attention_classes = []

        for email, cls in pairs:
            if email.email_id in assigned:
                continue
            if cls.importance >= self.attention_threshold or cls.action_required:
                attention_emails.append(email)
                attention_classes.append(cls)
                assigned.add(email.email_id)

        if not attention_emails:
            return None

        return RecommendationGroup(
            group_id=_gen_id(),
            title=f"Needs Your Attention ({len(attention_emails)} emails)",
            description="Emails that are important or require action from you.",
            emails=attention_emails,
            classifications=attention_classes,
            suggested_action=ActionType.STAR,
            safety_level=SafetyLevel.LOW,
        )

    def _build_dead_newsletter_groups(
        self,
        pairs: list[tuple[EmailMetadata, EmailClassification]],
        assigned: set[str],
        sender_stats: dict[str, dict],
        rules_engine: RulesEngine,
    ) -> list[RecommendationGroup]:
        """Dead Newsletters: subscriptions with low open rate."""
        # Group subscriptions by sender
        sender_groups: dict[str, list[tuple[EmailMetadata, EmailClassification]]] = defaultdict(list)

        for email, cls in pairs:
            if email.email_id in assigned:
                continue
            if cls.is_subscription and not rules_engine.is_vip(email.sender_email):
                sender_groups[email.sender_email].append((email, cls))

        groups = []
        for sender_email, sender_pairs in sender_groups.items():
            if len(sender_pairs) < 3:
                continue

            stats = sender_stats.get(sender_email, {})
            open_rate = stats.get("open_rate", 1.0)

            if open_rate >= 0.10:
                continue

            emails = [p[0] for p in sender_pairs]
            classes = [p[1] for p in sender_pairs]
            sender_name = emails[0].sender_name or sender_email
            open_pct = f"{open_rate * 100:.0f}%"

            for e in emails:
                assigned.add(e.email_id)

            groups.append(RecommendationGroup(
                group_id=_gen_id(),
                title=f"{sender_name} ({len(emails)} emails, {open_pct} opened)",
                description=f"Newsletter from {sender_name} with low engagement. Consider unsubscribing.",
                emails=emails,
                classifications=classes,
                suggested_action=ActionType.UNSUBSCRIBE,
                safety_level=SafetyLevel.HIGH,
                sender_key=sender_email,
            ))

        # Sort by email count descending
        groups.sort(key=lambda g: len(g.emails), reverse=True)
        return groups

    def _build_inactive_sender_groups(
        self,
        pairs: list[tuple[EmailMetadata, EmailClassification]],
        assigned: set[str],
        sender_stats: dict[str, dict],
        rules_engine: RulesEngine,
    ) -> list[RecommendationGroup]:
        """Inactive Senders: 10+ emails, 0% open rate in 90+ days, not human, not VIP."""
        sender_groups: dict[str, list[tuple[EmailMetadata, EmailClassification]]] = defaultdict(list)

        for email, cls in pairs:
            if email.email_id in assigned:
                continue
            if rules_engine.is_vip(email.sender_email):
                continue
            if cls.sender_type == SenderType.HUMAN:
                continue
            sender_groups[email.sender_email].append((email, cls))

        groups = []
        for sender_email, sender_pairs in sender_groups.items():
            stats = sender_stats.get(sender_email, {})
            total = stats.get("total_emails", len(sender_pairs))
            open_rate = stats.get("open_rate", 1.0)
            days = stats.get("days_since_last_open", 0)

            if total < 10 or open_rate > 0.0 or days < self.inactive_days:
                continue

            emails = [p[0] for p in sender_pairs]
            classes = [p[1] for p in sender_pairs]
            sender_name = emails[0].sender_name or sender_email

            for e in emails:
                assigned.add(e.email_id)

            groups.append(RecommendationGroup(
                group_id=_gen_id(),
                title=f"{sender_name} ({len(emails)} emails, 0% opened in {days}d)",
                description=f"Sender with zero engagement in {days} days. Consider unsubscribing.",
                emails=emails,
                classifications=classes,
                suggested_action=ActionType.UNSUBSCRIBE,
                safety_level=SafetyLevel.HIGH,
                sender_key=sender_email,
            ))

        groups.sort(key=lambda g: len(g.emails), reverse=True)
        return groups

    def _build_junk_groups(
        self,
        pairs: list[tuple[EmailMetadata, EmailClassification]],
        assigned: set[str],
        rules_engine: RulesEngine,
    ) -> list[RecommendationGroup]:
        """Junk Pile: high junk_score, marketing/automated senders, not VIP, not never_delete."""
        sender_groups: dict[str, list[tuple[EmailMetadata, EmailClassification]]] = defaultdict(list)
        other_junk: list[tuple[EmailMetadata, EmailClassification]] = []

        for email, cls in pairs:
            if email.email_id in assigned:
                continue
            if cls.junk_score < self.junk_threshold:
                continue
            if cls.sender_type not in (SenderType.MARKETING, SenderType.AUTOMATED):
                continue
            if rules_engine.is_vip(email.sender_email):
                continue
            # Check never_delete via matched rules
            has_never_delete = any(
                r_id.startswith("r_default_001") for r_id in cls.matched_rules
            )
            if has_never_delete:
                continue

            sender_groups[email.sender_email].append((email, cls))

        groups = []
        for sender_email, sender_pairs in sender_groups.items():
            if len(sender_pairs) >= 3:
                emails = [p[0] for p in sender_pairs]
                classes = [p[1] for p in sender_pairs]
                sender_name = emails[0].sender_name or sender_email

                for e in emails:
                    assigned.add(e.email_id)

                groups.append(RecommendationGroup(
                    group_id=_gen_id(),
                    title=f"{sender_name} ({len(emails)} junk emails)",
                    description=f"Marketing/automated emails from {sender_name} with high junk score.",
                    emails=emails,
                    classifications=classes,
                    suggested_action=ActionType.DELETE,
                    safety_level=SafetyLevel.HIGH,
                    sender_key=sender_email,
                ))
            else:
                other_junk.extend(sender_pairs)

        # Lump remaining low-count senders into "Other junk"
        if other_junk:
            emails = [p[0] for p in other_junk]
            classes = [p[1] for p in other_junk]
            for e in emails:
                assigned.add(e.email_id)
            groups.append(RecommendationGroup(
                group_id=_gen_id(),
                title=f"Other Junk ({len(emails)} emails)",
                description="Assorted marketing and automated emails with high junk scores.",
                emails=emails,
                classifications=classes,
                suggested_action=ActionType.DELETE,
                safety_level=SafetyLevel.HIGH,
            ))

        groups.sort(key=lambda g: len(g.emails), reverse=True)
        return groups

    def _build_expired_group(
        self,
        pairs: list[tuple[EmailMetadata, EmailClassification]],
        assigned: set[str],
        rules_engine: RulesEngine,
    ) -> Optional[RecommendationGroup]:
        """Expired Content: OTPs, delivered packages, past events."""
        expired_emails = []
        expired_classes = []

        for email, cls in pairs:
            if email.email_id in assigned:
                continue
            if not cls.expired:
                continue
            if rules_engine.is_vip(email.sender_email):
                continue
            expired_emails.append(email)
            expired_classes.append(cls)
            assigned.add(email.email_id)

        if not expired_emails:
            return None

        # Build description with sub-groups by category
        cat_counts: dict[str, int] = defaultdict(int)
        for cls in expired_classes:
            cat_counts[cls.category] += 1
        breakdown = ", ".join(
            f"{count} {cat}" for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1])
        )

        return RecommendationGroup(
            group_id=_gen_id(),
            title=f"Expired Content ({len(expired_emails)} emails)",
            description=f"Time-sensitive content that has passed its date: {breakdown}.",
            emails=expired_emails,
            classifications=expired_classes,
            suggested_action=ActionType.DELETE,
            safety_level=SafetyLevel.HIGH,
        )

    def _build_category_groups(
        self,
        pairs: list[tuple[EmailMetadata, EmailClassification]],
        assigned: set[str],
    ) -> list[RecommendationGroup]:
        """Category Labeling: 3+ emails in same category without AI/ label."""
        cat_groups: dict[str, list[tuple[EmailMetadata, EmailClassification]]] = defaultdict(list)

        for email, cls in pairs:
            if email.email_id in assigned:
                continue
            # Check if email already has the AI/ label for this category
            expected_label = f"AI/{cls.category}"
            has_label = any(expected_label in lbl for lbl in email.labels)
            if not has_label:
                cat_groups[cls.category].append((email, cls))

        groups = []
        for category, cat_pairs in cat_groups.items():
            if len(cat_pairs) < 3:
                continue

            emails = [p[0] for p in cat_pairs]
            classes = [p[1] for p in cat_pairs]

            for e in emails:
                assigned.add(e.email_id)

            groups.append(RecommendationGroup(
                group_id=_gen_id(),
                title=f"{len(emails)} {category} emails \u2192 Label as AI/{category}",
                description=f"Categorize these {category.lower()} emails for easier filtering.",
                emails=emails,
                classifications=classes,
                suggested_action=ActionType.LABEL,
                safety_level=SafetyLevel.LOW,
            ))

        groups.sort(key=lambda g: len(g.emails), reverse=True)
        return groups


def _gen_id() -> str:
    """Generate a short unique ID for recommendation groups."""
    return f"rec_{uuid.uuid4().hex[:8]}"
