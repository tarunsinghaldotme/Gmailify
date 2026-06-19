"""Rules engine for VIP protection and classification overrides."""

from __future__ import annotations

import fnmatch
import logging
from typing import Optional

from gmail_agent.models import EmailClassification, Rule, RuleAction

logger = logging.getLogger(__name__)


class RulesEngine:
    def __init__(self, rules: list[Rule], vip_contacts: list[str]):
        self.rules = rules
        self.vip_contacts = vip_contacts

    def get_enabled_rules(self) -> list[Rule]:
        """Return only enabled rules, sorted by priority (lower = higher priority)."""
        return sorted(
            [r for r in self.rules if r.enabled],
            key=lambda r: r.priority,
        )

    def get_vip_contacts(self) -> list[str]:
        """Return the VIP contacts list."""
        return self.vip_contacts

    def is_vip(self, sender_email: str) -> bool:
        """Check if sender matches VIP list. Supports wildcards like *@domain.com."""
        sender_lower = sender_email.lower()
        for pattern in self.vip_contacts:
            pattern_lower = pattern.lower()
            if fnmatch.fnmatch(sender_lower, pattern_lower):
                return True
        return False

    def get_rule_by_id(self, rule_id: str) -> Optional[Rule]:
        """Find a rule by its ID."""
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        return None

    def apply_rule_overrides(
        self, classification: EmailClassification
    ) -> EmailClassification:
        """Apply rule action overrides to a classification based on matched_rules.

        Rules are applied in priority order (lower priority number = applied last to win).
        """
        if not classification.matched_rules:
            return classification

        # Collect matched rules sorted by priority (highest priority number first,
        # so lowest priority number is applied last and wins)
        matched = []
        for rule_id in classification.matched_rules:
            rule = self.get_rule_by_id(rule_id)
            if rule and rule.enabled:
                matched.append(rule)

        # Sort by priority descending so lowest priority (highest importance) applies last
        matched.sort(key=lambda r: r.priority, reverse=True)

        # Apply overrides
        updated = classification.model_copy()
        for rule in matched:
            action = rule.action
            if action.importance_override is not None:
                updated.importance = action.importance_override
            if action.junk_score_override is not None:
                updated.junk_score = action.junk_score_override
            if action.never_delete:
                # Cap junk score to prevent deletion recommendations
                updated.junk_score = min(updated.junk_score, 0.3)

        return updated
