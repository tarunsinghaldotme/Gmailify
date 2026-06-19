"""Executes user-approved actions via Gmail API."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from gmail_agent.gmail_client import GmailClient
from gmail_agent.models import ActionRecord, ActionType, RecommendationGroup
from gmail_agent.state import StateManager

logger = logging.getLogger(__name__)


class ActionExecutor:
    def __init__(self, gmail: GmailClient, state: StateManager):
        self.gmail = gmail
        self.state = state

    def execute(
        self,
        run_id: str,
        approved_actions: list[dict],
    ) -> list[ActionRecord]:
        """Execute user-approved actions in safe order.

        Order: labels -> stars -> mark_read -> archives -> unsubscribes -> deletes
        """
        all_records: list[ActionRecord] = []

        # Sort actions by safety (labels first, deletes last)
        action_order = {
            ActionType.LABEL: 0,
            ActionType.STAR: 1,
            ActionType.MARK_READ: 2,
            ActionType.ARCHIVE: 3,
            ActionType.UNSUBSCRIBE: 4,
            ActionType.DELETE: 5,
        }

        sorted_actions = sorted(
            approved_actions,
            key=lambda a: action_order.get(a["action"], 99),
        )

        for action_dict in sorted_actions:
            action = action_dict["action"]
            email_ids = action_dict["email_ids"]
            group: Optional[RecommendationGroup] = action_dict.get("group")

            try:
                records = self._execute_single(run_id, action, email_ids, group)
                all_records.extend(records)
            except Exception as e:
                logger.error(
                    "Failed to execute %s for %d emails: %s",
                    action.value, len(email_ids), e,
                )

        return all_records

    def _execute_single(
        self,
        run_id: str,
        action: ActionType,
        email_ids: list[str],
        group: Optional[RecommendationGroup],
    ) -> list[ActionRecord]:
        """Execute a single action type for a batch of emails."""
        records = []
        now = datetime.now(timezone.utc)

        if action == ActionType.LABEL:
            # Determine label from the group's classification
            label_name = None
            if group and group.classifications:
                label_name = f"AI/{group.classifications[0].category}"

            if label_name:
                label_id = self.gmail.get_or_create_label(label_name)
                self.gmail.batch_modify(email_ids, add_labels=[label_id])
                for eid in email_ids:
                    record = ActionRecord(
                        run_id=run_id,
                        email_id=eid,
                        action_type=ActionType.LABEL,
                        action_detail=label_name,
                        executed_at=now,
                    )
                    self.state.log_action(record)
                    records.append(record)
                logger.info("Labeled %d emails as '%s'", len(email_ids), label_name)

        elif action == ActionType.STAR:
            self.gmail.batch_modify(email_ids, add_labels=["STARRED"])
            for eid in email_ids:
                record = ActionRecord(
                    run_id=run_id,
                    email_id=eid,
                    action_type=ActionType.STAR,
                    executed_at=now,
                )
                self.state.log_action(record)
                records.append(record)
            logger.info("Starred %d emails", len(email_ids))

        elif action == ActionType.MARK_READ:
            self.gmail.batch_modify(email_ids, remove_labels=["UNREAD"])
            for eid in email_ids:
                record = ActionRecord(
                    run_id=run_id,
                    email_id=eid,
                    action_type=ActionType.MARK_READ,
                    executed_at=now,
                )
                self.state.log_action(record)
                records.append(record)
            logger.info("Marked %d emails as read", len(email_ids))

        elif action == ActionType.ARCHIVE:
            self.gmail.batch_modify(email_ids, remove_labels=["INBOX"])
            for eid in email_ids:
                record = ActionRecord(
                    run_id=run_id,
                    email_id=eid,
                    action_type=ActionType.ARCHIVE,
                    executed_at=now,
                )
                self.state.log_action(record)
                records.append(record)
            logger.info("Archived %d emails", len(email_ids))

        elif action == ActionType.UNSUBSCRIBE:
            # Delegate to unsubscribe handler
            if group:
                try:
                    from gmail_agent.unsubscribe import UnsubscribeHandler
                    handler = UnsubscribeHandler()
                    result = handler.batch_unsubscribe(group.emails)
                    for eid in email_ids:
                        record = ActionRecord(
                            run_id=run_id,
                            email_id=eid,
                            action_type=ActionType.UNSUBSCRIBE,
                            action_detail=str(result),
                            executed_at=now,
                        )
                        self.state.log_action(record)
                        records.append(record)
                    logger.info("Unsubscribed from %d senders", len(result.get("one_click_success", [])))
                except ImportError:
                    logger.warning("Unsubscribe handler not available yet")

            # Also delete the emails after unsubscribing
            self.gmail.batch_trash(email_ids)
            for eid in email_ids:
                record = ActionRecord(
                    run_id=run_id,
                    email_id=eid,
                    action_type=ActionType.DELETE,
                    action_detail="post-unsubscribe cleanup",
                    executed_at=now,
                )
                self.state.log_action(record)
                records.append(record)
            logger.info("Trashed %d emails after unsubscribe", len(email_ids))

        elif action == ActionType.DELETE:
            self.gmail.batch_trash(email_ids)
            for eid in email_ids:
                record = ActionRecord(
                    run_id=run_id,
                    email_id=eid,
                    action_type=ActionType.DELETE,
                    executed_at=now,
                )
                self.state.log_action(record)
                records.append(record)
            logger.info("Trashed %d emails", len(email_ids))

        return records

    def undo_run(self, run_id: str) -> list[ActionRecord]:
        """Reverse all actions from a specific run."""
        actions = self.state.get_run_actions(run_id)
        if not actions:
            logger.warning("No actions found for run %s", run_id)
            return []

        reversed_records: list[ActionRecord] = []
        now = datetime.now(timezone.utc)

        # Group by action type for batch operations
        by_type: dict[ActionType, list[str]] = {}
        for action in actions:
            by_type.setdefault(action.action_type, []).append(action.email_id)

        for action_type, email_ids in by_type.items():
            try:
                if action_type == ActionType.LABEL:
                    # Find the label detail from the original action
                    label_actions = [a for a in actions if a.action_type == ActionType.LABEL]
                    for la in label_actions:
                        if la.action_detail:
                            label_id = self.gmail.get_or_create_label(la.action_detail)
                            self.gmail.batch_modify(
                                [la.email_id], remove_labels=[label_id]
                            )
                    logger.info("Removed labels from %d emails", len(email_ids))

                elif action_type == ActionType.ARCHIVE:
                    self.gmail.batch_modify(email_ids, add_labels=["INBOX"])
                    logger.info("Moved %d emails back to inbox", len(email_ids))

                elif action_type == ActionType.DELETE:
                    self.gmail.batch_untrash(email_ids)
                    logger.info("Untrashed %d emails", len(email_ids))

                elif action_type == ActionType.STAR:
                    self.gmail.batch_modify(email_ids, remove_labels=["STARRED"])
                    logger.info("Unstarred %d emails", len(email_ids))

                elif action_type == ActionType.MARK_READ:
                    self.gmail.batch_modify(email_ids, add_labels=["UNREAD"])
                    logger.info("Marked %d emails as unread", len(email_ids))

                elif action_type == ActionType.UNSUBSCRIBE:
                    logger.warning(
                        "Cannot undo unsubscribe for %d emails — "
                        "re-subscribe manually if needed",
                        len(email_ids),
                    )

                for eid in email_ids:
                    record = ActionRecord(
                        run_id=f"undo-{run_id}",
                        email_id=eid,
                        action_type=action_type,
                        action_detail=f"undo of {action_type.value}",
                        executed_at=now,
                    )
                    reversed_records.append(record)

            except Exception as e:
                logger.error("Failed to undo %s: %s", action_type.value, e)

        # Mark all original actions as undone
        self.state.mark_run_undone(run_id)

        return reversed_records
