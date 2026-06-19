"""Rich terminal UI for interactive email review and approval."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from gmail_agent.models import (
    ActionRecord,
    ActionType,
    RecommendationGroup,
    SafetyLevel,
)

logger = logging.getLogger(__name__)

SAFETY_COLORS = {
    SafetyLevel.LOW: "green",
    SafetyLevel.MEDIUM: "yellow",
    SafetyLevel.HIGH: "red",
}

SAFETY_ICONS = {
    SafetyLevel.LOW: "\u2713",
    SafetyLevel.MEDIUM: "\u26a0",
    SafetyLevel.HIGH: "\u2716",
}


class InteractiveReview:
    def __init__(self, console: Console):
        self.console = console

    def show_scan_report(
        self,
        recommendations: list[RecommendationGroup],
        total_emails: int,
        scan_time: float,
        cost_estimate: float,
    ) -> list[dict]:
        """Display scan dashboard and enter interactive review loop.

        Returns list of approved action dicts.
        """
        # Header
        self.console.print()
        self.console.print(Panel(
            f"[bold]Scan Complete[/bold]\n"
            f"Emails scanned: [cyan]{total_emails}[/cyan]  |  "
            f"Time: [cyan]{scan_time:.1f}s[/cyan]  |  "
            f"Est. cost: [cyan]${cost_estimate:.4f}[/cyan]  |  "
            f"Recommendations: [cyan]{len(recommendations)}[/cyan]",
            title="Gmail AI Agent",
        ))

        if not recommendations:
            self.console.print("\n[dim]No recommendations. Your inbox looks clean![/dim]\n")
            return []

        # Category breakdown
        self._show_category_breakdown(recommendations)

        # Recommendation list
        self._show_recommendation_list(recommendations)

        # Interactive loop
        approved_actions = []
        while True:
            choice = Prompt.ask(
                "\n[bold]Enter number to review (or 'q' to quit, 'a' to apply all safe actions)[/bold]",
                default="q",
            )

            if choice.lower() == "q":
                break

            if choice.lower() == "a":
                # Apply all LOW safety actions automatically
                for rec in recommendations:
                    if rec.safety_level == SafetyLevel.LOW:
                        approved_actions.append({
                            "action": rec.suggested_action,
                            "email_ids": [e.email_id for e in rec.emails],
                            "group": rec,
                        })
                        self.console.print(
                            f"  [green]\u2713[/green] Auto-approved: {rec.title}"
                        )
                self.console.print(
                    f"\n[dim]Auto-approved {len(approved_actions)} safe actions. "
                    f"Review HIGH safety items individually.[/dim]"
                )
                continue

            try:
                idx = int(choice) - 1
                if 0 <= idx < len(recommendations):
                    result = self.review_recommendation(recommendations[idx])
                    if result:
                        approved_actions.append(result)
                else:
                    self.console.print("[red]Invalid number.[/red]")
            except ValueError:
                self.console.print("[red]Enter a number, 'a', or 'q'.[/red]")

        return approved_actions

    def _show_category_breakdown(
        self, recommendations: list[RecommendationGroup]
    ) -> None:
        """Show category breakdown table."""
        cat_counts: dict[str, int] = defaultdict(int)
        for rec in recommendations:
            for cls in rec.classifications:
                cat_counts[cls.category] += 1

        if not cat_counts:
            return

        table = Table(title="Category Breakdown", show_lines=False)
        table.add_column("Category", style="bold")
        table.add_column("Count", justify="right", style="cyan")
        table.add_column("", min_width=20)

        total = sum(cat_counts.values())
        for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
            bar_len = int((count / total) * 20) if total > 0 else 0
            bar = "\u2588" * bar_len + "\u2591" * (20 - bar_len)
            table.add_row(cat, str(count), bar)

        self.console.print(table)

    def _show_recommendation_list(
        self, recommendations: list[RecommendationGroup]
    ) -> None:
        """Show numbered recommendation list with safety indicators."""
        self.console.print("\n[bold]Recommendations:[/bold]\n")

        for i, rec in enumerate(recommendations, 1):
            color = SAFETY_COLORS[rec.safety_level]
            icon = SAFETY_ICONS[rec.safety_level]
            action_name = rec.suggested_action.value.replace("_", " ").title()
            self.console.print(
                f"  [{color}]{icon}[/{color}] "
                f"[bold]{i}.[/bold] {rec.title} "
                f"[dim]— {action_name} — {len(rec.emails)} emails[/dim]"
            )

    def review_recommendation(
        self, group: RecommendationGroup
    ) -> Optional[dict]:
        """Show detailed view and get user decision."""
        color = SAFETY_COLORS[group.safety_level]
        action_name = group.suggested_action.value.replace("_", " ").title()

        self.console.print()
        self.console.print(Panel(
            f"{group.description}\n\n"
            f"Suggested action: [{color}][bold]{action_name}[/bold][/{color}]\n"
            f"Safety level: [{color}]{group.safety_level.value.upper()}[/{color}]\n"
            f"Emails: {len(group.emails)}",
            title=group.title,
        ))

        # Show email list
        table = Table(show_lines=False)
        table.add_column("Sender", style="cyan", max_width=25)
        table.add_column("Subject", max_width=45)
        table.add_column("Date", style="dim", max_width=12)
        table.add_column("Read", justify="center", max_width=4)

        for email in group.emails[:200]:  # Cap at 20 for display
            read_icon = "\u2713" if email.is_read else "\u2022"
            table.add_row(
                (email.sender_name or email.sender_email)[:25],
                email.subject[:45],
                email.date.strftime("%m/%d"),
                read_icon,
            )

        if len(group.emails) > 20:
            table.add_row("...", f"and {len(group.emails) - 20} more", "", "")

        self.console.print(table)

        # Confirmation flow based on safety level
        if group.safety_level == SafetyLevel.HIGH:
            self.console.print(
                f"\n[{color}][bold]WARNING:[/bold] This will {action_name.lower()} "
                f"{len(group.emails)} emails.[/{color}]"
            )
            confirmed = Confirm.ask("Proceed?", default=False)
            if not confirmed:
                self.console.print("[dim]Skipped.[/dim]")
                return None
        elif group.safety_level == SafetyLevel.MEDIUM:
            confirmed = Confirm.ask(
                f"Apply {action_name.lower()} to {len(group.emails)} emails?",
                default=True,
            )
            if not confirmed:
                self.console.print("[dim]Skipped.[/dim]")
                return None
        else:
            # LOW safety — quick confirmation
            confirmed = Confirm.ask(
                f"Apply {action_name.lower()} to {len(group.emails)} emails?",
                default=True,
            )
            if not confirmed:
                return None

        return {
            "action": group.suggested_action,
            "email_ids": [e.email_id for e in group.emails],
            "group": group,
        }

    def show_action_summary(
        self, actions_taken: list[ActionRecord], run_id: str
    ) -> None:
        """Show summary of executed actions with undo hint."""
        self.console.print()

        if not actions_taken:
            self.console.print("[dim]No actions were executed.[/dim]")
            return

        # Group by action type
        by_type: dict[str, int] = defaultdict(int)
        for action in actions_taken:
            by_type[action.action_type.value] += 1

        table = Table(title="Actions Taken")
        table.add_column("Action", style="bold")
        table.add_column("Count", justify="right", style="cyan")

        for action_type, count in by_type.items():
            table.add_row(action_type.replace("_", " ").title(), str(count))

        self.console.print(table)
        self.console.print(
            f"\n[dim]Run ID: [bold]{run_id}[/bold] — "
            f"To undo: [bold]gmail-agent undo {run_id}[/bold][/dim]\n"
        )

    def show_undo_preview(
        self, run_id: str, actions: list[ActionRecord]
    ) -> bool:
        """Show what undo would reverse. Return True if user confirms."""
        self.console.print(f"\n[bold]Undo Run: {run_id}[/bold]\n")

        table = Table(title=f"Actions to Reverse ({len(actions)} total)")
        table.add_column("Action", style="bold")
        table.add_column("Email ID", style="dim")
        table.add_column("Detail")
        table.add_column("Reversible", justify="center")

        for action in actions:
            reversible = "[red]No[/red]" if action.action_type == ActionType.UNSUBSCRIBE else "[green]Yes[/green]"
            table.add_row(
                action.action_type.value.replace("_", " ").title(),
                action.email_id[:12] + "...",
                action.action_detail or "-",
                reversible,
            )

        self.console.print(table)

        unsub_count = sum(
            1 for a in actions if a.action_type == ActionType.UNSUBSCRIBE
        )
        if unsub_count > 0:
            self.console.print(
                f"\n[yellow]Note: {unsub_count} unsubscribe action(s) cannot be reversed.[/yellow]"
            )

        return Confirm.ask("\nProceed with undo?", default=False)
