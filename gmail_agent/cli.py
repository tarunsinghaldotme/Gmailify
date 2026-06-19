"""CLI commands for the Gmail AI Agent."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from gmail_agent.config import (
    APP_DIR,
    CREDENTIALS_DIR,
    init_app_dir,
    load_config,
    load_rules,
)
from gmail_agent.gmail_client import GmailClient
from gmail_agent.state import StateManager

app = typer.Typer(name="gmail-agent", help="AI-powered Gmail inbox manager")
console = Console()
logger = logging.getLogger(__name__)


def _generate_run_id() -> str:
    """Generate a human-readable run ID."""
    date = datetime.now().strftime("%Y%m%d")
    short_uuid = uuid.uuid4().hex[:4]
    return f"{date}-{short_uuid}"


def _setup_logging(verbose: bool = False) -> None:
    """Configure logging level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging")):
    """Gmail AI Agent — scan, classify, and clean your inbox."""
    _setup_logging(verbose)


@app.command()
def init():
    """First-time setup wizard."""
    console.print("\n[bold]Gmail AI Agent — Setup Wizard[/bold]\n")

    # Step 1: Create directory structure
    console.print("[dim]Step 1/5:[/dim] Creating app directory...")
    init_app_dir()
    console.print(f"  Created [cyan]{APP_DIR}[/cyan]")

    # Step 2: Check for client_secret.json
    console.print("\n[dim]Step 2/5:[/dim] Checking OAuth credentials...")
    client_secret = CREDENTIALS_DIR / "client_secret.json"
    if not client_secret.exists():
        console.print(
            f"\n  [yellow]Please place your client_secret.json file at:[/yellow]"
            f"\n  [cyan]{client_secret}[/cyan]\n"
            f"\n  Download it from the Google Cloud Console:"
            f"\n  1. Go to APIs & Services → Credentials"
            f"\n  2. Create an OAuth 2.0 Client ID (Desktop application)"
            f"\n  3. Download the JSON file"
            f"\n  4. Rename it to client_secret.json\n"
        )
        typer.confirm("Have you placed client_secret.json?", abort=True)

    if not client_secret.exists():
        console.print("[red]client_secret.json not found. Aborting.[/red]")
        raise typer.Exit(1)

    # Step 3: OAuth flow
    console.print("\n[dim]Step 3/5:[/dim] Authenticating with Gmail...")
    config = load_config()
    gmail = GmailClient(str(CREDENTIALS_DIR))
    try:
        gmail.authenticate(scopes=config.gmail.scopes)
        console.print("  [green]Gmail authentication successful![/green]")
    except Exception as e:
        console.print(f"  [red]Gmail authentication failed: {e}[/red]")
        raise typer.Exit(1)

    # Step 4: Verify Bedrock access
    console.print("\n[dim]Step 4/5:[/dim] Verifying AWS Bedrock access...")
    try:
        import os

        token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if not token:
            console.print(
                "  [yellow]AWS_BEARER_TOKEN_BEDROCK not set.[/yellow]\n"
                "  Set it before running scans:\n"
                "  [cyan]export AWS_BEARER_TOKEN_BEDROCK=your-bedrock-api-key[/cyan]"
            )
        else:
            from gmail_agent.classifier import _create_bedrock_client

            bedrock = _create_bedrock_client(config.bedrock.region)
            bedrock.converse(
                modelId=config.bedrock.model_fast,
                messages=[{"role": "user", "content": [{"text": "Say hello in one word."}]}],
                inferenceConfig={"maxTokens": 10},
            )
            console.print("  [green]Bedrock access verified![/green]")
    except Exception as e:
        console.print(f"  [yellow]Bedrock verification failed: {e}[/yellow]")
        console.print("  [dim]You can still use the agent, but classification won't work until Bedrock is configured.[/dim]")

    # Step 5: Mini scan
    console.print("\n[dim]Step 5/5:[/dim] Running mini scan (10 emails)...")
    try:
        emails = gmail.fetch_emails(query="is:inbox", limit=10)
        if emails:
            table = Table(title=f"Sample of {len(emails)} emails")
            table.add_column("From", style="cyan", max_width=30)
            table.add_column("Subject", max_width=50)
            table.add_column("Date", style="dim")
            for em in emails:
                table.add_row(
                    em.sender_name or em.sender_email,
                    em.subject[:50],
                    em.date.strftime("%Y-%m-%d %H:%M"),
                )
            console.print(table)
        else:
            console.print("  [dim]No emails found in inbox.[/dim]")
    except Exception as e:
        console.print(f"  [yellow]Mini scan failed: {e}[/yellow]")

    # Initialize SQLite database
    state = StateManager()
    console.print("\n[green bold]Setup complete![/green bold]")
    console.print(f"  Config:      [cyan]{APP_DIR / 'config.yaml'}[/cyan]")
    console.print(f"  Rules:       [cyan]{APP_DIR / 'rules.yaml'}[/cyan]")
    console.print(f"  Database:    [cyan]{APP_DIR / 'agent.db'}[/cyan]")
    console.print(f"  Credentials: [cyan]{CREDENTIALS_DIR}[/cyan]")
    console.print("\n  Run [bold]gmail-agent chat[/bold] to start chatting with your inbox AI agent.\n")


@app.command()
def auth():
    """Re-authenticate with Gmail."""
    config = load_config()
    token_path = CREDENTIALS_DIR / "token.json"

    if token_path.exists():
        token_path.unlink()
        console.print("[dim]Removed existing token.[/dim]")

    gmail = GmailClient(str(CREDENTIALS_DIR))
    try:
        gmail.authenticate(scopes=config.gmail.scopes)
        console.print("[green]Re-authentication successful![/green]")
    except Exception as e:
        console.print(f"[red]Authentication failed: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def chat():
    """Start an interactive conversation with your Gmail AI agent."""
    from gmail_agent.agents.conversation import ConversationManager
    from gmail_agent.rules_engine import RulesEngine
    from gmail_agent.unsubscribe import UnsubscribeHandler

    config = load_config()
    vip_contacts, rules = load_rules()

    # Initialize components
    gmail = GmailClient(str(CREDENTIALS_DIR))
    try:
        gmail.authenticate(scopes=config.gmail.scopes)
    except Exception as e:
        console.print(f"[red]Gmail authentication failed: {e}[/red]")
        console.print("[dim]Run 'gmail-agent init' first to set up credentials.[/dim]")
        raise typer.Exit(1)

    state = StateManager()
    rules_engine = RulesEngine(rules, vip_contacts)
    unsub_handler = UnsubscribeHandler()

    manager = ConversationManager(
        config=config,
        gmail_client=gmail,
        rules_engine=rules_engine,
        state_manager=state,
        unsub_handler=unsub_handler,
    )
    manager.start()


@app.command()
def scan(
    unread: bool = typer.Option(True, help="Only unread emails"),
    all_mail: bool = typer.Option(False, "--all", help="All inbox emails"),
    after: Optional[str] = typer.Option(None, help="After date (YYYY-MM-DD)"),
    limit: int = typer.Option(200, help="Max emails to scan"),
    model: str = typer.Option("sonnet", help="Model: sonnet or haiku"),
):
    """Scan inbox and present interactive recommendations."""
    config = load_config()
    vip_contacts, rules = load_rules()

    # Build Gmail query
    query_parts = ["is:inbox"]
    if unread and not all_mail:
        query_parts.append("is:unread")
    if after:
        query_parts.append(f"after:{after}")
    query = " ".join(query_parts)

    # Initialize components
    gmail = GmailClient(str(CREDENTIALS_DIR))
    gmail.authenticate(scopes=config.gmail.scopes)
    state = StateManager()
    run_id = _generate_run_id()

    console.print(f"\n[bold]Scanning inbox...[/bold] (query: {query}, limit: {limit})\n")

    # Fetch emails
    emails = gmail.fetch_emails(query=query, limit=limit)
    if not emails:
        console.print("[dim]No emails found matching your query.[/dim]")
        raise typer.Exit(0)

    console.print(f"Fetched [cyan]{len(emails)}[/cyan] emails.")

    # Filter already-processed
    new_emails = [e for e in emails if not state.is_processed(e.email_id)]
    console.print(f"New (unprocessed): [cyan]{len(new_emails)}[/cyan]")

    if not new_emails:
        console.print("[dim]All emails already processed. Run with --all or a different date range.[/dim]")
        raise typer.Exit(0)

    # Classify with Bedrock
    model_id = (
        config.bedrock.model_primary if model == "sonnet"
        else config.bedrock.model_fast
    )
    state.start_run(run_id, model_id)

    from gmail_agent.classifier import EmailClassifier
    from gmail_agent.sender_analysis import SenderAnalyzer
    from gmail_agent.recommendation import RecommendationEngine
    from gmail_agent.interactive import InteractiveReview
    from gmail_agent.action_executor import ActionExecutor

    import time
    start_time = time.time()

    classifier = EmailClassifier(config)
    classifications = classifier.classify_all(
        new_emails,
        [c.model_dump() for c in config.categories],
        rules,
    )
    state.save_classifications(classifications)

    # Update sender stats
    sender_analyzer = SenderAnalyzer(state)
    sender_analyzer.update_sender_stats(new_emails)
    sender_stats = state.get_all_sender_stats()

    # Build recommendations
    rec_engine = RecommendationEngine(config)
    recommendations = rec_engine.build_recommendations(
        new_emails, classifications, sender_stats, vip_contacts
    )

    scan_time = time.time() - start_time
    cost = classifier.estimate_cost(len(new_emails))

    # Interactive review
    review = InteractiveReview(console)
    approved_actions = review.show_scan_report(
        recommendations, len(new_emails), scan_time, cost
    )

    # Execute approved actions
    if approved_actions:
        executor = ActionExecutor(gmail, state)
        action_records = executor.execute(run_id, approved_actions)
        state.complete_run(run_id, len(new_emails), len(action_records), cost)
        review.show_action_summary(action_records, run_id)
    else:
        state.complete_run(run_id, len(new_emails), 0, cost)
        console.print("\n[dim]No actions taken.[/dim]")


@app.command(name="clean-newsletters")
def clean_newsletters(
    limit: int = typer.Option(500, help="Max emails to scan"),
):
    """Focus scan on newsletter cleanup only."""
    console.print("[yellow]Not implemented yet. Use 'gmail-agent scan' for now.[/yellow]")
    raise typer.Exit(0)


@app.command(name="find-junk")
def find_junk(
    limit: int = typer.Option(500, help="Max emails to scan"),
):
    """Show likely-junk emails for bulk deletion."""
    console.print("[yellow]Not implemented yet. Use 'gmail-agent scan' for now.[/yellow]")
    raise typer.Exit(0)


@app.command()
def attention():
    """Show emails that need your attention (importance >= 4)."""
    console.print("[yellow]Not implemented yet. Use 'gmail-agent scan' for now.[/yellow]")
    raise typer.Exit(0)


@app.command(name="label-inbox")
def label_inbox(
    limit: int = typer.Option(200, help="Max emails"),
):
    """Categorize and label emails only (no delete/archive suggestions)."""
    console.print("[yellow]Not implemented yet. Use 'gmail-agent scan' for now.[/yellow]")
    raise typer.Exit(0)


@app.command()
def rules(
    action: str = typer.Argument(help="list | add | test | toggle"),
    rule_id: Optional[str] = typer.Argument(None, help="Rule ID for test/toggle"),
):
    """Manage custom rules."""
    console.print("[yellow]Not implemented yet.[/yellow]")
    raise typer.Exit(0)


@app.command()
def history(
    limit: int = typer.Option(20, help="Number of recent runs"),
):
    """Show past scan results and actions taken."""
    state = StateManager()
    runs = state.get_recent_runs(limit=limit)

    if not runs:
        console.print("[dim]No scan history found.[/dim]")
        raise typer.Exit(0)

    table = Table(title="Scan History")
    table.add_column("Run ID", style="cyan")
    table.add_column("Started", style="dim")
    table.add_column("Emails", justify="right")
    table.add_column("Actions", justify="right")
    table.add_column("Model")
    table.add_column("Cost", justify="right")

    for run in runs:
        table.add_row(
            run["run_id"],
            run.get("started_at", "")[:16],
            str(run.get("emails_scanned", "-")),
            str(run.get("actions_taken", "-")),
            (run.get("model_used") or "")[:20],
            f"${run.get('cost_estimate', 0):.4f}" if run.get("cost_estimate") else "-",
        )

    console.print(table)


@app.command()
def undo(
    run_id: str = typer.Argument(help="Run ID to undo"),
):
    """Undo all actions from a specific run."""
    console.print("[yellow]Not implemented yet.[/yellow]")
    raise typer.Exit(0)


@app.command()
def stats():
    """Show category distribution and sender stats."""
    console.print("[yellow]Not implemented yet.[/yellow]")
    raise typer.Exit(0)


if __name__ == "__main__":
    app()
