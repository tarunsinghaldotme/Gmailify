"""Conversation Manager — REPL loop coordinating all agents."""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from gmail_agent.agents.context import ConversationContext
from gmail_agent.agents.dispatcher import AgentDispatcher
from gmail_agent.models import AgentResult

logger = logging.getLogger(__name__)


def _create_bedrock_client(region: str):
    """Create a Bedrock runtime client using bearer token auth."""
    import boto3

    token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
    if not token:
        logger.warning(
            "AWS_BEARER_TOKEN_BEDROCK not set. "
            "Set it via: export AWS_BEARER_TOKEN_BEDROCK=your-token"
        )
    return boto3.client("bedrock-runtime", region_name=region)


class ConversationManager:
    """Manages the interactive chat session with all agents."""

    def __init__(
        self,
        config,
        gmail_client,
        rules_engine,
        state_manager,
        unsub_handler,
    ):
        from gmail_agent.agents.orchestrator import OrchestratorAgent
        from gmail_agent.agents.search_agent import SearchAgent
        from gmail_agent.agents.analysis_agent import AnalysisAgent
        from gmail_agent.agents.action_agent import ActionAgent

        self.console = Console()
        self.config = config
        self.state = state_manager

        # Shared context
        self.context = ConversationContext()
        self.context.vip_contacts = rules_engine.get_vip_contacts()
        self.context.session_id = (
            f"chat-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        )

        # Create shared Bedrock client
        bedrock = _create_bedrock_client(config.bedrock.region)

        # Initialize agents
        self.orchestrator = OrchestratorAgent(
            bedrock_client=bedrock,
            model_id=config.bedrock.model_primary,  # Sonnet for routing
        )
        self.search_agent = SearchAgent(
            bedrock_client=bedrock,
            model_id=config.bedrock.model_fast,  # Haiku for search
            gmail_client=gmail_client,
        )
        self.analysis_agent = AnalysisAgent(
            bedrock_client=bedrock,
            model_id=config.bedrock.model_primary,  # Sonnet for analysis
            gmail_client=gmail_client,
        )
        self.action_agent = ActionAgent(
            bedrock_client=bedrock,
            model_id=config.bedrock.model_primary,  # Sonnet for safety
            gmail_client=gmail_client,
            rules_engine=rules_engine,
            state_manager=state_manager,
            unsub_handler=unsub_handler,
        )

        self.dispatcher = AgentDispatcher(max_workers=3)

    def start(self) -> None:
        """Main REPL loop."""
        self.console.print()
        self.console.print(Panel(
            "[bold cyan]Gmail AI Agent[/bold cyan] — Conversational Mode\n\n"
            "Talk to me about your emails. I can:\n"
            "  [green]•[/green] Search and find emails\n"
            "  [green]•[/green] Read and summarize emails or threads\n"
            "  [green]•[/green] Delete, archive, label, star, move emails\n"
            "  [green]•[/green] Create filters/rules, send emails, set vacation reply\n"
            "  [green]•[/green] Unsubscribe from mailing lists\n\n"
            "[dim]Type your request, or use these commands:[/dim]\n"
            "  [cyan]/help[/cyan]    — Show this help\n"
            "  [cyan]/clear[/cyan]   — Clear conversation history\n"
            "  [cyan]/quit[/cyan]    — Exit the agent\n\n"
            f"[dim]Session: {self.context.session_id}[/dim]",
            title="[bold]Welcome[/bold]",
            border_style="blue",
        ))

        while True:
            try:
                user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")
            except (KeyboardInterrupt, EOFError):
                self.console.print("\n[dim]Goodbye![/dim]")
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            # Handle slash commands
            if user_input.startswith("/"):
                if self._handle_slash_command(user_input):
                    continue
                else:
                    break  # /quit

            # Process the turn
            self._handle_turn(user_input)

        self.dispatcher.shutdown()

    def _handle_slash_command(self, command: str) -> bool:
        """Handle slash commands. Returns True to continue, False to quit."""
        cmd = command.lower().strip()

        if cmd in ("/quit", "/exit", "/q"):
            self.console.print("[dim]Goodbye![/dim]")
            return False

        elif cmd == "/help":
            self.console.print(Panel(
                "  [cyan]/help[/cyan]     — Show this help\n"
                "  [cyan]/clear[/cyan]    — Clear conversation and search context\n"
                "  [cyan]/context[/cyan]  — Show current search context\n"
                "  [cyan]/quit[/cyan]     — Exit the agent\n\n"
                "[bold]Example requests:[/bold]\n"
                '  "Show me unread emails from the last week"\n'
                '  "Read #3"\n'
                '  "Summarize the thread for #1"\n'
                '  "Delete #2 and #5"\n'
                '  "Move all emails from Amazon to Shopping"\n'
                '  "Create a filter to auto-label emails from my bank"\n'
                '  "Set up out-of-office reply for next week"\n'
                '  "Unsubscribe from #7"',
                title="Help",
                border_style="blue",
            ))
            return True

        elif cmd == "/clear":
            self.context.clear_search()
            self.context.fetched_bodies.clear()
            self.context.summaries.clear()
            self.context.pending_actions.clear()
            self.context.conversation_history.clear()
            self.console.print("[dim]Conversation and context cleared.[/dim]")
            return True

        elif cmd == "/context":
            summary = self.context.get_context_summary()
            self.console.print(Panel(summary, title="Current Context", border_style="dim"))
            return True

        else:
            self.console.print(f"[yellow]Unknown command: {cmd}. Type /help for options.[/yellow]")
            return True

    def _handle_turn(self, user_input: str) -> None:
        """Process one user turn: route -> dispatch -> display."""
        # Add to conversation history
        self.context.conversation_history.append({
            "role": "user",
            "text": user_input,
        })

        # Step 1: Route via Orchestrator
        try:
            with self.console.status("[bold cyan]Thinking...[/bold cyan]"):
                routing_plan = self.orchestrator.route(user_input, self.context)
        except Exception as e:
            logger.error("Orchestrator failed: %s", e)
            self.console.print(
                f"[red]Sorry, I had trouble understanding that request. "
                f"Error: {str(e)}[/red]"
            )
            return

        # Show the plan briefly
        self.console.print(f"[dim italic]  {routing_plan.plan}[/dim italic]")

        # Step 2: Handle direct response (no agent needed)
        if routing_plan.direct_response and not routing_plan.steps:
            self._display_response("Assistant", routing_plan.direct_response)
            self.context.conversation_history.append({
                "role": "assistant",
                "text": routing_plan.direct_response,
            })
            return

        if not routing_plan.steps:
            # Edge case: empty steps with no direct response
            if routing_plan.direct_response:
                self._display_response("Assistant", routing_plan.direct_response)
            return

        # Step 3: Execute steps
        all_responses: list[tuple[str, AgentResult]] = []

        i = 0
        while i < len(routing_plan.steps):
            step = routing_plan.steps[i]

            # Check for parallel execution
            parallel_steps = [step]
            while (
                i + 1 < len(routing_plan.steps)
                and routing_plan.steps[i + 1].parallel_with_previous
            ):
                i += 1
                parallel_steps.append(routing_plan.steps[i])

            if len(parallel_steps) > 1:
                # Run in parallel
                tasks = []
                for ps in parallel_steps:
                    agent_fn, agent_name = self._get_agent_fn(ps.agent)
                    if agent_fn:
                        tasks.append((agent_fn, (ps.instruction, self.context)))

                if tasks:
                    with self.console.status(
                        "[bold cyan]Running agents in parallel...[/bold cyan]"
                    ):
                        results = self.dispatcher.run_parallel(tasks)

                    for ps, result in zip(parallel_steps, results):
                        all_responses.append((ps.agent, result))
            else:
                # Run single step
                result = self._execute_step(step)
                if result:
                    all_responses.append((step.agent, result))

            i += 1

        # Step 4: Display all results
        combined_text = []
        for agent_name, result in all_responses:
            self._display_agent_result(agent_name, result)
            combined_text.append(result.text)

        # Add to conversation history
        self.context.conversation_history.append({
            "role": "assistant",
            "text": "\n".join(combined_text),
        })

        # Trim history if needed
        max_history = getattr(self.config, "agent", None)
        max_msgs = max_history.max_history_messages if max_history else 50
        if len(self.context.conversation_history) > max_msgs:
            self.context.conversation_history = (
                self.context.conversation_history[-max_msgs:]
            )

    def _get_agent_fn(self, agent_name: str):
        """Get the agent's run function by name."""
        agents = {
            "SEARCH": (self.search_agent.run, "Search"),
            "ANALYSIS": (self.analysis_agent.run, "Analysis"),
            "ACTION": (self.action_agent.run, "Action"),
        }
        entry = agents.get(agent_name)
        if entry:
            return entry
        return None, agent_name

    def _execute_step(self, step) -> AgentResult | None:
        """Execute a single routing step."""
        agent_name = step.agent
        instruction = step.instruction

        if agent_name == "DIRECT_RESPONSE":
            return AgentResult(text=instruction, success=True)

        if agent_name == "ACTION":
            return self._handle_action_step(instruction)

        # SEARCH or ANALYSIS
        agent_fn, display_name = self._get_agent_fn(agent_name)
        if not agent_fn:
            return AgentResult(
                text=f"Unknown agent: {agent_name}", success=False
            )

        try:
            with self.console.status(
                f"[bold cyan]{display_name} agent working...[/bold cyan]"
            ):
                return agent_fn(instruction, self.context)
        except Exception as e:
            logger.error("%s agent failed: %s", agent_name, e)
            return AgentResult(
                text=f"{agent_name} agent error: {str(e)}", success=False
            )

    def _handle_action_step(self, instruction: str) -> AgentResult:
        """Run ActionAgent with confirmation interruption handling."""
        try:
            with self.console.status(
                "[bold cyan]Action agent working...[/bold cyan]"
            ):
                result = self.action_agent.run(instruction, self.context)
        except Exception as e:
            logger.error("Action agent failed: %s", e)
            return AgentResult(
                text=f"Action agent error: {str(e)}", success=False
            )

        # Handle confirmation flow
        if result.needs_confirmation and self.context.pending_actions:
            for action in self.context.pending_actions:
                affected = action.get("affected_emails", [])

                # Build confirmation display
                self.console.print()
                self.console.print(Panel(
                    f"[bold yellow]Confirmation Required[/bold yellow]\n\n"
                    f"{action['action_description']}\n",
                    border_style="yellow",
                ))

                if affected:
                    table = Table(show_header=True, border_style="yellow")
                    table.add_column("#", style="bold", width=4)
                    table.add_column("Sender", style="cyan", max_width=25)
                    table.add_column("Subject", max_width=45)
                    for em in affected:
                        table.add_row(
                            str(em.get("index", "?")),
                            str(em.get("sender", "Unknown"))[:25],
                            str(em.get("subject", ""))[:45],
                        )
                    self.console.print(table)

            confirmed = Confirm.ask(
                "\n[bold yellow]Proceed?[/bold yellow]", default=False
            )

            if confirmed:
                with self.console.status(
                    "[bold cyan]Executing actions...[/bold cyan]"
                ):
                    execution_result = self.action_agent.execute_pending(
                        self.context
                    )
                return AgentResult(text=execution_result, success=True)
            else:
                self.context.pending_actions.clear()
                return AgentResult(text="Action cancelled.", success=True)

        return result

    def _display_response(self, title: str, text: str) -> None:
        """Display a simple text response."""
        self.console.print()
        self.console.print(Panel(
            text,
            title=f"[bold green]{title}[/bold green]",
            border_style="green",
        ))

    def _display_agent_result(self, agent_name: str, result: AgentResult) -> None:
        """Display an agent's result with appropriate formatting."""
        if not result.text:
            return

        self.console.print()

        # Color code by agent
        colors = {
            "SEARCH": "cyan",
            "ANALYSIS": "magenta",
            "ACTION": "yellow",
            "DIRECT_RESPONSE": "green",
        }
        color = colors.get(agent_name, "green")

        # For long responses, use markdown rendering
        if len(result.text) > 300:
            content = Markdown(result.text)
        else:
            content = result.text

        title = agent_name.replace("_", " ").title()
        if not result.success:
            title = f"{title} [red](Error)[/red]"

        self.console.print(Panel(
            content,
            title=f"[bold {color}]{title}[/bold {color}]",
            border_style=color,
        ))
