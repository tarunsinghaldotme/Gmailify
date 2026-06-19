"""Orchestrator Agent — lightweight router that delegates to specialists."""

from __future__ import annotations

import logging
import time
from typing import Any

from botocore.exceptions import ClientError

from gmail_agent.agents.context import ConversationContext
from gmail_agent.models import RoutingPlan, RoutingStep

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
INITIAL_BACKOFF = 1.0

# ---------- Routing Tool Schema ----------

ROUTE_TOOL_SCHEMA = {
    "toolSpec": {
        "name": "route_request",
        "description": "Route the user's request to specialist agents.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "plan": {
                        "type": "string",
                        "description": "Brief explanation of the routing plan",
                    },
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "agent": {
                                    "type": "string",
                                    "enum": [
                                        "SEARCH",
                                        "ANALYSIS",
                                        "ACTION",
                                        "DIRECT_RESPONSE",
                                    ],
                                },
                                "instruction": {
                                    "type": "string",
                                    "description": "What this agent should do",
                                },
                                "parallel_with_previous": {
                                    "type": "boolean",
                                    "description": "If true, run in parallel with previous step",
                                },
                            },
                            "required": ["agent", "instruction"],
                        },
                    },
                    "direct_response": {
                        "type": "string",
                        "description": "If no agent needed, provide a direct response",
                    },
                },
                "required": ["plan", "steps"],
            },
        },
    }
}


class OrchestratorAgent:
    """Lightweight router that decides which specialist agent(s) to invoke.

    Makes a single converse() call with forced tool_use to get structured
    routing decisions. Does NOT enter an agentic loop.
    """

    def __init__(self, bedrock_client: Any, model_id: str):
        from gmail_agent.agents.prompts import ORCHESTRATOR_SYSTEM_PROMPT

        self.client = bedrock_client
        self.model_id = model_id
        self._system_prompt_template = ORCHESTRATOR_SYSTEM_PROMPT

    def route(
        self,
        user_message: str,
        context: ConversationContext,
    ) -> RoutingPlan:
        """Determine which agents should handle the user's request.

        Args:
            user_message: The user's natural language input.
            context: Shared conversation context.

        Returns:
            RoutingPlan with ordered steps for agent execution.
        """
        context_summary = context.get_context_summary()
        system_prompt = self._system_prompt_template.format(
            context_summary=context_summary
        )

        # Build multi-turn messages so orchestrator sees conversation history
        messages = self._build_messages(context, user_message)

        response = self._call_bedrock(system_prompt, messages)

        # Extract tool_use result
        try:
            tool_input = self._extract_tool_input(response)

            # Parse steps into RoutingStep objects
            steps = []
            for step_data in tool_input.get("steps", []):
                steps.append(RoutingStep(
                    agent=step_data["agent"],
                    instruction=step_data["instruction"],
                    parallel_with_previous=step_data.get("parallel_with_previous", False),
                ))

            return RoutingPlan(
                plan=tool_input.get("plan", "Processing request..."),
                steps=steps,
                direct_response=tool_input.get("direct_response"),
            )
        except Exception as e:
            logger.error("Failed to parse routing response: %s", e)
            # Fallback: route to search agent
            return RoutingPlan(
                plan="Falling back to search",
                steps=[RoutingStep(
                    agent="SEARCH",
                    instruction=user_message,
                )],
            )

    def _build_messages(
        self, context: ConversationContext, current_message: str
    ) -> list[dict]:
        """Build multi-turn messages from conversation history.

        Gives the orchestrator full visibility into previous turns so it can
        generate context-aware instructions for specialist agents.
        """
        messages: list[dict] = []

        # Include up to last 10 conversation entries for context
        recent = context.conversation_history[-10:]

        for msg in recent:
            role = msg.get("role", "user")
            text = msg.get("text", "")

            # Truncate very long assistant responses to save tokens
            if role == "assistant" and len(text) > 800:
                text = text[:800] + "\n... [truncated]"

            if not text.strip():
                continue

            # Bedrock requires strict user/assistant alternation —
            # merge consecutive same-role messages
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"][0]["text"] += f"\n\n{text}"
            else:
                messages.append(
                    {"role": role, "content": [{"text": text}]}
                )

        # Append current user message
        if messages and messages[-1]["role"] == "user":
            # Merge with trailing user message (rare edge case)
            messages[-1]["content"][0]["text"] += f"\n\n{current_message}"
        else:
            messages.append(
                {"role": "user", "content": [{"text": current_message}]}
            )

        # Bedrock requires the first message to be "user"
        while messages and messages[0]["role"] != "user":
            messages.pop(0)

        return messages

    def _call_bedrock(self, system_prompt: str, messages: list[dict]) -> dict:
        """Single Bedrock Converse API call with forced tool use."""
        backoff = INITIAL_BACKOFF

        for attempt in range(MAX_RETRIES):
            try:
                return self.client.converse(
                    modelId=self.model_id,
                    messages=messages,
                    system=[{"text": system_prompt}],
                    toolConfig={
                        "tools": [ROUTE_TOOL_SCHEMA],
                        "toolChoice": {"tool": {"name": "route_request"}},
                    },
                    inferenceConfig={
                        "temperature": 0.0,
                        "maxTokens": 1024,
                    },
                )
            except ClientError as e:
                error_code = e.response.get("Error", {}).get("Code", "")
                if error_code in (
                    "ThrottlingException",
                    "ServiceUnavailableException",
                ):
                    if attempt < MAX_RETRIES - 1:
                        logger.warning(
                            "Orchestrator Bedrock %s (attempt %d/%d), retrying in %.1fs",
                            error_code,
                            attempt + 1,
                            MAX_RETRIES,
                            backoff,
                        )
                        time.sleep(backoff)
                        backoff *= 2
                        continue
                logger.error("Orchestrator Bedrock error: %s", e)
                raise

    def _extract_tool_input(self, response: dict) -> dict:
        """Extract tool_use input from Bedrock response."""
        content = response["output"]["message"]["content"]
        for block in content:
            if "toolUse" in block:
                return block["toolUse"]["input"]
        raise ValueError("No tool_use block found in orchestrator response")
