"""Base agent class with Bedrock Converse API agentic loop."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

from botocore.exceptions import ClientError

from gmail_agent.agents.context import ConversationContext
from gmail_agent.models import AgentResult

logger = logging.getLogger(__name__)

MAX_TOOL_TURNS = 25  # Safety limit on agentic loops
MAX_RETRIES = 3
INITIAL_BACKOFF = 1.0

# Sentinel value returned by confirmation tool
CONFIRMATION_SENTINEL = "CONFIRMATION_REQUIRED"


class BaseAgent:
    """Base class for all specialist agents. Implements the tool-use agentic loop."""

    def __init__(
        self,
        bedrock_client: Any,
        model_id: str,
        system_prompt: str,
        tools: list[dict],
        tool_handlers: dict[str, Callable],
    ):
        self.client = bedrock_client
        self.model_id = model_id
        self.system_prompt = system_prompt
        self.tools = tools
        self.tool_handlers = tool_handlers  # name -> callable(input_dict, context) -> str

    def run(self, instruction: str, context: ConversationContext) -> AgentResult:
        """Execute the agentic loop until the model stops calling tools.

        Args:
            instruction: Natural language instruction from the orchestrator.
            context: Shared conversation context with search results, etc.

        Returns:
            AgentResult with the final text response and metadata.
        """
        # Inject conversation history so the agent remembers prior turns
        history_block = self._build_history_block(context)
        # Inject search context so the LLM knows what results are available
        context_block = self._build_context_block(context)

        augmented_instruction = instruction
        if history_block:
            augmented_instruction = (
                f"{history_block}\n\n{augmented_instruction}"
            )
        if context_block:
            augmented_instruction = (
                f"{augmented_instruction}\n\n{context_block}"
            )

        messages = [
            {"role": "user", "content": [{"text": augmented_instruction}]}
        ]

        for turn in range(MAX_TOOL_TURNS):
            logger.debug("Agent turn %d/%d", turn + 1, MAX_TOOL_TURNS)
            response = self._call_bedrock(messages)

            stop_reason = response.get("stopReason", "end_turn")
            assistant_content = response["output"]["message"]["content"]

            # Log what the model wants to do
            tool_names = [
                block["toolUse"]["name"]
                for block in assistant_content
                if "toolUse" in block
            ]
            if tool_names:
                logger.info(
                    "Turn %d: calling tools %s", turn + 1, tool_names
                )

            # Append assistant response to conversation
            messages.append({"role": "assistant", "content": assistant_content})

            if stop_reason == "tool_use":
                tool_results, needs_confirmation = self._execute_tools(
                    assistant_content, context
                )

                if needs_confirmation:
                    # Extract text parts from the assistant's message for the prompt
                    text_parts = [
                        block["text"] for block in assistant_content if "text" in block
                    ]
                    return AgentResult(
                        text="\n".join(text_parts) if text_parts else "Action requires confirmation.",
                        tool_calls_made=turn + 1,
                        success=True,
                        needs_confirmation=True,
                        confirmation_prompt="\n".join(text_parts) if text_parts else "",
                        pending_actions=list(context.pending_actions),
                    )

                messages.append({"role": "user", "content": tool_results})
            else:
                # Model is done — extract final text response
                text_parts = [
                    block["text"] for block in assistant_content if "text" in block
                ]
                return AgentResult(
                    text="\n".join(text_parts) if text_parts else "(No response)",
                    tool_calls_made=turn + 1,
                    success=True,
                )

        logger.error(
            "Agent exhausted %d tool turns. Last tools called in conversation: %s",
            MAX_TOOL_TURNS,
            [
                block["toolUse"]["name"]
                for msg in messages
                if msg.get("role") == "assistant"
                for block in msg.get("content", [])
                if "toolUse" in block
            ][-10:],  # last 10 tool calls
        )
        return AgentResult(
            text="Agent reached maximum tool call limit. Please try a simpler request.",
            tool_calls_made=MAX_TOOL_TURNS,
            success=False,
        )

    def _build_history_block(self, context: ConversationContext) -> str:
        """Build a conversation history block so the agent remembers prior turns.

        This ensures the agent can reference previous discussions (e.g.,
        a drafted email, a search, or any details the user provided earlier).
        """
        history = context.conversation_history
        if not history:
            return ""

        # Take up to last 8 messages (4 turn pairs) — enough for continuity
        recent = history[-8:]

        parts = [
            "[CONVERSATION HISTORY — previous turns for reference. "
            "Use this to understand what was discussed and avoid re-asking "
            "for information the user already provided:]"
        ]
        for msg in recent:
            role = msg.get("role", "user").upper()
            text = msg.get("text", "")
            # Truncate very long assistant responses to save tokens,
            # but keep user messages complete (they contain details)
            if role == "ASSISTANT" and len(text) > 600:
                text = text[:600] + "\n... [truncated]"
            elif role == "USER" and len(text) > 400:
                text = text[:400] + "\n... [truncated]"
            if text.strip():
                parts.append(f"  {role}: {text}")

        return "\n".join(parts)

    def _build_context_block(self, context: ConversationContext) -> str:
        """Build a compact context summary for the LLM.

        Shows available search results so the LLM can reference indices.
        Truncates large result sets to avoid flooding the instruction.
        """
        parts = []
        n = len(context.search_results)
        if n > 0:
            MAX_SHOWN = 15  # Don't list more than 15 emails in context
            parts.append(
                f"[CONTEXT] {n} emails in current search results:"
            )
            for idx, em in list(context.search_results.items())[:MAX_SHOWN]:
                read_tag = "" if em.is_read else "[UNREAD] "
                parts.append(
                    f"  #{idx}: {read_tag}{em.sender_name} <{em.sender_email}> — {em.subject[:50]}"
                )
            if n > MAX_SHOWN:
                parts.append(f"  ... and {n - MAX_SHOWN} more (indices #{MAX_SHOWN + 1} through #{n})")
            parts.append(
                f"\nUse email_indices (e.g., [1, 2, 3] or list(range(1, {n + 1})) for ALL) when calling action tools."
            )
        else:
            parts.append(
                "[CONTEXT] No search results loaded. Use search_emails tool FIRST to find emails, "
                "then act on the returned indices."
            )
        return "\n".join(parts)

    def _call_bedrock(self, messages: list[dict]) -> dict:
        """Single Bedrock Converse API call with retry logic."""
        backoff = INITIAL_BACKOFF

        for attempt in range(MAX_RETRIES):
            try:
                kwargs = {
                    "modelId": self.model_id,
                    "messages": messages,
                    "system": [{"text": self.system_prompt}],
                    "inferenceConfig": {
                        "temperature": 0.1,
                        "maxTokens": 4096,
                    },
                }
                # Only include toolConfig if we have tools
                if self.tools:
                    kwargs["toolConfig"] = {"tools": self.tools}

                return self.client.converse(**kwargs)

            except ClientError as e:
                error_code = e.response.get("Error", {}).get("Code", "")
                if error_code in (
                    "ThrottlingException",
                    "ServiceUnavailableException",
                ):
                    if attempt < MAX_RETRIES - 1:
                        logger.warning(
                            "Bedrock %s (attempt %d/%d), retrying in %.1fs",
                            error_code,
                            attempt + 1,
                            MAX_RETRIES,
                            backoff,
                        )
                        time.sleep(backoff)
                        backoff *= 2
                        continue
                logger.error("Bedrock API error: %s", e)
                raise

    def _execute_tools(
        self, content_blocks: list, context: ConversationContext
    ) -> tuple[list[dict], bool]:
        """Execute all tool_use blocks and return tool results.

        Returns:
            Tuple of (tool_result_blocks, needs_confirmation).
        """
        results = []
        needs_confirmation = False

        for block in content_blocks:
            if "toolUse" not in block:
                continue

            tool_use = block["toolUse"]
            tool_name = tool_use["name"]
            tool_input = tool_use["input"]
            tool_use_id = tool_use["toolUseId"]

            handler = self.tool_handlers.get(tool_name)
            if handler:
                try:
                    result = handler(tool_input, context)

                    # Check for confirmation sentinel
                    if result == CONFIRMATION_SENTINEL:
                        needs_confirmation = True
                        results.append({
                            "toolResult": {
                                "toolUseId": tool_use_id,
                                "content": [{"text": "Waiting for user confirmation..."}],
                            }
                        })
                    else:
                        results.append({
                            "toolResult": {
                                "toolUseId": tool_use_id,
                                "content": [{"text": str(result)}],
                            }
                        })
                except Exception as e:
                    logger.error("Tool %s failed: %s", tool_name, e)
                    results.append({
                        "toolResult": {
                            "toolUseId": tool_use_id,
                            "content": [{"text": f"Error executing tool: {str(e)}"}],
                            "status": "error",
                        }
                    })
            else:
                logger.warning("Unknown tool requested: %s", tool_name)
                results.append({
                    "toolResult": {
                        "toolUseId": tool_use_id,
                        "content": [{"text": f"Unknown tool: {tool_name}"}],
                        "status": "error",
                    }
                })

        return results, needs_confirmation
