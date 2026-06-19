"""AWS Bedrock Claude integration for email classification."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import boto3
from botocore.exceptions import ClientError
from pydantic import ValidationError
from rich.progress import Progress, SpinnerColumn, TextColumn

from gmail_agent.config import AppConfig
from gmail_agent.models import EmailClassification, EmailMetadata, Rule, SenderType
from gmail_agent.prompts import build_email_batch_message, build_system_prompt
from gmail_agent.rules_engine import RulesEngine

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
INITIAL_BACKOFF = 1.0

# Approximate token costs for cost estimation
INPUT_TOKEN_COST_SONNET = 3.0 / 1_000_000    # $3 per 1M input tokens
OUTPUT_TOKEN_COST_SONNET = 15.0 / 1_000_000   # $15 per 1M output tokens
INPUT_TOKEN_COST_HAIKU = 0.25 / 1_000_000
OUTPUT_TOKEN_COST_HAIKU = 1.25 / 1_000_000
APPROX_INPUT_TOKENS_PER_EMAIL = 200
APPROX_OUTPUT_TOKENS_PER_EMAIL = 150
APPROX_SYSTEM_PROMPT_TOKENS = 800


CLASSIFY_TOOL_SCHEMA = {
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
                                    "maximum": 5,
                                },
                                "action_required": {"type": "boolean"},
                                "junk_score": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                },
                                "expired": {"type": "boolean"},
                                "sender_type": {
                                    "type": "string",
                                    "enum": [
                                        "human", "automated",
                                        "marketing", "transactional",
                                    ],
                                },
                                "is_subscription": {"type": "boolean"},
                                "matched_rules": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "reasoning": {"type": "string"},
                            },
                            "required": [
                                "email_id", "category", "importance",
                                "action_required", "junk_score", "expired",
                                "sender_type", "is_subscription", "reasoning",
                            ],
                        },
                    },
                },
                "required": ["classifications"],
            },
        },
    },
}


def _create_bedrock_client(region: str):
    """Create a Bedrock runtime client using bearer token auth.

    Reads AWS_BEARER_TOKEN_BEDROCK from the environment. boto3 automatically
    picks up this env var for Bedrock API key authentication — no access key
    or secret key needed.
    """
    import os

    token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
    if not token:
        logger.warning(
            "AWS_BEARER_TOKEN_BEDROCK not set. "
            "Set it via: export AWS_BEARER_TOKEN_BEDROCK=your-token"
        )

    return boto3.client("bedrock-runtime", region_name=region)


class EmailClassifier:
    def __init__(self, config: AppConfig):
        self.client = _create_bedrock_client(config.bedrock.region)
        self.model_id = config.bedrock.model_primary
        self.model_fast = config.bedrock.model_fast
        self.batch_size = config.bedrock.batch_size
        self.max_parallel = config.bedrock.max_parallel_batches
        self.temperature = config.bedrock.temperature

    def _invoke_bedrock(self, system_prompt: str, user_message: str) -> dict:
        """Call Bedrock Claude with tool_use for structured output."""
        backoff = INITIAL_BACKOFF

        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.converse(
                    modelId=self.model_id,
                    messages=[
                        {"role": "user", "content": [{"text": user_message}]},
                    ],
                    system=[{"text": system_prompt}],
                    toolConfig={
                        "tools": [CLASSIFY_TOOL_SCHEMA],
                        "toolChoice": {"tool": {"name": "classify_emails"}},
                    },
                    inferenceConfig={
                        "temperature": self.temperature,
                        "maxTokens": 4096,
                    },
                )

                # Extract tool_use result
                tool_use_block = next(
                    block
                    for block in response["output"]["message"]["content"]
                    if "toolUse" in block
                )
                return tool_use_block["toolUse"]["input"]

            except ClientError as e:
                error_code = e.response.get("Error", {}).get("Code", "")
                if error_code in ("ThrottlingException", "ServiceUnavailableException"):
                    if attempt < MAX_RETRIES - 1:
                        logger.warning(
                            "Bedrock %s (attempt %d/%d), retrying in %.1fs",
                            error_code, attempt + 1, MAX_RETRIES, backoff,
                        )
                        time.sleep(backoff)
                        backoff *= 2
                        continue
                logger.error("Bedrock API error: %s", e)
                raise
            except StopIteration:
                logger.error("No tool_use block in Bedrock response")
                raise ValueError("Bedrock response did not contain tool_use output")

    def classify_batch(
        self,
        emails: list[EmailMetadata],
        categories: list[dict],
        rules: list[Rule],
    ) -> list[EmailClassification]:
        """Classify a batch of emails using Bedrock Claude."""
        if not emails:
            return []

        system_prompt = build_system_prompt(categories, rules)
        user_message = build_email_batch_message(emails)

        try:
            result = self._invoke_bedrock(system_prompt, user_message)
        except Exception as e:
            logger.error("Failed to classify batch of %d emails: %s", len(emails), e)
            return []

        classifications = []
        raw_classifications = result.get("classifications", [])

        rules_engine = RulesEngine(rules, [])

        for raw in raw_classifications:
            try:
                # Ensure matched_rules exists
                if "matched_rules" not in raw:
                    raw["matched_rules"] = []

                classification = EmailClassification(**raw)
                # Apply rule overrides
                classification = rules_engine.apply_rule_overrides(classification)
                classifications.append(classification)
            except (ValidationError, ValueError) as e:
                logger.warning(
                    "Failed to parse classification for email %s: %s",
                    raw.get("email_id", "unknown"), e,
                )

        return classifications

    def classify_all(
        self,
        emails: list[EmailMetadata],
        categories: list[dict],
        rules: list[Rule],
    ) -> list[EmailClassification]:
        """Classify all emails with parallel batching and progress bar."""
        if not emails:
            return []

        # Split into batches
        batches = [
            emails[i : i + self.batch_size]
            for i in range(0, len(emails), self.batch_size)
        ]

        all_classifications = []
        total_batches = len(batches)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TextColumn("[cyan]{task.completed}/{task.total}[/cyan] batches"),
            transient=True,
        ) as progress:
            task = progress.add_task("Classifying emails...", total=total_batches)

            with ThreadPoolExecutor(max_workers=self.max_parallel) as executor:
                future_to_batch = {
                    executor.submit(
                        self.classify_batch, batch, categories, rules
                    ): i
                    for i, batch in enumerate(batches)
                }

                for future in as_completed(future_to_batch):
                    batch_idx = future_to_batch[future]
                    try:
                        batch_results = future.result()
                        all_classifications.extend(batch_results)
                    except Exception as e:
                        logger.error("Batch %d failed: %s", batch_idx, e)
                    progress.advance(task)

        logger.info(
            "Classified %d/%d emails in %d batches",
            len(all_classifications), len(emails), total_batches,
        )
        return all_classifications

    def estimate_cost(self, num_emails: int) -> float:
        """Estimate Bedrock API cost for classifying N emails."""
        num_batches = max(1, (num_emails + self.batch_size - 1) // self.batch_size)
        input_tokens = (
            APPROX_SYSTEM_PROMPT_TOKENS
            + APPROX_INPUT_TOKENS_PER_EMAIL * self.batch_size
        ) * num_batches
        output_tokens = APPROX_OUTPUT_TOKENS_PER_EMAIL * num_emails

        if "haiku" in self.model_id:
            cost = (
                input_tokens * INPUT_TOKEN_COST_HAIKU
                + output_tokens * OUTPUT_TOKEN_COST_HAIKU
            )
        else:
            cost = (
                input_tokens * INPUT_TOKEN_COST_SONNET
                + output_tokens * OUTPUT_TOKEN_COST_SONNET
            )

        return round(cost, 6)
