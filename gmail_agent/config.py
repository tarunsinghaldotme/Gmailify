"""Configuration loader for Gmail AI Agent."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

APP_DIR = Path.home() / ".gmail-agent"
CREDENTIALS_DIR = APP_DIR / "credentials"
CONFIG_DIR = Path(__file__).parent.parent / "config"


class BedrockConfig(BaseModel):
    region: str = "us-east-1"
    model_primary: str = "anthropic.claude-sonnet-4-20250514"
    model_fast: str = "anthropic.claude-haiku-4-20250901"
    batch_size: int = 12
    max_parallel_batches: int = 4
    temperature: float = 0.1


class ClassificationConfig(BaseModel):
    confidence_threshold: float = 0.7
    junk_threshold: float = 0.8
    importance_attention_threshold: int = 4
    use_body_preview: bool = False
    body_preview_length: int = 500


class GmailConfig(BaseModel):
    label_prefix: str = "AI/"
    default_scan_limit: int = 200
    inactive_sender_days: int = 90
    scopes: list[str] = Field(default_factory=lambda: [
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.labels",
        "https://www.googleapis.com/auth/gmail.modify",
        "https://www.googleapis.com/auth/gmail.settings.basic",
        "https://www.googleapis.com/auth/gmail.send",
    ])


class CategoryConfig(BaseModel):
    name: str
    description: str
    label: str


class SafetyConfig(BaseModel):
    require_confirmation: str = "always"
    delete_to_trash: bool = True
    log_all_actions: bool = True
    protected_labels: list[str] = Field(default_factory=lambda: ["STARRED", "IMPORTANT"])


class AgentConfig(BaseModel):
    max_history_messages: int = 50
    default_search_limit: int = 20
    confirm_destructive: bool = True


class AppConfig(BaseModel):
    bedrock: BedrockConfig = Field(default_factory=BedrockConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    gmail: GmailConfig = Field(default_factory=GmailConfig)
    categories: list[CategoryConfig] = Field(default_factory=list)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override values win."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path) -> dict:
    """Load a YAML file, returning empty dict if not found."""
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def init_app_dir() -> None:
    """Create ~/.gmail-agent/ structure and copy default configs."""
    APP_DIR.mkdir(parents=True, exist_ok=True)
    CREDENTIALS_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(CREDENTIALS_DIR, 0o700)

    # Copy default configs if they don't exist yet (never overwrite user edits)
    for filename in ("config.yaml", "rules.yaml"):
        user_path = APP_DIR / filename
        default_path = CONFIG_DIR / filename
        if not user_path.exists() and default_path.exists():
            shutil.copy2(default_path, user_path)
            logger.info("Copied default %s to %s", filename, user_path)


def load_config() -> AppConfig:
    """Load configuration with user overrides merged over defaults."""
    default_config = _load_yaml(CONFIG_DIR / "config.yaml")
    user_config = _load_yaml(APP_DIR / "config.yaml")
    merged = _deep_merge(default_config, user_config)
    return AppConfig(**merged)


def load_rules() -> tuple[list[str], list]:
    """Load VIP contacts and rules from rules.yaml.

    Returns:
        Tuple of (vip_contacts, rules) where rules are parsed Rule objects.
    """
    from gmail_agent.models import Rule

    default_rules = _load_yaml(CONFIG_DIR / "rules.yaml")
    user_rules = _load_yaml(APP_DIR / "rules.yaml")
    merged = _deep_merge(default_rules, user_rules)

    vip_contacts = merged.get("vip_contacts", [])
    raw_rules = merged.get("rules", [])
    rules = [Rule(**r) for r in raw_rules]

    return vip_contacts, rules
