from pathlib import Path
from typing import Any

import yaml

PROMPT_CONFIG_PATH = Path(__file__).with_name("prompts.yaml")
REQUIRED_PROMPT_KEYS = {
    "version",
    "model",
    "temperature",
    "rerank_threshold",
    "top_k",
    "refusal_message",
    "system_prompt",
}


def load_prompt_config() -> dict[str, Any]:
    with PROMPT_CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise ValueError("Prompt config must contain a YAML mapping.")

    missing_keys = REQUIRED_PROMPT_KEYS.difference(config)
    if missing_keys:
        missing = ", ".join(sorted(missing_keys))
        raise ValueError(f"Prompt config is missing required keys: {missing}")

    return config
