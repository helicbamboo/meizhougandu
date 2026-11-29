from pathlib import Path

import yaml
from openai import OpenAI


CONFIG_PATH = Path(__file__).resolve().parent / "ai_config.yaml"
REASONING_EFFORT_VALUES = {
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
}


def load_reasoning_effort(config_key, default):
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
            runtime_config = yaml.safe_load(config_file) or {}
    except (OSError, yaml.YAMLError) as error:
        print(f"Failed to load {config_key} from {CONFIG_PATH}: {error}")
        return default

    value = runtime_config.get(config_key, default)
    if (
        not isinstance(value, str)
        or value.strip().lower() not in REASONING_EFFORT_VALUES
    ):
        print(
            f"Invalid {config_key} in {CONFIG_PATH}; "
            f"using default value {default}"
        )
        return default
    return value.strip().lower()

with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
    config = yaml.safe_load(config_file) or {}

required_keys = ("api_key", "base_url", "model")
missing_keys = [
    key
    for key in required_keys
    if not isinstance(config.get(key), str) or not config[key].strip()
]

if missing_keys:
    raise ValueError(
        f"Missing or invalid AI configuration values in {CONFIG_PATH}: "
        + ", ".join(missing_keys)
    )

chat_request_timeout_seconds = config.get("chat_request_timeout_seconds")
translation_request_timeout_seconds = config.get(
    "translation_request_timeout_seconds"
)
max_retries = config.get("max_retries")
if (
    not isinstance(chat_request_timeout_seconds, (int, float))
    or isinstance(chat_request_timeout_seconds, bool)
    or chat_request_timeout_seconds <= 0
):
    raise ValueError(
        "chat_request_timeout_seconds must be a positive number in "
        f"{CONFIG_PATH}"
    )
if (
    not isinstance(translation_request_timeout_seconds, (int, float))
    or isinstance(translation_request_timeout_seconds, bool)
    or translation_request_timeout_seconds <= 0
):
    raise ValueError(
        "translation_request_timeout_seconds must be a positive number in "
        f"{CONFIG_PATH}"
    )
if (
    not isinstance(max_retries, int)
    or isinstance(max_retries, bool)
    or max_retries < 0
):
    raise ValueError(
        f"max_retries must be a non-negative integer in {CONFIG_PATH}"
    )

API_KEY = config["api_key"].strip()
BASE_URL = config["base_url"].strip()
MODEL = config["model"].strip()
CHAT_REQUEST_TIMEOUT_SECONDS = float(chat_request_timeout_seconds)
TRANSLATION_REQUEST_TIMEOUT_SECONDS = float(
    translation_request_timeout_seconds
)
MAX_RETRIES = max_retries

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=CHAT_REQUEST_TIMEOUT_SECONDS,
    max_retries=MAX_RETRIES,
)
