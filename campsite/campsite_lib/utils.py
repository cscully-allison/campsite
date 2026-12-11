"""Utility functions and types for Campsite analysis."""

import os
from typing import Optional, Union
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

LLMClient = Union[ChatOpenAI, ChatAnthropic]

# Log file path
LOGFILE = "./log.txt"

# Active model per provider — change the model here; everything else reads it
ANTHROPIC_MODEL = "claude-sonnet-5"
OPENAI_MODEL = "gpt-5-nano"

# Models that do not accept the temperature parameter
_NO_TEMPERATURE_MODELS: frozenset[str] = frozenset({
    "claude-sonnet-5",
    "claude-opus-5",
    "claude-fable-5",
})

# USD cost per 1 million tokens for each supported model
_COST_PER_1M: dict[str, dict[str, float]] = {
    "claude-opus-5": {"input": 5.0, "output": 25.0},
    "claude-sonnet-5": {"input": 2.0, "output": 10.0},
    "claude-sonnet-4-6": {"input": 3.0, "output": 15.0},
    "gpt-5-nano": {"input": 1.25, "output": 5.0},
}


def active_model() -> str:
    """Return the model ID that get_llm() uses for the current LLM_PROVIDER."""
    provider = os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()
    return ANTHROPIC_MODEL if provider == "anthropic" else OPENAI_MODEL


def compute_cost(input_tokens: int, output_tokens: int) -> float:
    """Return USD cost for the given token counts using the active model's pricing."""
    rates = _COST_PER_1M.get(active_model(), {"input": 3.0, "output": 15.0})
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


def get_llm() -> LLMClient:
    """Get configured LLM instance.

    Provider is selected via the LLM_PROVIDER env var ("anthropic" or
    "openai"), defaulting to "anthropic". API key is read from
    ANTHROPIC_API_KEY or OPENAI_API_KEY accordingly.
    """
    provider = os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()

    if provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY_ALEX")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable not set. "
                "Please set it to use the Campsite analysis features."
            )
        model_id = ANTHROPIC_MODEL
        kwargs: dict = {"model": model_id, "api_key": api_key, "timeout": 300}
        if model_id not in _NO_TEMPERATURE_MODELS:
            kwargs["temperature"] = 0.7
        return ChatAnthropic(**kwargs)

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable not set. "
                "Please set it to use the Campsite analysis features."
            )
        return ChatOpenAI(
            model=OPENAI_MODEL,
            temperature=0.7,
            api_key=api_key,
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER: {provider!r}. Expected 'anthropic' or 'openai'."
    )


# Lazy-loaded LLM instance
_llm_instance: Optional[LLMClient] = None


def get_llm_instance() -> LLMClient:
    """Get or create the singleton LLM instance."""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = get_llm()
    return _llm_instance


# For backwards compatibility - access via property
class LLMProxy:
    """Proxy object for lazy LLM initialization."""

    def __getattr__(self, name):
        return getattr(get_llm_instance(), name)

    def invoke(self, *args, **kwargs):
        return get_llm_instance().invoke(*args, **kwargs)

    async def ainvoke(self, *args, **kwargs):
        return await get_llm_instance().ainvoke(*args, **kwargs)


llm = LLMProxy()


def content_to_str(content) -> str:
    """Extract plain text from raw LLM response content (str or list of blocks).

    Claude Opus 5 returns extended thinking, so response.content is a list
    of blocks (thinking + text). str() on that list serializes the whole list
    including the base64 signature hash. This function extracts only text blocks.
    """
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif hasattr(block, "type") and getattr(block, "type", None) == "text":
                parts.append(getattr(block, "text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts).strip()
    return str(content).strip()


def extract_text_content(response) -> str:
    """Extract plain text from an LLM response object, skipping thinking blocks."""
    return content_to_str(response.content)


def log(msg: str) -> None:
    """Append message to log file."""
    try:
        with open(LOGFILE, "a") as f:
            f.write(msg)
    except Exception:
        pass  # Silently ignore logging errors


PROMPT_LOG_FILE = "./prompts_log.txt"


class PromptLogger:
    """Captures full LLM prompts to a file during a single smoke-test run."""

    def __init__(self):
        self._count = 0
        self._enabled = False

    def start(self) -> None:
        """Overwrite the prompt log file and enable capture for this session."""
        self._count = 0
        self._enabled = True
        try:
            with open(PROMPT_LOG_FILE, "w") as f:
                f.write("")
        except Exception:
            pass

    def log_prompt(self, label: str, text: str) -> None:
        if not self._enabled:
            return
        self._count += 1
        sep = "=" * 72
        try:
            with open(PROMPT_LOG_FILE, "a") as f:
                f.write(f"\n{sep}\nPROMPT {self._count}: {label}\n{sep}\n\n{text}\n")
        except Exception:
            pass


prompt_logger = PromptLogger()


