import os

from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("BLOATBENCH_DB", "bloatbench.db")

# Adding a provider = one entry here. Every provider speaks the OpenAI chat API.
PROVIDERS = {
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
    "vercel": {"base_url": "https://ai-gateway.vercel.sh/v1", "key_env": "AI_GATEWAY_API_KEY"},
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
    },
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None},
}

# (provider, model) for the scope check. Give it a PRICES entry, or its cost is left out.
JUDGE = ("vercel", "reflection/beam-contributor")

# USD per 1M tokens: (input, output). Keyed by provider too, because free tiers belong to the
# provider: the same model can be free on Groq and paid on Vercel. Checked 2026-12-14.
PRICES = {
    ("openai", "gpt-6-luna"): (0.10, 0.50),
    ("openai", "gpt-5.4-mini"): (0.75, 4.50),
    ("gemini", "gemini-3.8-flash"): (0, 0),
    ("groq", "openai/gpt-oss-120b"): (0, 0),
    ("groq", "qwen/qwen3.8-27b"): (0, 0),
    ("vercel", "anthropic/claude-haiku-5.5"): (0.10, 0.50),
    ("vercel", "reflection/beam-contributor"): (0, 0),
}


# Extra request parameters the agent loop sends with every call to these models.
MODEL_OPTIONS = {
    # OpenAI rejects tools together with reasoning for this model on chat completions.
    ("openai", "gpt-6-luna"): {"reasoning_effort": "none"},
}


def cost(provider: str, model: str, input_tokens: int, output_tokens: int) -> float | None:
    """USD, or None when the model has no entry in PRICES."""
    if (provider, model) not in PRICES:
        return None
    input_price, output_price = PRICES[provider, model]
    # shortcut: ignores cached-input discounts, so it can overstate; add a price if that matters.
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000
