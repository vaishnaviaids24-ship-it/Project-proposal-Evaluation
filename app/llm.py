"""LLM provider factory (CrewAI/LiteLLM). Swap providers purely through env vars."""
from crewai import LLM

from . import config

DEFAULT_MODELS = {
    "ollama": "llama3.1:8b",
    "gemini": "gemini-1.5-flash",
    "groq": "llama-3.1-70b-versatile",
    "openai": "gpt-4o-mini",
}


def get_llm() -> LLM:
    provider = config.LLM_PROVIDER
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Use one of {sorted(DEFAULT_MODELS)}")
    model = config.LLM_MODEL or DEFAULT_MODELS[provider]
    kwargs = {"model": f"{provider}/{model}", "temperature": 0.1}
    if provider == "ollama":
        kwargs["base_url"] = config.OLLAMA_BASE_URL
    return LLM(**kwargs)
