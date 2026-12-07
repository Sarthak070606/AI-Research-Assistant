
import os
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()


def get_setting(name, default=None):
    """Read configuration from environment or Streamlit Secrets."""

    value = os.getenv(name)

    if value:
        return value

    try:
        import streamlit as st
        value = st.secrets.get(name, default)
        return value
    except Exception:
        return default


@lru_cache(maxsize=16)
def _build_llm(
    provider: str,
    model: str,
    base_url: str,
    temperature: float,
    api_key: str
):
    try:
        if provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=model,
                base_url=base_url,
                temperature=temperature,
                num_ctx=int(get_setting("OLLAMA_NUM_CTX", "4096")),
                num_predict=int(
                    get_setting("OLLAMA_NUM_PREDICT", "768")
                ),
                keep_alive=get_setting("OLLAMA_KEEP_ALIVE", "10m"),
            )

        elif provider == "openrouter":
            from langchain_openai import ChatOpenAI

            if not api_key:
                raise ValueError(
                    "OPENROUTER_API_KEY is missing from Streamlit Secrets."
                )

            if not model:
                raise ValueError(
                    "Set OPENROUTER_MODEL or select a model in the application."
                )

            return ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                max_retries=2,
                timeout=120,
                default_headers={
                    "HTTP-Referer": "https://github.com/Sarthak070606/AI-Research-Assistant",
                    "X-Title": "AI Research Platform",
                },
            )

        else:
            raise ValueError(
                f"Unsupported LLM provider: {provider}"
            )

    except Exception as exc:
        raise RuntimeError(
            f"Could not initialize {provider}.\n"
            f"Model: {model}\n"
            f"Error: {exc}"
        ) from exc


def get_llm(temperature: float = 0.3, model: str = None):
    """
    Automatically select Ollama locally or OpenRouter in cloud.
    Existing calls to get_llm() remain compatible.
    """

    provider = get_setting("LLM_PROVIDER", "ollama").strip().lower()

    if provider == "openrouter":
        selected_model = (
            model
            or get_setting("OPENROUTER_MODEL")
            or get_setting("LLM_MODEL", "")
        ).strip()

        api_key = get_setting("OPENROUTER_API_KEY", "")

        base_url = "https://openrouter.ai/api/v1"

    elif provider == "ollama":
        selected_model = (
            model
            or get_setting("LLM_MODEL", "phi4-mini:latest")
        ).strip()

        api_key = ""

        base_url = get_setting(
            "OLLAMA_BASE_URL",
            "http://localhost:11434"
        ).strip()

    else:
        raise ValueError(
            f"Invalid LLM_PROVIDER: {provider}. "
            "Choose 'ollama' or 'openrouter'."
        )

    return _build_llm(
        provider,
        selected_model,
        base_url,
        float(temperature),
        api_key,
    )
