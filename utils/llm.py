
import os
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()


@lru_cache(maxsize=8)
def _build_llm(model: str, base_url: str, temperature: float):
    try:
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=base_url,
            temperature=temperature,
            num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "4096")),
            num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "768")),
            keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "10m"),
        )

    except Exception as exc:
        raise RuntimeError(
            "Could not initialize Ollama.\n"
            f"Model: {model}\n"
            f"URL: {base_url}\n"
            f"Try: ollama pull {model}\n"
            f"Original error: {exc}"
        ) from exc


def get_llm(temperature: float = 0.3, model: str = None):
    selected_model = model or os.getenv(
        "LLM_MODEL", "phi4-mini:latest"
    )

    base_url = os.getenv(
        "OLLAMA_BASE_URL", "http://localhost:11434"
    ).strip()

    return _build_llm(
        selected_model.strip(),
        base_url,
        float(temperature)
    )
