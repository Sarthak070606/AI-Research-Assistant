import os
from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "phi4-mini:latest")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
MAX_ITERATIONS = max(1, int(os.getenv("MAX_ITERATIONS", "1")))
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
RESEARCH_WORKERS = max(1, int(os.getenv("RESEARCH_WORKERS", "1")))
TAVILY_CACHE_TTL = int(os.getenv("TAVILY_CACHE_TTL", "600"))
