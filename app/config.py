"""Central configuration, read from environment variables / .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _path(name: str, default: Path) -> Path:
    return Path(os.getenv(name, str(default)))


DATA_DIR = _path("DATA_DIR", BASE_DIR / "data")
DOCS_DIR = _path("DOCS_DIR", DATA_DIR / "documents")
RESULTS_DIR = _path("RESULTS_DIR", DATA_DIR / "results")
CHROMA_DIR = _path("CHROMA_DIR", DATA_DIR / "chroma")
RUBRIC_PATH = _path("RUBRIC_PATH", BASE_DIR / "config" / "rubric.json")

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# RAG
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "default").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
TOP_K = int(os.getenv("RAG_TOP_K", "4"))
RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.2"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# A2A
A2A_URL = os.getenv("A2A_TECH_REVIEWER_URL", "http://localhost:9001")
A2A_TIMEOUT = float(os.getenv("A2A_TIMEOUT_SECONDS", "240"))
A2A_API_KEY = os.getenv("A2A_API_KEY", "").strip()
A2A_FALLBACK_LOCAL = os.getenv("A2A_FALLBACK_LOCAL", "false").lower() in ("1", "true", "yes")

# Backend
API_KEY = os.getenv("API_KEY", "").strip()

for _d in (DATA_DIR, DOCS_DIR, RESULTS_DIR, CHROMA_DIR):
    _d.mkdir(parents=True, exist_ok=True)
