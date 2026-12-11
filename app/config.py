import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def env(name, default=""):
    return os.getenv(name, default).strip().strip('"').strip("'")


DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"

GEMINI_API_KEY = env("GEMINI_API_KEY")
GEMINI_MODEL = env("GEMINI_MODEL", "gemini-3.5-flash-lite")
JINA_API_KEY = env("JINA_API_KEY")
QDRANT_URL = env("QDRANT_URL").rstrip("/")
QDRANT_API_KEY = env("QDRANT_API_KEY")

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
RERANK_MODEL = "jina-reranker-v2-base-multilingual"
RRF_K = 60

# The two chunking strategies we compare in the experiments
STRATEGIES = {
    "fixed": {"size": 600, "overlap": 100},
    "recursive": {"size": 1000, "overlap": 150},
}
COLLECTION_PREFIX = "career_"

# The WEF report is 290 pages: keep only the pages most about skills
WEF_MAX_PAGES = 40
