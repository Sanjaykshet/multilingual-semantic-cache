import atexit
import os
from functools import lru_cache

from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# Load variables from .env
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "knowledge"
CACHE_COLLECTION_NAME = "semantic_cache"

# paraphrase-multilingual-mpnet-base-v2 outputs 768-dimensional vectors
# and provides stronger semantic alignment across English, Hindi, and Hinglish.
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"
EMBEDDING_SIZE = 768

GROQ_MODEL_NAME = "openai/gpt-oss-120b"
DATA_PATH = os.path.join("data", "knowledge.txt")
TEST_DATASET_PATH = os.path.join("data", "test_dataset.json")

# Semantic cache settings
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.85"))
CACHE_TTL_DAYS = int(os.getenv("CACHE_TTL_DAYS", "7"))

NEGATION_WORDS = frozenset({"not", "no", "never", "nahi", "nahin", "mat"})

if not GROQ_API_KEY:
    raise EnvironmentError("Missing required environment variable in .env: GROQ_API_KEY")

try:
    qdrant_client = QdrantClient(path=QDRANT_PATH)
    atexit.register(qdrant_client.close)
except Exception as exc:
    raise ConnectionError(f"Failed to initialize Qdrant client: {exc}") from exc

try:
    groq_client = Groq(api_key=GROQ_API_KEY)
except Exception as exc:
    raise ConnectionError(f"Failed to initialize Groq client: {exc}") from exc


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)
