import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from qdrant_client.models import Distance, PointStruct, VectorParams

from config import (
    CACHE_COLLECTION_NAME,
    CACHE_TTL_DAYS,
    COLLECTION_NAME,
    EMBEDDING_SIZE,
    NEGATION_WORDS,
    SIMILARITY_THRESHOLD,
    get_embedding_model,
    qdrant_client,
)

_ALLOWLISTED_EMAILS = {"support@example.com"}

_ORDER_ID_PATTERN = re.compile(
    r"(?:#(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,}\b|\b(?:ord|txn|trxn|awb)[-_#:\s]*\d[A-Z0-9-]{2,}\b|\b(?:order|tracking|invoice|transaction)\s*(?:id|no|number|#)?\s*[:#-]?\s*(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,}\b)",
    re.IGNORECASE,
)
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?\d{10}(?!\d)")
_CUSTOMER_NAME_PATTERN = re.compile(
    r"(?:\b(?:my name is|customer name\s*:|order for)\s+[A-Z][a-z]{1,}|\b(?:Dear|Hi|Hello)\s+[A-Z][a-z]{1,}\s*,)"
)


_HINGLISH_MAP = {
    "mera": "my",
    "meri": "my",
    "apna": "my",
    "apne": "my",
    "kahan": "where",
    "kaise": "how",
    "kab": "when",
    "kyun": "why",
    "kya": "what",
    "kitne": "how many",
    "din": "days",
    "samay": "time",
    "nahi": "not",
    "nahin": "not",
    "mat": "do not",
    "wapas": "return",
    "paise": "money",
    "kharab": "damaged",
    "galat": "wrong",
    "bina": "without",
    "bill": "invoice",
    "pahuncha": "arrived",
    "milne": "receiving",
    "milti": "available",
    "lagta": "charged",
    "karu": "do",
    "karein": "do",
    "karna": "do",
    "kar": "can",
    "sakta": "can",
    "sakte": "can",
    "hoga": "will happen",
    "ho": "be",
    "hain": "are",
    "hai": "is",
    "mein": "in",
    "par": "on",
    "ke": "of",
    "ka": "of",
    "baad": "after",
    "abhi": "now",
    "se": "from",
    "toh": "then",
    "ya": "or",
}
_HINGLISH_TOKEN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _HINGLISH_MAP) + r")\b",
    re.IGNORECASE,
)


def normalize_for_embedding(text: str) -> str:
    """Normalize Romanized Hinglish tokens to improve cross-lingual embedding alignment."""
    return _HINGLISH_TOKEN_PATTERN.sub(
        lambda m: _HINGLISH_MAP[m.group(0).lower()],
        text.strip(),
    )


def embed_text(text: str) -> list[float]:
    """Generate a normalized embedding vector for the given text."""
    if not text or not text.strip():
        raise ValueError("Text to embed cannot be empty.")
    model = get_embedding_model()
    normalized = normalize_for_embedding(text)
    return model.encode(normalized, normalize_embeddings=True).tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-generate normalized embedding vectors for a list of texts."""
    if not texts:
        return []
    model = get_embedding_model()
    normalized = [normalize_for_embedding(t) for t in texts]
    return [vec.tolist() for vec in model.encode(normalized, normalize_embeddings=True)]


def has_negation(text: str) -> bool:
    """Return True if the text contains a negation keyword or contraction."""
    tokens = re.findall(r"[a-zA-Z0-9']+", text.lower())
    for token in tokens:
        if token in NEGATION_WORDS or token == "cannot" or token.endswith("n't"):
            return True
    return False


def is_negation_mismatch(query: str, cached_question: str) -> bool:
    """Prevent a cache hit when one question is negated and the other is not."""
    return has_negation(query) != has_negation(cached_question)


def is_expired(payload: dict[str, Any], now: datetime | None = None) -> bool:
    """Return True if a cached entry's expiration timestamp has passed."""
    expires_at_raw = payload.get("expires_at")
    if not expires_at_raw:
        return False

    current_time = now or datetime.now(timezone.utc)
    try:
        expires_at = datetime.fromisoformat(expires_at_raw)
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        return current_time >= expires_at
    except ValueError:
        return True


def contains_user_specific_info(text: str) -> bool:
    """Detect order IDs, phone numbers, personal emails, or customer names."""
    if not text:
        return False

    if _ORDER_ID_PATTERN.search(text):
        return True

    if _PHONE_PATTERN.search(text):
        return True

    for email in _EMAIL_PATTERN.findall(text):
        if email.lower() not in _ALLOWLISTED_EMAILS:
            return True

    if _CUSTOMER_NAME_PATTERN.search(text):
        return True

    return False


def ensure_cache_collection_exists(
    client: Any = None,
    collection_name: str = CACHE_COLLECTION_NAME,
) -> None:
    """Create semantic_cache if missing, or recreate if vector size changed."""
    active_client = client or qdrant_client
    if not active_client.collection_exists(collection_name):
        active_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=EMBEDDING_SIZE,
                distance=Distance.COSINE,
            ),
        )
        return

    info = active_client.get_collection(collection_name)
    vectors_cfg = info.config.params.vectors
    current_size = getattr(vectors_cfg, "size", None)
    if current_size is not None and current_size != EMBEDDING_SIZE:
        active_client.delete_collection(collection_name)
        active_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=EMBEDDING_SIZE,
                distance=Distance.COSINE,
            ),
        )


def search(
    query: str,
    top_k: int = 3,
    query_vector: list[float] | None = None,
    client: Any = None,
    collection_name: str = COLLECTION_NAME,
):
    """Search the knowledge collection for the top_k most relevant FAQ documents."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    active_client = client or qdrant_client
    vector = query_vector if query_vector is not None else embed_text(query)

    try:
        results = active_client.query_points(
            collection_name=collection_name,
            query=vector,
            limit=top_k,
            with_payload=True,
        ).points
    except Exception as exc:
        raise RuntimeError(f"Qdrant search failed: {exc}") from exc

    return results


def search_cache(
    query: str,
    threshold: float = SIMILARITY_THRESHOLD,
    query_vector: list[float] | None = None,
    top_k: int = 5,
    client: Any = None,
    collection_name: str = CACHE_COLLECTION_NAME,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Search semantic_cache for a valid, non-expired, non-negation-mismatched match."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    active_client = client or qdrant_client
    if not active_client.collection_exists(collection_name):
        return {"hit": False, "score": None, "entry": None, "reason": "cache_empty"}

    vector = query_vector if query_vector is not None else embed_text(query)

    try:
        candidates = active_client.query_points(
            collection_name=collection_name,
            query=vector,
            limit=top_k,
            with_payload=True,
        ).points
    except Exception as exc:
        raise RuntimeError(f"Semantic cache search failed: {exc}") from exc

    if not candidates:
        return {"hit": False, "score": None, "entry": None, "reason": "cache_empty"}

    best_score: float | None = None
    saw_expired = False
    negation_blocked = False

    for point in candidates:
        payload = point.payload or {}
        if is_expired(payload, now=now):
            saw_expired = True
            continue

        score = float(point.score)
        if best_score is None:
            best_score = score

        cached_question = payload.get("question", "")
        negation_mismatch = is_negation_mismatch(query, cached_question)
        if negation_mismatch:
            negation_blocked = True

        if score < threshold:
            break

        if negation_mismatch:
            continue

        return {
            "hit": True,
            "score": score,
            "entry": payload,
            "reason": "cache_hit",
        }

    if negation_blocked:
        reason = "negation_guard"
    elif best_score is None and saw_expired:
        reason = "expired"
    elif best_score is not None:
        reason = "below_threshold"
    else:
        reason = "cache_empty"

    return {"hit": False, "score": best_score, "entry": None, "reason": reason}


def store_in_cache(
    question: str,
    answer: str,
    query_vector: list[float] | None = None,
    ttl_days: int = CACHE_TTL_DAYS,
    faq_id: str | None = None,
    client: Any = None,
    collection_name: str = CACHE_COLLECTION_NAME,
    created_at: datetime | None = None,
) -> str | None:
    """Store a question, vector, answer, and timestamps in semantic_cache if cacheable."""
    if contains_user_specific_info(question) or contains_user_specific_info(answer):
        return None

    active_client = client or qdrant_client
    ensure_cache_collection_exists(client=active_client, collection_name=collection_name)

    vector = query_vector if query_vector is not None else embed_text(question)
    entry_id = str(uuid.uuid4())
    timestamp = created_at or datetime.now(timezone.utc)
    expires_at = (
        (timestamp + timedelta(days=ttl_days)).isoformat()
        if ttl_days is not None and ttl_days > 0
        else None
    )

    payload: dict[str, Any] = {
        "id": entry_id,
        "question": question,
        "answer": answer,
        "created_at": timestamp.isoformat(),
        "expires_at": expires_at,
    }
    if faq_id is not None:
        payload["faq_id"] = faq_id

    try:
        active_client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=entry_id,
                    vector=vector,
                    payload=payload,
                )
            ],
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to store entry in semantic cache: {exc}") from exc

    return entry_id
