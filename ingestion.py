import hashlib
import os

from qdrant_client.models import Distance, PointStruct, VectorParams

from config import (
    COLLECTION_NAME,
    DATA_PATH,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_SIZE,
    get_embedding_model,
    qdrant_client,
)


def _compute_file_hash(file_path: str) -> str:
    """Return the SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_collection_exists() -> None:
    """Create the knowledge collection if missing, or recreate if vector size changed."""
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=EMBEDDING_SIZE,
                distance=Distance.COSINE,
            ),
        )
        print(f"Created collection: {COLLECTION_NAME}")
        return

    info = qdrant_client.get_collection(COLLECTION_NAME)
    vectors_cfg = info.config.params.vectors
    current_size = getattr(vectors_cfg, "size", None)
    if current_size is not None and current_size != EMBEDDING_SIZE:
        print(
            f"Vector dimension changed ({current_size} -> {EMBEDDING_SIZE}); "
            f"recreating collection: {COLLECTION_NAME}"
        )
        qdrant_client.delete_collection(COLLECTION_NAME)
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=EMBEDDING_SIZE,
                distance=Distance.COSINE,
            ),
        )
    else:
        print(f"Using existing collection: {COLLECTION_NAME}")


def parse_faq_entries(file_path: str = DATA_PATH) -> list[dict[str, str]]:
    """Parse FAQ lines with optional 'FAQ-XX | ...' IDs from the knowledge file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Knowledge file not found: {file_path}")

    entries: list[dict[str, str]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if "|" in stripped:
                faq_id, text = stripped.split("|", 1)
                entries.append({"faq_id": faq_id.strip(), "text": text.strip()})
            else:
                entries.append(
                    {"faq_id": f"FAQ-{len(entries) + 1:02d}", "text": stripped}
                )
    return entries


def load_documents(file_path: str = DATA_PATH) -> list[str]:
    """Load non-empty FAQ text entries from the knowledge text file."""
    entries = parse_faq_entries(file_path)
    documents = [entry["text"] for entry in entries]
    print(f"Loaded {len(documents)} documents from {file_path}")
    return documents


def _is_knowledge_up_to_date(expected_count: int, source_hash: str) -> bool:
    """Check whether the knowledge collection already matches the file and model."""
    count_result = qdrant_client.count(collection_name=COLLECTION_NAME, exact=True)
    if count_result.count != expected_count or expected_count == 0:
        return False

    records, _ = qdrant_client.scroll(
        collection_name=COLLECTION_NAME,
        limit=1,
        with_payload=True,
        with_vectors=False,
    )
    if not records:
        return False

    payload = records[0].payload or {}
    return (
        payload.get("source_hash") == source_hash
        and payload.get("model") == EMBEDDING_MODEL_NAME
    )


def ingest_documents(file_path: str = DATA_PATH, force: bool = False) -> int:
    """Ensure collection exists, embed FAQs if needed, and upsert them to Qdrant."""
    ensure_collection_exists()
    entries = parse_faq_entries(file_path)
    print(f"Loaded {len(entries)} documents from {file_path}")

    if not entries:
        print(f"Warning: {file_path} is empty. No documents uploaded to Qdrant.")
        return 0

    source_hash = _compute_file_hash(file_path)
    if not force and _is_knowledge_up_to_date(len(entries), source_hash):
        print("Knowledge collection is already up to date; skipping re-embedding.")
        return len(entries)

    print("Loading embedding model...")
    model = get_embedding_model()
    print("Embedding model ready!")

    texts = [entry["text"] for entry in entries]
    embeddings = model.encode(texts, normalize_embeddings=True)
    print(f"Generated {len(embeddings)} embeddings (size: {len(embeddings[0])})")

    points = [
        PointStruct(
            id=i + 1,
            vector=embedding.tolist(),
            payload={
                "faq_id": entries[i]["faq_id"],
                "text": entries[i]["text"],
                "model": EMBEDDING_MODEL_NAME,
                "source_hash": source_hash,
            },
        )
        for i, embedding in enumerate(embeddings)
    ]

    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )
    print(f"Uploaded {len(points)} documents to Qdrant!")
    return len(points)


if __name__ == "__main__":
    try:
        ingest_documents()
    finally:
        qdrant_client.close()
