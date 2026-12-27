import sys
import time
from dataclasses import dataclass, field
from typing import Any

from config import SIMILARITY_THRESHOLD, qdrant_client
from ingestion import ingest_documents
from llm import ask_llm_with_usage
from retrieval import (
    embed_text,
    ensure_cache_collection_exists,
    search,
    search_cache,
    store_in_cache,
)

DEFAULT_QUESTION = "How can I track my order?"


@dataclass
class SessionMetrics:
    """Track cumulative semantic cache and RAG performance metrics."""

    total_queries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    total_groq_calls: int = 0
    total_tokens_used: int = 0
    hit_latencies_ms: list[float] = field(default_factory=list)
    miss_latencies_ms: list[float] = field(default_factory=list)

    @property
    def llm_calls_saved(self) -> int:
        return self.cache_hits

    @property
    def cache_hit_rate(self) -> float:
        if self.total_queries == 0:
            return 0.0
        return (self.cache_hits / self.total_queries) * 100.0

    @property
    def avg_hit_latency_ms(self) -> float:
        if not self.hit_latencies_ms:
            return 0.0
        return sum(self.hit_latencies_ms) / len(self.hit_latencies_ms)

    @property
    def avg_miss_latency_ms(self) -> float:
        if not self.miss_latencies_ms:
            return 0.0
        return sum(self.miss_latencies_ms) / len(self.miss_latencies_ms)

    def record(
        self,
        hit: bool,
        latency_ms: float,
        groq_called: bool,
        tokens_used: int | None,
    ) -> None:
        self.total_queries += 1
        if hit:
            self.cache_hits += 1
            self.hit_latencies_ms.append(latency_ms)
        else:
            self.cache_misses += 1
            self.miss_latencies_ms.append(latency_ms)

        if groq_called:
            self.total_groq_calls += 1
        if tokens_used:
            self.total_tokens_used += tokens_used

    def print_summary(self) -> None:
        print("\n" + "=" * 55)
        print("SESSION METRICS SUMMARY")
        print("=" * 55)
        print(f"Total Queries       : {self.total_queries}")
        print(f"Cache Hits          : {self.cache_hits}")
        print(f"Cache Misses        : {self.cache_misses}")
        print(f"Cache Hit Rate      : {self.cache_hit_rate:.2f}%")
        print(f"Total Groq API Calls: {self.total_groq_calls}")
        print(f"LLM Calls Saved     : {self.llm_calls_saved}")
        print(f"Total Tokens Used   : {self.total_tokens_used}")
        if self.hit_latencies_ms:
            print(f"Avg Cache Hit Time  : {self.avg_hit_latency_ms:.2f} ms")
        if self.miss_latencies_ms:
            print(f"Avg RAG+LLM Time    : {self.avg_miss_latency_ms:.2f} ms")
        print("=" * 55)


def log_query(record: dict[str, Any]) -> None:
    """Print structured log details for a single processed query."""
    score_display = (
        f"{record['similarity_score']:.4f}"
        if record["similarity_score"] is not None
        else "N/A"
    )
    tokens_display = (
        str(record["tokens_used"]) if record["tokens_used"] is not None else "N/A"
    )
    print("\n[QUERY LOG]")
    print(f"  Question         : {record['question']}")
    print(f"  Cache Status     : {record['status']} ({record['reason']})")
    print(f"  Similarity Score : {score_display}")
    print(f"  Response Latency : {record['latency_ms']:.2f} ms")
    print(f"  Tokens Used      : {tokens_display}")
    print(f"  Groq Called      : {record['groq_called']}")
    if record["status"] == "MISS":
        print(f"  Cached Entry ID  : {record['cached_id'] or 'Skipped (hygiene)'}")


def answer_question(
    question: str,
    metrics: SessionMetrics | None = None,
    threshold: float = SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Process a user question through semantic cache first, then RAG + Groq on miss."""
    start = time.perf_counter()
    query_vector = embed_text(question)

    cache_result = search_cache(
        query=question,
        threshold=threshold,
        query_vector=query_vector,
    )

    if cache_result["hit"]:
        answer = cache_result["entry"]["answer"]
        status = "HIT"
        reason = cache_result["reason"]
        similarity_score = cache_result["score"]
        groq_called = False
        tokens_used: int | None = 0
        cached_id = cache_result["entry"].get("id")
        rag_results = []
    else:
        status = "MISS"
        reason = cache_result["reason"]
        similarity_score = cache_result["score"]

        rag_results = search(question, top_k=3, query_vector=query_vector)
        context = "\n".join(
            (result.payload or {}).get("text", "")
            for result in rag_results
            if (result.payload or {}).get("text")
        )

        answer, tokens_used = ask_llm_with_usage(question, context)
        groq_called = True

        cached_id = store_in_cache(
            question=question,
            answer=answer,
            query_vector=query_vector,
        )

    latency_ms = (time.perf_counter() - start) * 1000.0

    if metrics is not None:
        metrics.record(
            hit=(status == "HIT"),
            latency_ms=latency_ms,
            groq_called=groq_called,
            tokens_used=tokens_used,
        )

    record = {
        "question": question,
        "status": status,
        "reason": reason,
        "similarity_score": similarity_score,
        "latency_ms": latency_ms,
        "tokens_used": tokens_used,
        "groq_called": groq_called,
        "cached_id": cached_id,
        "answer": answer,
        "rag_results": rag_results,
    }
    log_query(record)
    return record


def main() -> None:
    metrics = SessionMetrics()
    try:
        ingest_documents()
        ensure_cache_collection_exists()

        if len(sys.argv) > 1:
            question = " ".join(sys.argv[1:]).strip()
            result = answer_question(question, metrics=metrics)
            print("\nFinal Answer:")
            print(result["answer"])
            metrics.print_summary()
            return

        print(
            "\nE-commerce FAQ Chatbot ready. "
            "Type a question, press Enter for default, or type 'exit' to quit."
        )
        while True:
            try:
                user_input = input("\nQuestion: ").strip()
            except EOFError:
                break

            if user_input.lower() in {"exit", "quit"}:
                break

            question = user_input or DEFAULT_QUESTION
            result = answer_question(question, metrics=metrics)
            print("\nFinal Answer:")
            print(result["answer"])

        metrics.print_summary()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        qdrant_client.close()


if __name__ == "__main__":
    main()
