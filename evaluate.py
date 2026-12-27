import argparse
import json
import os
import re
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from qdrant_client import QdrantClient

from config import (
    CACHE_COLLECTION_NAME,
    COLLECTION_NAME,
    DATA_PATH,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_SIZE,
    TEST_DATASET_PATH,
    qdrant_client,
)
from ingestion import ingest_documents, parse_faq_entries
from llm import ask_llm_with_usage
from main import SessionMetrics, log_query
from retrieval import (
    embed_text,
    embed_texts,
    ensure_cache_collection_exists,
    has_negation,
    is_expired,
    is_negation_mismatch,
    search,
    search_cache,
    store_in_cache,
)

THRESHOLDS = [0.75, 0.80, 0.85, 0.90, 0.95]
EVAL_CACHE_COLLECTION = "semantic_cache_eval"
CACHE_LATENCY_REPEATS = 5
FINAL_RESULTS_PATH = os.path.join("data", "final_evaluation_results.json")


def split_faq_qa(text: str) -> tuple[str, str]:
    """Extract question and answer strings from 'Question: ... Answer: ...'."""
    match = re.match(r"^Question:\s*(.*?)\s*Answer:\s*(.*)$", text.strip())
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return text.strip(), text.strip()


def load_test_dataset(path: str = TEST_DATASET_PATH) -> list[dict[str, Any]]:
    """Load the labelled 100-question evaluation dataset."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def verify_dataset_integrity(
    faq_entries: list[dict[str, str]],
    test_dataset: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify FAQ count/IDs and 100-question test dataset distribution and labels."""
    faq_ids = [entry["faq_id"] for entry in faq_entries]
    unique_faq_ids = set(faq_ids)

    label_counts = Counter(item["expected_faq_id"] for item in test_dataset)
    language_counts = Counter(item.get("language", "unknown") for item in test_dataset)
    paraphrase_count = sum(1 for item in test_dataset if item["expected_faq_id"] != "none")
    unrelated_count = label_counts.get("none", 0)

    two_per_faq = all(label_counts.get(fid, 0) == 2 for fid in unique_faq_ids)
    no_unknown_labels = all(
        label == "none" or label in unique_faq_ids for label in label_counts
    )
    has_all_languages = all(
        language_counts.get(lang, 0) > 0 for lang in ("en", "hi", "hinglish")
    )

    passed = (
        len(faq_entries) == 30
        and len(unique_faq_ids) == 30
        and len(test_dataset) == 100
        and paraphrase_count == 60
        and unrelated_count == 40
        and two_per_faq
        and no_unknown_labels
        and has_all_languages
    )

    summary = {
        "passed": passed,
        "faq_count": len(faq_entries),
        "unique_faq_ids": len(unique_faq_ids),
        "test_dataset_size": len(test_dataset),
        "paraphrased_questions": paraphrase_count,
        "unrelated_questions": unrelated_count,
        "two_variations_per_faq": two_per_faq,
        "valid_labels": no_unknown_labels,
        "language_distribution": dict(language_counts),
    }
    status = "PASS" if passed else "FAIL"
    print(
        f"\n--- DATASET VERIFICATION ---\n"
        f"[{status}] FAQs={summary['faq_count']} (unique={summary['unique_faq_ids']}), "
        f"Test={summary['test_dataset_size']} (paraphrases={paraphrase_count}, "
        f"unrelated={unrelated_count}), Languages={summary['language_distribution']}"
    )
    return summary


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute average, P50, and P95 latencies in milliseconds."""
    if not latencies_ms:
        return {"avg": 0.0, "p50": 0.0, "p95": 0.0}
    arr = np.array(latencies_ms, dtype=float)
    return {
        "avg": round(float(np.mean(arr)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def build_isolated_eval_cache(
    faq_entries: list[dict[str, str]],
    faq_vectors: list[list[float]],
) -> QdrantClient:
    """Create an isolated in-memory Qdrant cache so production cache stays clean."""
    eval_client = QdrantClient(":memory:")
    ensure_cache_collection_exists(
        client=eval_client,
        collection_name=EVAL_CACHE_COLLECTION,
    )
    for entry, vector in zip(faq_entries, faq_vectors):
        question, answer = split_faq_qa(entry["text"])
        store_in_cache(
            question=question,
            answer=answer,
            query_vector=vector,
            faq_id=entry["faq_id"],
            client=eval_client,
            collection_name=EVAL_CACHE_COLLECTION,
        )
    return eval_client


def evaluate_thresholds(
    faq_entries: list[dict[str, str]],
    test_dataset: list[dict[str, Any]],
    latency_repeats: int = CACHE_LATENCY_REPEATS,
) -> list[dict[str, Any]]:
    """Evaluate cache hit rate, false hits, and repeated latency stats across thresholds."""
    faq_questions = [split_faq_qa(e["text"])[0] for e in faq_entries]
    faq_vectors = embed_texts(faq_questions)

    test_questions = [item["question"] for item in test_dataset]
    test_vectors = embed_texts(test_questions)

    results: list[dict[str, Any]] = []

    for threshold in THRESHOLDS:
        eval_client = build_isolated_eval_cache(faq_entries, faq_vectors)
        total_queries = len(test_dataset)
        cache_hits = 0
        cache_misses = 0
        false_hits = 0
        latencies_ms: list[float] = []

        try:
            for repeat_idx in range(latency_repeats):
                for item, q_vec in zip(test_dataset, test_vectors):
                    question = item["question"]
                    expected_faq_id = item["expected_faq_id"]

                    start = time.perf_counter()
                    res = search_cache(
                        query=question,
                        threshold=threshold,
                        query_vector=q_vec,
                        client=eval_client,
                        collection_name=EVAL_CACHE_COLLECTION,
                    )
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    latencies_ms.append(latency_ms)

                    if repeat_idx == 0:
                        if res["hit"]:
                            cache_hits += 1
                            matched_faq_id = (res["entry"] or {}).get("faq_id")
                            if (
                                expected_faq_id == "none"
                                or matched_faq_id != expected_faq_id
                            ):
                                false_hits += 1
                        else:
                            cache_misses += 1
        finally:
            eval_client.close()

        hit_rate = (cache_hits / total_queries) * 100.0 if total_queries else 0.0
        stats = compute_latency_stats(latencies_ms)

        results.append(
            {
                "threshold": threshold,
                "total_queries": total_queries,
                "cache_hits": cache_hits,
                "cache_misses": cache_misses,
                "hit_rate": round(hit_rate, 2),
                "false_hits": false_hits,
                "avg_latency_ms": round(stats["avg"], 2),
                "p50_latency_ms": round(stats["p50"], 2),
                "p95_latency_ms": round(stats["p95"], 2),
            }
        )

    return results


def select_best_threshold(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select threshold maximizing hit rate while keeping false hits at/near zero."""
    return max(results, key=lambda r: (-r["false_hits"], r["hit_rate"]))


def measure_baseline_rag_latency(
    sample_questions: list[str],
    repeats: int = 2,
) -> dict[str, float]:
    """Measure real Full RAG + Groq LLM latency (avg, P50, P95) across repeats."""
    latencies_ms: list[float] = []
    for _ in range(repeats):
        for question in sample_questions:
            start = time.perf_counter()
            rag_results = search(question, top_k=3)
            context = "\n".join(
                (r.payload or {}).get("text", "")
                for r in rag_results
                if (r.payload or {}).get("text")
            )
            ask_llm_with_usage(question, context)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
    return compute_latency_stats(latencies_ms)


def run_negation_guard_tests() -> dict[str, Any]:
    """Verify negation guard independently blocks hits with explicit Qdrant record checks."""
    print("\n--- NEGATION GUARD TESTS ---")
    eval_client = QdrantClient(":memory:")
    cases_output: list[dict[str, Any]] = []
    all_passed = True
    try:
        test_cases = [
            ("Can I get a refund?", "Can I not get a refund?"),
            ("Is cash on delivery available?", "No cash on delivery option?"),
            ("How can I cancel my order?", "Main apna order cancel nahi kar sakta kya?"),
            ("Can I return a damaged product?", "I never want to return a damaged product"),
            ("How can I apply a discount coupon?", "Discount coupon mat lagao"),
            ("Can I modify my order after placing it?", "Order modify nahin karna hai"),
        ]
        for idx, (cached_q, query_q) in enumerate(test_cases, start=1):
            col = f"neg_test_{idx}"
            entry_id = store_in_cache(
                question=cached_q,
                answer="Sample cached FAQ answer.",
                client=eval_client,
                collection_name=col,
            )
            record_exists = False
            if entry_id is not None:
                count_res = eval_client.count(collection_name=col, exact=True)
                retrieved = eval_client.retrieve(collection_name=col, ids=[entry_id])
                record_exists = (count_res.count == 1) and (len(retrieved) == 1)

            query_has_negation = has_negation(query_q)
            direct_mismatch = is_negation_mismatch(query_q, cached_q)
            res = search_cache(
                query=query_q,
                threshold=0.75,
                client=eval_client,
                collection_name=col,
            )
            passed = (
                entry_id is not None
                and record_exists
                and query_has_negation
                and direct_mismatch
                and (not res["hit"])
                and (res["reason"] == "negation_guard")
            )
            all_passed = all_passed and passed
            status = "PASS" if passed else "FAIL"
            score_val = round(res["score"], 4) if res["score"] is not None else None
            print(
                f"[{status}] Case {idx}: stored={record_exists} | "
                f"cached='{cached_q}' | query='{query_q}' -> "
                f"score={score_val}, hit={res['hit']}, reason={res['reason']}"
            )
            cases_output.append(
                {
                    "case_id": idx,
                    "cached_question": cached_q,
                    "query": query_q,
                    "record_verified_in_qdrant": record_exists,
                    "query_negation_detected": query_has_negation,
                    "similarity_score": score_val,
                    "hit": res["hit"],
                    "reason": res["reason"],
                    "passed": passed,
                }
            )
    finally:
        eval_client.close()

    return {
        "passed": all_passed,
        "total_cases": len(cases_output),
        "passed_cases": sum(1 for c in cases_output if c["passed"]),
        "cases": cases_output,
    }


def run_cache_hygiene_tests() -> dict[str, Any]:
    """Verify TTL expiration and user-specific data filtering."""
    print("\n--- CACHE HYGIENE TESTS (TTL & USER-SPECIFIC FILTER) ---")
    eval_client = QdrantClient(":memory:")
    try:
        past_time = datetime.now(timezone.utc) - timedelta(days=8)
        store_in_cache(
            question="What is the return policy?",
            answer="7 days return policy.",
            ttl_days=7,
            created_at=past_time,
            client=eval_client,
            collection_name="ttl_test",
        )
        ttl_res = search_cache(
            query="What is the return policy?",
            threshold=0.80,
            client=eval_client,
            collection_name="ttl_test",
        )
        ttl_passed = (not ttl_res["hit"]) and (ttl_res["reason"] == "expired")
        print(
            f"[{'PASS' if ttl_passed else 'FAIL'}] TTL Expiration: "
            f"hit={ttl_res['hit']}, reason={ttl_res['reason']}"
        )

        skip_order = store_in_cache(
            question="Where is my order #ORD12345?",
            answer="Order #ORD12345 is in transit.",
            client=eval_client,
            collection_name="hygiene_test",
        )
        skip_name = store_in_cache(
            question="My name is Rahul, when will I get my refund?",
            answer="Hi Rahul, your refund is processing.",
            client=eval_client,
            collection_name="hygiene_test",
        )
        skip_phone = store_in_cache(
            question="Call me on 9876543210 regarding my order",
            answer="We will reach out.",
            client=eval_client,
            collection_name="hygiene_test",
        )
        allow_faq = store_in_cache(
            question="Can I modify my order after placing it?",
            answer="Order modifications are generally unavailable after placement.",
            client=eval_client,
            collection_name="hygiene_test",
        )
        allow_support = store_in_cache(
            question="How can I contact customer support?",
            answer="Contact us by emailing support@example.com.",
            client=eval_client,
            collection_name="hygiene_test",
        )
        hygiene_passed = (
            (skip_order is None)
            and (skip_name is None)
            and (skip_phone is None)
            and (allow_faq is not None)
            and (allow_support is not None)
        )
        print(
            f"[{'PASS' if hygiene_passed else 'FAIL'}] User-Specific Filter: "
            f"order_blocked={skip_order is None}, name_blocked={skip_name is None}, "
            f"phone_blocked={skip_phone is None}, normal_faq_allowed={allow_faq is not None}, "
            f"support_email_allowed={allow_support is not None}"
        )
        return {
            "passed": ttl_passed and hygiene_passed,
            "ttl_expiration": {
                "passed": ttl_passed,
                "hit": ttl_res["hit"],
                "reason": ttl_res["reason"],
            },
            "user_specific_filter": {
                "passed": hygiene_passed,
                "order_id_blocked": skip_order is None,
                "customer_name_blocked": skip_name is None,
                "phone_blocked": skip_phone is None,
                "normal_faq_allowed": allow_faq is not None,
                "support_email_allowed": allow_support is not None,
            },
        }
    finally:
        eval_client.close()


def run_logging_and_metrics_tests() -> bool:
    """Verify request logging and SessionMetrics accounting."""
    print("\n--- LOGGING & METRICS TESTS ---")
    metrics = SessionMetrics()
    metrics.record(hit=False, latency_ms=420.0, groq_called=True, tokens_used=150)
    metrics.record(hit=True, latency_ms=0.35, groq_called=False, tokens_used=0)

    log_query(
        {
            "question": "What is the return policy?",
            "status": "HIT",
            "reason": "cache_hit",
            "similarity_score": 0.94,
            "latency_ms": 0.35,
            "tokens_used": 0,
            "groq_called": False,
            "cached_id": "sample-id",
        }
    )

    passed = (
        metrics.total_queries == 2
        and metrics.cache_hits == 1
        and metrics.cache_misses == 1
        and metrics.total_groq_calls == 1
        and metrics.llm_calls_saved == 1
        and metrics.total_tokens_used == 150
        and metrics.cache_hit_rate == 50.0
    )
    print(f"[{'PASS' if passed else 'FAIL'}] SessionMetrics & Logging verification")
    return passed


def run_functional_verification(
    threshold: float,
    skip_llm: bool,
) -> dict[str, Any]:
    """Verify end-to-end cache miss/insert/hit/paraphrase/unrelated/persistence flows."""
    print("\n--- FUNCTIONAL VERIFICATION ---")
    checks: dict[str, Any] = {}

    collections_separate = (
        COLLECTION_NAME != CACHE_COLLECTION_NAME
        and qdrant_client.collection_exists(COLLECTION_NAME)
    )
    checks["collection_separation"] = collections_separate

    with tempfile.TemporaryDirectory() as tmp_dir:
        func_col = CACHE_COLLECTION_NAME
        client_a = QdrantClient(path=tmp_dir)
        try:
            q_miss = "What is the return policy?"
            vec_miss = embed_text(q_miss)
            miss_res = search_cache(
                query=q_miss,
                threshold=threshold,
                query_vector=vec_miss,
                client=client_a,
                collection_name=func_col,
            )

            rag_results = search(q_miss, top_k=3, query_vector=vec_miss)
            context = "\n".join(
                (r.payload or {}).get("text", "")
                for r in rag_results
                if (r.payload or {}).get("text")
            )

            if skip_llm:
                answer = (
                    "Most eligible products can be returned within 7 days of delivery."
                )
                tokens_used = None
                groq_ok = True
            else:
                answer, tokens_used = ask_llm_with_usage(q_miss, context)
                groq_ok = bool(answer.strip()) and (
                    tokens_used is None or tokens_used > 0
                )

            checks["cache_miss_and_groq"] = (not miss_res["hit"]) and groq_ok

            stored_id = store_in_cache(
                question=q_miss,
                answer=answer,
                query_vector=vec_miss,
                client=client_a,
                collection_name=func_col,
            )
            stored_count = client_a.count(collection_name=func_col, exact=True).count
            retrieved_points = (
                client_a.retrieve(
                    collection_name=func_col,
                    ids=[stored_id],
                    with_payload=True,
                    with_vectors=True,
                )
                if stored_id is not None
                else []
            )
            checks["cache_insertion"] = (stored_id is not None) and (
                stored_count == 1
            ) and (len(retrieved_points) == 1)

            repeat_res = search_cache(
                query=q_miss,
                threshold=threshold,
                query_vector=vec_miss,
                client=client_a,
                collection_name=func_col,
            )
            checks["repeated_question_hit"] = repeat_res["hit"]

            para_query = "What is your policy for returning a product?"
            vec_para = embed_text(para_query)
            para_neg_mismatch = is_negation_mismatch(para_query, q_miss)
            para_ttl_expired = (
                is_expired(retrieved_points[0].payload or {})
                if retrieved_points
                else True
            )
            col_info = client_a.get_collection(func_col)
            vectors_cfg = col_info.config.params.vectors
            col_dim = getattr(vectors_cfg, "size", None)
            col_dist = str(getattr(vectors_cfg, "distance", ""))

            para_res = search_cache(
                query=para_query,
                threshold=threshold,
                query_vector=vec_para,
                client=client_a,
                collection_name=func_col,
            )
            checks["paraphrase_hit"] = para_res["hit"]

            paraphrase_diagnostics = {
                "cached_question": q_miss,
                "test_paraphrase": para_query,
                "similarity_score": (
                    round(para_res["score"], 4)
                    if para_res["score"] is not None
                    else None
                ),
                "configured_threshold": threshold,
                "reason": para_res["reason"],
                "hit": para_res["hit"],
                "collection_name": func_col,
                "record_present_in_qdrant": len(retrieved_points) == 1,
                "embedding_model": EMBEDDING_MODEL_NAME,
                "cached_vector_dim": len(vec_miss),
                "paraphrase_vector_dim": len(vec_para),
                "collection_vector_dim": col_dim,
                "expected_vector_dim": EMBEDDING_SIZE,
                "qdrant_distance": col_dist,
                "negation_mismatch": para_neg_mismatch,
                "ttl_expired": para_ttl_expired,
            }
            print(
                "\n[PARAPHRASE DIAGNOSTICS]\n"
                f"  Cached Question      : {q_miss}\n"
                f"  Test Paraphrase      : {para_query}\n"
                f"  Similarity Score     : {paraphrase_diagnostics['similarity_score']}\n"
                f"  Configured Threshold : {threshold}\n"
                f"  Result / Reason      : hit={para_res['hit']}, reason={para_res['reason']}\n"
                f"  Model / Dims / Dist  : {EMBEDDING_MODEL_NAME} | "
                f"dims=({len(vec_miss)}, {len(vec_para)}, qdrant={col_dim}) | {col_dist}\n"
                f"  Negation Mismatch    : {para_neg_mismatch} | TTL Expired: {para_ttl_expired}"
            )

            unrelated_res = search_cache(
                query="What is the capital city of Japan?",
                threshold=threshold,
                client=client_a,
                collection_name=func_col,
            )
            checks["unrelated_question_miss"] = not unrelated_res["hit"]
        finally:
            client_a.close()

        # Reopen from the same disk path to verify persistence across restart
        client_b = QdrantClient(path=tmp_dir)
        try:
            persist_res = search_cache(
                query="What is the return policy?",
                threshold=threshold,
                client=client_b,
                collection_name=func_col,
            )
            checks["persistence_after_restart"] = persist_res["hit"]
        finally:
            client_b.close()

    all_passed = all(bool(v) for v in checks.values())
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    return {
        "passed": all_passed,
        "checks": checks,
        "paraphrase_diagnostics": paraphrase_diagnostics,
    }


def format_markdown_table(results: list[dict[str, Any]]) -> str:
    """Format threshold evaluation results as a Markdown table."""
    lines = [
        "| Threshold | Total Queries | Cache Hits | Cache Misses | Hit Rate | False Hits | Avg Latency (ms) | P50 Latency (ms) | P95 Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['threshold']:.2f} | {r['total_queries']} | {r['cache_hits']} | "
            f"{r['cache_misses']} | {r['hit_rate']:.1f}% | {r['false_hits']} | "
            f"{r['avg_latency_ms']:.2f} | {r['p50_latency_ms']:.2f} | "
            f"{r['p95_latency_ms']:.2f} |"
        )
    return "\n".join(lines)


def update_readme_results(
    results: list[dict[str, Any]],
    summary_line: str,
    rag_stats: dict[str, float] | None = None,
    readme_path: str = "README.md",
) -> None:
    """Replace the measured results block inside README.md."""
    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()

    rag_note = ""
    if rag_stats is not None:
        rag_note = (
            f"\n\n**Baseline Full RAG + Groq Latency:** "
            f"Avg `{rag_stats['avg']:.2f} ms` | P50 `{rag_stats['p50']:.2f} ms` | "
            f"P95 `{rag_stats['p95']:.2f} ms`"
        )

    block = (
        "<!-- EVAL_RESULTS_START -->\n"
        f"{format_markdown_table(results)}{rag_note}\n\n"
        f"**Measured Performance Summary:**\n\n"
        f"> {summary_line}\n"
        "<!-- EVAL_RESULTS_END -->"
    )
    pattern = re.compile(
        r"<!-- EVAL_RESULTS_START -->.*?<!-- EVAL_RESULTS_END -->",
        re.DOTALL,
    )
    if not pattern.search(content):
        raise ValueError("Evaluation markers not found in README.md")

    updated = pattern.sub(block, content, count=1)
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(updated)
    print(f"\nUpdated {readme_path} with actual measured evaluation results.")


def save_final_results(
    payload: dict[str, Any],
    output_path: str = FINAL_RESULTS_PATH,
) -> None:
    """Save complete evaluation and verification results as JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved final evaluation results to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Semantic Cache thresholds, latency percentiles, and guards."
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip live Groq API calls for baseline RAG+LLM latency measurement.",
    )
    parser.add_argument(
        "--update-readme",
        action="store_true",
        help="Write the measured results table and summary into README.md.",
    )
    args = parser.parse_args()

    try:
        ingest_documents(DATA_PATH)
        faq_entries = parse_faq_entries(DATA_PATH)
        test_dataset = load_test_dataset(TEST_DATASET_PATH)

        dataset_summary = verify_dataset_integrity(faq_entries, test_dataset)

        print(
            f"\nRunning threshold evaluation on {len(test_dataset)} questions "
            f"across thresholds {THRESHOLDS} ({CACHE_LATENCY_REPEATS} repeats each)..."
        )
        results = evaluate_thresholds(faq_entries, test_dataset)

        print("\nTHRESHOLD COMPARISON TABLE")
        print(format_markdown_table(results))

        best = select_best_threshold(results)
        print(
            f"\nRecommended Threshold: {best['threshold']:.2f} "
            f"(Hit Rate: {best['hit_rate']:.1f}%, False Hits: {best['false_hits']})"
        )

        neg_results = run_negation_guard_tests()
        hygiene_results = run_cache_hygiene_tests()
        metrics_ok = run_logging_and_metrics_tests()
        functional_results = run_functional_verification(
            threshold=best["threshold"],
            skip_llm=args.skip_llm,
        )

        rag_stats: dict[str, float] | None = None
        if args.skip_llm:
            avg_rag_ms_str = "N/A (--skip-llm)"
        else:
            sample_questions = [
                test_dataset[0]["question"],
                test_dataset[2]["question"],
                test_dataset[12]["question"],
                test_dataset[40]["question"],
                test_dataset[60]["question"],
            ]
            print(
                f"\nMeasuring baseline Full RAG + Groq LLM latency on "
                f"{len(sample_questions)} sample queries (2 repeats = 10 calls)..."
            )
            rag_stats = measure_baseline_rag_latency(sample_questions, repeats=2)
            avg_rag_ms_str = f"{rag_stats['avg']:.2f}"
            print(
                f"Baseline RAG+Groq Latency -> Avg: {rag_stats['avg']:.2f} ms | "
                f"P50: {rag_stats['p50']:.2f} ms | P95: {rag_stats['p95']:.2f} ms"
            )

        summary_line = (
            f"Cache hit rate: {best['hit_rate']:.1f}% on {best['total_queries']} test questions "
            f"at threshold {best['threshold']:.2f} with {best['false_hits']} false hits; "
            f"LLM calls reduced by {best['hit_rate']:.1f}%; "
            f"average latency reduced from {avg_rag_ms_str} ms to {best['avg_latency_ms']:.2f} ms."
        )
        print("\nPerformance Summary:")
        print(summary_line)

        overall_passed = (
            dataset_summary["passed"]
            and neg_results["passed"]
            and hygiene_results["passed"]
            and metrics_ok
            and functional_results["passed"]
        )
        overall_status = "PASS" if overall_passed else "FAIL"
        print(f"\nOVERALL TEST STATUS: {overall_status}")

        final_payload = {
            "evaluation_date": datetime.now(timezone.utc).isoformat(),
            "embedding_model": EMBEDDING_MODEL_NAME,
            "dataset_size": len(test_dataset),
            "dataset_verification": dataset_summary,
            "threshold_comparison": results,
            "recommended_threshold": best["threshold"],
            "negation_guard_results": neg_results,
            "cache_hygiene_results": hygiene_results,
            "functional_verification": functional_results,
            "performance_metrics": {
                "recommended_threshold_hit_rate_percent": best["hit_rate"],
                "recommended_threshold_false_hits": best["false_hits"],
                "llm_calls_reduced_percent": best["hit_rate"],
                "cache_latency_ms": {
                    "avg": best["avg_latency_ms"],
                    "p50": best["p50_latency_ms"],
                    "p95": best["p95_latency_ms"],
                },
                "baseline_rag_llm_latency_ms": rag_stats,
                "logging_metrics_passed": metrics_ok,
                "summary": summary_line,
            },
            "overall_test_status": overall_status,
        }
        save_final_results(final_payload)

        if args.update_readme:
            update_readme_results(results, summary_line, rag_stats=rag_stats)
    finally:
        qdrant_client.close()


if __name__ == "__main__":
    main()
