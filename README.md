# E-commerce FAQ Chatbot with Semantic Cache (RAG + Qdrant Local + Groq)

An E-commerce FAQ chatbot that extends a Retrieval-Augmented Generation (RAG) pipeline with a persistent **Semantic Cache** backed by **Qdrant Local**. Repeated or paraphrased questions in **English, Hindi, and Hinglish** are answered directly from the semantic cache in milliseconds without calling the Groq LLM.

---

## Technology Stack

- **Language:** Python
- **Embeddings:** `sentence-transformers` (`paraphrase-multilingual-mpnet-base-v2`, 768-dim normalized vectors supporting English, Hindi, and Hinglish)
- **Vector Store:** `qdrant-client` (Qdrant Local persistent storage in `./qdrant_db`)
- **LLM:** `groq` (`openai/gpt-oss-120b`)
- **Configuration:** `python-dotenv`

---

## Project Structure

```text
semantic_cache/
│
├── data/
│   ├── knowledge.txt               # 30 ID-tagged E-commerce FAQ pairs
│   ├── test_dataset.json           # 100 labelled test queries (60 EN/HI/Hinglish + 40 unrelated)
│   └── final_evaluation_results.json # Saved JSON output from evaluate.py
│
├── qdrant_db/               # Persistent Qdrant Local storage (knowledge + semantic_cache)
├── .env                     # API keys (ignored by git)
├── .env.example             # Environment variable template
├── .gitignore
├── config.py                # Env loading, Qdrant Local, Groq, model, TTL & threshold config
├── ingestion.py             # Parses FAQs & ingests into Qdrant `knowledge` collection
├── retrieval.py             # `knowledge` search + `semantic_cache` lookup/store, negation guard, TTL & PII filters
├── llm.py                   # Groq LLM integration with token usage tracking
├── main.py                  # Interactive / CLI RAG + Semantic Cache pipeline with query logging & metrics
├── evaluate.py              # 100-question threshold sweep, negation & hygiene tests, latency comparison
├── README.md
└── requirements.txt
```

---

## Architecture Diagram

```mermaid
flowchart TD
    U[User Question] --> E[Normalize Hinglish & Embed Once<br/>paraphrase-multilingual-mpnet-base-v2]
    E --> SC[Search Qdrant Collection:<br/>semantic_cache]
    SC --> TTL{Expired?}
    TTL -- Yes --> MISS[Cache MISS]
    TTL -- No --> TH{Score >= Threshold<br/>& Negation Guard OK?}
    TH -- Yes --> HIT[Cache HIT<br/>Return Cached Answer]
    TH -- No --> MISS
    MISS --> KB[Search Qdrant Collection:<br/>knowledge]
    KB --> LLM[Call Groq LLM<br/>with Retrieved Context]
    LLM --> HY{Contains User-Specific Info<br/>Order ID / Name / Phone?}
    HY -- No --> STORE[Store Question, Vector,<br/>Answer & TTL in semantic_cache]
    HY -- Yes --> OUT[Return Answer<br/>Skip Caching]
    STORE --> OUT
```

---

## Installation

1. **Navigate to the project directory:**
   ```powershell
   cd e:\RagProject\semantic_cache
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   SIMILARITY_THRESHOLD=0.85
   CACHE_TTL_DAYS=7
   ```

---

## Execution Instructions

### Run the Chatbot (`main.py`)
- **Interactive mode** (ask multiple questions in a session and view cumulative metrics on `exit`):
  ```powershell
  python main.py
  ```
- **Single-question CLI mode:**
  ```powershell
  python main.py "What is the return policy?"
  ```

### Run FAQ Ingestion Only (`ingestion.py`)
```powershell
python ingestion.py
```
`ingestion.py` creates the `knowledge` collection if it does not exist and skips re-embedding when `data/knowledge.txt` and the embedding model have not changed.

### Run the 100-Question Evaluation (`evaluate.py`)
```powershell
python evaluate.py --update-readme
```
This runs the threshold sweep across `0.75, 0.80, 0.85, 0.90, 0.95` using an isolated in-memory Qdrant instance (so the production `semantic_cache` collection is never contaminated), verifies the dataset, negation guard, TTL/PII filters, persistence across restarts, measures live baseline RAG + Groq latency, saves `data/final_evaluation_results.json`, and writes the measured results below.

---

## How the RAG Pipeline Works

1. **Ingestion (`ingestion.py`):** Reads 30 ID-tagged E-commerce FAQ pairs from `data/knowledge.txt`, embeds them using `paraphrase-multilingual-mpnet-base-v2` (768 normalized dimensions), and upserts them into the `knowledge` Qdrant collection.
2. **Retrieval (`retrieval.py`):** On a cache miss, `search()` reuses the already-computed query embedding to fetch the top 3 matching FAQ documents from `knowledge`.
3. **Generation (`llm.py`):** `ask_llm_with_usage()` sends the retrieved context and user question to Groq (`openai/gpt-oss-120b`), returning both the grounded answer and token usage.

---

## How Semantic Caching Works

The `semantic_cache` collection is stored separately from `knowledge` in Qdrant Local (`./qdrant_db`). Each cached point stores:
- **Unique ID** (UUID)
- **Original question**
- **Generated answer**
- **Embedding vector** (768-dim cosine vector)
- **`created_at`** (UTC ISO-8601 timestamp)
- **`expires_at`** (UTC ISO-8601 expiration timestamp based on `CACHE_TTL_DAYS`)

For every incoming question:
1. Embed the question **once**.
2. Query `semantic_cache` for top candidates.
3. Ignore expired entries and check the negation guard.
4. If the top valid match meets `SIMILARITY_THRESHOLD`, return the cached answer immediately (**CACHE HIT**).
5. Otherwise (**CACHE MISS**), run the RAG + Groq pipeline, and store the response in `semantic_cache` unless it contains user-specific data.

---

## Negation Guard

To avoid returning opposite answers for negated queries, `has_negation()` checks both the incoming query and the matched cached question for whole-word negation markers:
`not`, `no`, `never`, `nahi`, `nahin`, `mat` (as well as `cannot` and `n't` contractions).

If one question contains a negation and the other does not (for example, `"Can I get a refund?"` vs `"Can I not get a refund?"`), the cache hit is blocked (`negation_guard`) and the query falls back to RAG + Groq.

---

## TTL & Cache Hygiene

- **Configurable TTL (`CACHE_TTL_DAYS` in `config.py`):** Defaults to `7` days. Every stored entry records `created_at` and `expires_at`. During lookup, `is_expired()` skips any entry whose `expires_at` has passed.
- **User-Specific Filter (`contains_user_specific_info()`):** Queries or answers containing order/tracking IDs (e.g., `#12345`, `ORD-9876`), phone numbers, personal email addresses, or customer names are never written to `semantic_cache`.

---

## Logging & Performance Metrics

Every query logs:
- Question text
- Cache `HIT` or `MISS` (plus reason such as `cache_hit`, `below_threshold`, `negation_guard`, `expired`, `cache_empty`)
- Similarity score
- Response latency (ms)
- Tokens used (when Groq is called)
- Whether Groq was called

`SessionMetrics` in `main.py` tracks total queries, cache hits, cache misses, hit rate, total Groq API calls, LLM calls saved, total tokens used, and average cache hit latency vs. full RAG + LLM latency.

---

## Threshold Evaluation & Performance Results

Run `python evaluate.py --update-readme` to populate this section with live measured results on your machine:

<!-- EVAL_RESULTS_START -->
| Threshold | Total Queries | Cache Hits | Cache Misses | Hit Rate | False Hits | Avg Latency (ms) | P50 Latency (ms) | P95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.75 | 100 | 38 | 62 | 38.0% | 0 | 0.41 | 0.40 | 0.60 |
| 0.80 | 100 | 27 | 73 | 27.0% | 0 | 0.33 | 0.31 | 0.55 |
| 0.85 | 100 | 15 | 85 | 15.0% | 0 | 0.35 | 0.31 | 0.61 |
| 0.90 | 100 | 8 | 92 | 8.0% | 0 | 0.32 | 0.31 | 0.37 |
| 0.95 | 100 | 2 | 98 | 2.0% | 0 | 0.30 | 0.30 | 0.33 |

**Baseline Full RAG + Groq Latency:** Avg `1061.63 ms` | P50 `462.76 ms` | P95 `3886.90 ms`

**Measured Performance Summary:**

> Cache hit rate: 38.0% on 100 test questions at threshold 0.75 with 0 false hits; LLM calls reduced by 38.0%; average latency reduced from 1061.63 ms to 0.41 ms.
<!-- EVAL_RESULTS_END -->
