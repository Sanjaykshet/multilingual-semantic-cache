# Multilingual Semantic Cache for E-commerce FAQ Chatbot

A multilingual E-commerce FAQ chatbot built using **RAG and Semantic Caching**. It uses Sentence Transformers to understand questions in English, Hindi, and Hinglish, and Qdrant to store and retrieve previously generated answers.

When a user asks a similar question again, the chatbot returns the cached answer instead of calling the LLM, reducing response time and unnecessary API calls.

## Tech Stack

- **Python** – Core implementation
- **Sentence Transformers** – Generate multilingual embeddings
- **Qdrant Local** – Store and retrieve vectors
- **Groq API** – Generate answers using an LLM
- **python-dotenv** – Environment configuration

## How It Works

1. A user submits a question.
2. Sentence Transformers converts the question into an embedding.
3. Qdrant searches for a semantically similar question in the cache.
4. If a matching answer is found above the similarity threshold, it is returned directly.
5. Otherwise, the system retrieves relevant FAQs, sends the context to Groq, and generates an answer.
6. The generated answer is stored in the semantic cache for future queries.

The project maintains two separate Qdrant collections:

- `knowledge` – Stores predefined e-commerce FAQs.
- `semantic_cache` – Stores previously asked questions and generated answers.

## Key Features

- **Multilingual Support:** Handles English, Hindi, and Hinglish questions.
- **Semantic Caching:** Identifies similar questions even when their wording differs.
- **Threshold-Based Retrieval:** Controls when a cached answer should be reused.
- **Negation Guard:** Prevents potentially incorrect cache hits for queries with conflicting negation.
- **TTL-Based Expiration:** Automatically ignores expired cache entries.
- **User-Specific Data Protection:** Avoids caching responses containing sensitive customer-specific information.
- **Performance Tracking:** Records cache hits, misses, similarity scores, latency, and LLM usage.

## Project Structure

```text
semantic_cache/
│
├── data/
│   ├── knowledge.txt
│   ├── test_dataset.json
│   └── final_evaluation_results.json
│
├── qdrant_db/          # Local vector database
├── .env
├── .env.example
├── .gitignore
├── config.py
├── ingestion.py
├── retrieval.py
├── llm.py
├── main.py
├── evaluate.py
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/multilingual-semantic-cache.git

cd multilingual-semantic-cache
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as a reference.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

### 5. Run the application

First, ingest the FAQ knowledge base:

```bash
python ingestion.py
```

Start the chatbot:

```bash
python main.py
```

You can now ask questions in English, Hindi, or Hinglish.

## Evaluation

The system was evaluated using **100 labelled questions**:

- 60 paraphrased questions based on the existing FAQs.
- 40 unrelated questions that should not produce cache hits.
- Questions covered English, Hindi, and Hinglish.

Five similarity thresholds were tested to identify a suitable balance between cache hits and incorrect matches.

### Results

| Threshold | Cache Hit Rate | False Hits |
|---|---:|---:|
| 0.75 | 38% | 0 |
| 0.80 | 27% | 0 |
| 0.85 | 15% | 0 |
| 0.90 | 8% | 0 |
| 0.95 | 2% | 0 |

**Selected threshold: 0.75**

At this threshold, the evaluation achieved:

- Cache hit rate: **38%**
- False hits: **0**
- Average cache retrieval latency: **0.41 ms**
- Baseline RAG + Groq average latency: **1061.63 ms**
- LLM calls reduced by **38%**

These results are from the local evaluation environment and may vary depending on hardware and network conditions.

To run the evaluation:

```bash
python evaluate.py --update-readme
```

The evaluation results are saved in `data/final_evaluation_results.json`.

## Fork This Project

If you would like to experiment with or improve this project, you can create your own copy using GitHub.

1. Open this repository on GitHub.
2. Click the **Fork** button in the top-right corner.
3. Select your GitHub account as the destination.
4. Clone your fork:

```bash
git clone https://github.com/YOUR_USERNAME/multilingual-semantic-cache.git
```

5. Navigate to the project directory:

```bash
cd multilingual-semantic-cache
```

6. Follow the installation and setup instructions above.

You can now modify the code, experiment with different embedding models and similarity thresholds, and contribute improvements through pull requests.

## License

This project is open for learning, experimentation, and further development.