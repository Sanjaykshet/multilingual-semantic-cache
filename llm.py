from config import GROQ_MODEL_NAME, groq_client


def ask_llm_with_usage(question: str, context: str) -> tuple[str, int | None]:
    """Generate an answer from Groq and return (answer_text, total_tokens)."""
    prompt = f"""
Answer the question using only the information provided below.

Context:
{context}

Question:
{question}

If the answer is not present in the context, say:
"I don't know based on the provided information."
"""

    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )
    except Exception as exc:
        raise RuntimeError(f"Groq API call failed: {exc}") from exc

    answer = response.choices[0].message.content or ""
    tokens_used = response.usage.total_tokens if response.usage else None
    return answer, tokens_used


def ask_llm(question: str, context: str) -> str:
    """Generate an answer from Groq using only the provided context."""
    answer, _ = ask_llm_with_usage(question, context)
    return answer
