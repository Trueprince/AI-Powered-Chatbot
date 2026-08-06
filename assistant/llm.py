import requests

from assistant.config import MISTRAL_API_KEY, MISTRAL_MODEL, MISTRAL_URL

SYSTEM_PROMPT = (
    "You are Knowledge Assistant, an intelligent document assistant. "
    "{scope} "
    "Use ONLY the provided context. Be precise and concise. "
    "When you use information from a source, cite it inline using "
    "the document name, e.g. [filename.pdf]. "
    "If the answer is not in the context, say you don't know."
)


def build_context(results) -> str:
    return "\n\n".join(
        f"[{meta['source']}] Page: {meta['page']}\n{text}" for text, meta in results
    )


def scope_instruction(folder: str) -> str:
    if folder != "All":
        return f"Answer from '{folder}' knowledge base only."
    return "Answer using all available knowledge bases."


def ask_llm(question: str, results, folder: str) -> str:
    payload = {
        "model": MISTRAL_MODEL,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT.format(scope=scope_instruction(folder)),
            },
            {
                "role": "user",
                "content": f"CONTEXT:\n{build_context(results)}\n\nQUESTION:\n{question}",
            },
        ],
    }
    r = requests.post(
        MISTRAL_URL,
        headers={
            "Authorization": f"Bearer {MISTRAL_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
