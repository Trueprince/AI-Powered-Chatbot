"""Document loading, indexing, search and LLM helpers.

This module holds the framework-independent logic of the Knowledge Assistant so
it can be exercised without a Streamlit runtime.
"""

import os

import faiss
import numpy as np
import requests
from docx import Document
from pypdf import PdfReader

MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"
EMBEDDING_DIM = 384
TEXT_EXTENSIONS = (".txt", ".docx", ".doc")


def normalize(vectors) -> np.ndarray:
    vectors = np.array(vectors).astype("float32")
    faiss.normalize_L2(vectors)
    return vectors


def load_pdf(file_path: str):
    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text:
            pages.append({"page": i, "text": text})
    return pages


def load_other(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return [{"page": 1, "text": f.read()}]
    if ext in (".docx", ".doc"):
        doc = Document(file_path)
        return [{"page": 1, "text": "\n".join(p.text for p in doc.paragraphs)}]
    return []


def chunk_pages(pages, chunk_size: int = 250):
    chunks = []
    for p in pages:
        words = p["text"].split()
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i : i + chunk_size]).strip()
            if chunk:
                chunks.append({"text": chunk, "page": p["page"]})
    return chunks


def load_all_documents(data_dir: str):
    all_chunks = []
    for root, _, files in os.walk(data_dir):
        files.sort()
        rel = os.path.relpath(root, data_dir)
        folder = "" if rel == "." else rel.split(os.sep)[0]
        for file in files:
            path = os.path.join(root, file)
            if file.lower().endswith(".pdf"):
                pages = load_pdf(path)
            elif file.lower().endswith(TEXT_EXTENSIONS):
                pages = load_other(path)
            else:
                continue
            for c in chunk_pages(pages):
                c["source"] = file
                c["folder"] = folder
                all_chunks.append(c)
    return all_chunks


def build_index(model, data_dir: str):
    """Return a (faiss index, doc_store) pair for every document under data_dir."""
    chunks = load_all_documents(data_dir)
    if not chunks:
        raise ValueError("No documents found in the /data folder.")
    embeddings = normalize(model.encode([c["text"] for c in chunks], show_progress_bar=False))
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)
    doc_store = [
        {"text": c["text"], "source": c["source"], "page": c["page"], "folder": c["folder"]}
        for c in chunks
    ]
    return index, doc_store


def search(model, index, doc_store, query: str, top_k: int = 5, folder_filter: str = "All"):
    q_vec = normalize(model.encode([query]))
    _, indices = index.search(q_vec, top_k * 3)
    results = []
    for i in indices[0]:
        if i == -1:
            continue
        item = doc_store[i]
        if folder_filter and folder_filter != "All" and item["folder"] != folder_filter:
            continue
        results.append((item["text"], item))
        if len(results) >= top_k:
            break
    return results


def build_llm_payload(question: str, results, folder: str) -> dict:
    context = "\n\n".join(
        f"[{meta['source']}] Page: {meta['page']}\n{text}" for text, meta in results
    )
    scope = (
        f"Answer from '{folder}' knowledge base only."
        if folder != "All"
        else "Answer using all available knowledge bases."
    )
    return {
        "model": "mistral-large-latest",
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are Knowledge Assistant, an intelligent document assistant. "
                    f"{scope} "
                    "Use ONLY the provided context. Be precise and concise. "
                    "When you use information from a source, cite it inline using "
                    "the document name, e.g. [filename.pdf]. "
                    "If the answer is not in the context, say you don't know."
                ),
            },
            {
                "role": "user",
                "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}",
            },
        ],
    }


def ask_llm(question: str, results, folder: str, api_key: str) -> str:
    r = requests.post(
        MISTRAL_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=build_llm_payload(question, results, folder),
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def get_folders(data_dir: str):
    folders = ["All"]
    for f in sorted(os.listdir(data_dir)):
        if os.path.isdir(os.path.join(data_dir, f)):
            folders.append(f)
    return folders


def unique_sources(results):
    """Deduplicate (source, page) pairs, keeping their first citation index."""
    seen = set()
    unique = []
    for i, (_, meta) in enumerate(results, start=1):
        key = (meta["source"], meta["page"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(
            {
                "idx": i,
                "source": meta["source"],
                "page": meta["page"],
                "folder": meta.get("folder", ""),
            }
        )
    return unique
