import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from assistant.config import EMBEDDING_DIM, EMBEDDING_MODEL, TOP_K
from assistant.documents import load_all_documents


def load_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def normalize(vectors) -> np.ndarray:
    vectors = np.array(vectors).astype("float32")
    faiss.normalize_L2(vectors)
    return vectors


def empty_index() -> faiss.IndexFlatIP:
    return faiss.IndexFlatIP(EMBEDDING_DIM)


def encode(model, texts) -> np.ndarray:
    return normalize(model.encode(texts, show_progress_bar=False))


def build_index(model):
    chunks = load_all_documents()
    if not chunks:
        raise ValueError("No documents found in the /data folder.")
    index = empty_index()
    index.add(encode(model, [c["text"] for c in chunks]))
    doc_store = [
        {"text": c["text"], "source": c["source"], "page": c["page"], "folder": c["folder"]}
        for c in chunks
    ]
    return index, doc_store


def search(model, index, doc_store, query: str, top_k: int = TOP_K, folder_filter: str = "All"):
    scores, indices = index.search(encode(model, [query]), top_k * 3)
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
