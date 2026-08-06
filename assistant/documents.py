import os

from docx import Document
from pypdf import PdfReader

from assistant.config import (
    CHUNK_SIZE,
    DATA_DIR,
    PDF_EXTENSIONS,
    TEXT_EXTENSIONS,
    WORD_EXTENSIONS,
)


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
    if ext in TEXT_EXTENSIONS:
        with open(file_path, "r", encoding="utf-8") as f:
            return [{"page": 1, "text": f.read()}]
    if ext in WORD_EXTENSIONS:
        doc = Document(file_path)
        return [{"page": 1, "text": "\n".join(p.text for p in doc.paragraphs)}]
    return []


def load_document(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    if ext in PDF_EXTENSIONS:
        return load_pdf(file_path)
    if ext in TEXT_EXTENSIONS + WORD_EXTENSIONS:
        return load_other(file_path)
    return []


def chunk_pages(pages, chunk_size: int = CHUNK_SIZE):
    chunks = []
    for p in pages:
        words = p["text"].split()
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i : i + chunk_size]).strip()
            if chunk:
                chunks.append({"text": chunk, "page": p["page"]})
    return chunks


def load_all_documents():
    all_chunks = []
    for root, _, files in os.walk(DATA_DIR):
        files.sort()
        rel = os.path.relpath(root, DATA_DIR)
        folder = "" if rel == "." else rel.split(os.sep)[0]
        for file in files:
            pages = load_document(os.path.join(root, file))
            for c in chunk_pages(pages):
                c["source"] = file
                c["folder"] = folder
                all_chunks.append(c)
    return all_chunks


def get_folders():
    folders = ["All"]
    for f in sorted(os.listdir(DATA_DIR)):
        if os.path.isdir(os.path.join(DATA_DIR, f)):
            folders.append(f)
    return folders
