# Knowledge Assistant — Local AI Document Chatbot

Knowledge Assistant is a modern AI-powered document chatbot that allows users to upload and index local documents, then ask natural language questions about their content.

The application uses:

* **Streamlit** for the interactive web interface
* **FAISS** for fast semantic vector search
* **SentenceTransformers** for local embeddings
* **Mistral Large** for intelligent answer generation
* Support for **PDF**, **TXT**, **DOCX**, and **DOC** files

---

# Features

* AI-powered conversational document search
* Semantic similarity search with FAISS
* Fast local document indexing
* Folder-based knowledge bases
* Beautiful modern dark UI
* Source citation display
* Supports:

  * PDF
  * TXT
  * DOCX
  * DOC
* Uses local embeddings (no OpenAI dependency)
* Optimized for Python 3.11

---

# Tech Stack

| Component        | Technology          |
| ---------------- | ------------------- |
| Frontend         | Streamlit           |
| Vector Database  | FAISS               |
| Embeddings       | all-MiniLM-L6-v2    |
| LLM              | Mistral Large       |
| Document Parsing | PyPDF + python-docx |
| Language         | Python 3.11         |

---

# Project Structure

```bash
Agent/
│
├── app.py
├── requirements.txt
├── data/
│   ├── Finance/
│   ├── HR/
│   └── Policies/
│
└── README.md
```

---

# Requirements

* Python 3.11
* pip
* Windows/Linux/macOS

---

# Installation

## 1. Verify Python 3.11

```bash
py -3.11 --version
```

---

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install streamlit faiss-cpu sentence-transformers mistralai pypdf python-docx numpy requests
```

---

# FAISS Verification

Verify FAISS is correctly installed:

```bash
py -3.11 -c "import faiss; print(faiss.IndexFlatIP)"
```

Expected output:

```bash
<class 'faiss.swigfaiss_avx2.IndexFlatIP'>
```

---

# Configuration

The Mistral API key is read from the `MISTRAL_API_KEY` environment variable
(falling back to a `MISTRAL_API_KEY=...` entry in a local `.env` file):

```bash
export MISTRAL_API_KEY=your_key_here
```

Set `LOG_LEVEL=DEBUG` for more verbose application logs.

---

# Running the Application

Start the Streamlit app:

```bash
py -3.11 -m streamlit run app.py
```

---

# How It Works

## Step 1 — Add Documents

Place your files inside the `data/` folder.

Example:

```bash
data/
├── Finance/
│   └── budget_report.pdf
├── HR/
│   └── employee_policy.docx
```

---

## Step 2 — Index Documents

Click:

```text
⊕ Index Documents
```

The application will:

* Read all documents
* Split them into chunks
* Generate embeddings
* Store vectors inside FAISS

---

## Step 3 — Ask Questions

Example questions:

* "What is the leave policy?"
* "Summarize the budget report."
* "What are the compliance requirements?"
* "Which department has the highest expenses?"

---

# Search Architecture

The system uses:

1. Local embedding generation via:

   * `all-MiniLM-L6-v2`

2. Vector similarity search using:

   * `FAISS IndexFlatIP`

3. Context-aware answer generation using:

   * `mistral-large-latest`

---

# Supported File Types

| File Type | Supported |
| --------- | --------- |
| PDF       | Yes       |
| TXT       | Yes       |
| DOCX      | Yes       |
| DOC       | Yes       |

---

# Performance Notes

* FAISS runs fully locally
* Embeddings are generated locally
* Mistral API is used only for answer generation
* Large document collections are supported
* Python 3.11 is recommended for best FAISS compatibility

---

# Important Notes

## FAISS GPU

`faiss-gpu` is not officially available on Windows via pip.

Use:

```bash
faiss-cpu
```

This project is already optimized for CPU inference.

---

# Recommended Python Version

Recommended:

```text
Python 3.11
```

Avoid Python 3.13 for FAISS projects because some libraries may not yet fully support it.

---

# Future Improvements

* Chat history persistence
* Streaming AI responses
* Multi-user authentication
* OCR for scanned PDFs
* Hybrid keyword + vector search
* Local LLM support
* Drag-and-drop uploads
* PostgreSQL or ChromaDB integration

---

# Troubleshooting

## FAISS Import Error

Verify Python version:

```bash
py -3.11 --version
```

Reinstall FAISS:

```bash
pip uninstall faiss-cpu
pip install faiss-cpu
```

---

## Streamlit Not Found

Install Streamlit:

```bash
pip install streamlit
```

---

# License

This project is for educational and research purposes.

---

# Author

Developed as an AI-powered local document assistant using Streamlit, FAISS, and Mistral AI.

