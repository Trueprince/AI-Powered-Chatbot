# Local Document Chatbot Agent

This project is a starter workflow for a chatbot agent that allows users to upload a local document and ask questions about its content. It uses FastAPI (Python) for the backend and a simple HTML/JS frontend. The backend integrates with an LLM (OpenAI or local model) for question answering.

## Features
- Upload/select a local document (e.g., PDF, TXT)
- Ask questions about the document
- Simple web UI
- FastAPI backend
- LLM integration (OpenAI or local model)

## Quick Start

1. Install Python dependencies:
   ```sh
   cd backend
   pip install -r requirements.txt
   ```
2. Start the backend server:
   ```sh
   uvicorn main:app --reload
   ```
3. Open `frontend/index.html` in your browser.

## Customization
- Replace the LLM integration in `backend/main.py` with your preferred model or API key.
- Extend the frontend for a richer chat experience.

---
