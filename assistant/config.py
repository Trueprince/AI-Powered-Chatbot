import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

MISTRAL_API_KEY = "V999JhJr6o9fizfX48o5AQwtLCRpY1Po"
MISTRAL_URL = "https://api.mistral.ai/v1/chat/completions"
MISTRAL_MODEL = "mistral-large-latest"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

CHUNK_SIZE = 250
TOP_K = 5

PDF_EXTENSIONS = (".pdf",)
TEXT_EXTENSIONS = (".txt",)
WORD_EXTENSIONS = (".docx", ".doc")
