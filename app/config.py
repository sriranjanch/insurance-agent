import os
from pathlib import Path
from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()

# Project root folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Gemini settings - used only for final answer generation
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")

# Ollama settings - used for local embeddings
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

# Paths
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", str(BASE_DIR / "chroma_db"))
RAW_DATA_PATH = os.getenv("RAW_DATA_PATH", str(BASE_DIR / "data" / "raw"))

# Chroma collection
CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME",
    "loma_280_ollama"
)

# Redis settings
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))

# Safety check
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing. Please add it in your .env file.")