import os
from pathlib import Path

# Base Directory
BASE_DIR = Path(__file__).parent

# Database Directories
DB_DIR = BASE_DIR / "database"
LEARNING_DATA_DIR = DB_DIR / "learning_data"
VECTOR_STORE_DIR = DB_DIR / "vector_store"
CHATS_DATA_DIR = DB_DIR / "chats_data"

# Create directories if they don't exist
for folder in [LEARNING_DATA_DIR, VECTOR_STORE_DIR, CHATS_DATA_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# RAG Configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
