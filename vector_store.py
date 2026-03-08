import json
import logging
import os
import threading
from pathlib import Path
from typing import List, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Lightweight RAG Service (Compatible with all Windows machines) ---
# This version avoids heavy C++ binaries like FAISS or Torch

logger = logging.getLogger("Cortex")

class VectorStoreService:
    def __init__(self, db_dir: Path, learning_dir: Path):
        self.db_dir = db_dir
        self.learning_dir = learning_dir
        self.data_file = db_dir / "knowledge_base.json"
        
        self.documents = [] # List of {"content": str, "source": str, "timestamp": float}
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = None
        self.lock = threading.Lock() # Ensure thread safety between GUI and AI threads
        
        self.load_from_disk()
        self.refresh_index()

    def load_from_disk(self):
        """Load knowledge from JSON file."""
        if self.data_file.exists():
            try:
                with open(self.data_file, "r", encoding="utf-8") as f:
                    with self.lock:
                        self.documents = json.load(f)
            except Exception as e:
                logger.error(f"Error loading knowledge base: {e}")
                self.documents = []

    def save_to_disk(self):
        """Save knowledge to JSON file."""
        try:
            self.db_dir.mkdir(parents=True, exist_ok=True)
            with self.lock:
                with open(self.data_file, "w", encoding="utf-8") as f:
                    json.dump(self.documents, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving knowledge base: {e}")

    def refresh_index(self):
        """Re-build the TF-IDF index from current documents."""
        with self.lock:
            if not self.documents:
                self.tfidf_matrix = None
                return

            texts = [doc['content'] for doc in self.documents]
            try:
                self.tfidf_matrix = self.vectorizer.fit_transform(texts)
            except Exception as e:
                logger.error(f"Error building search index: {e}")

    def add_text(self, text: str, source: str = "Manual Input"):
        """Adds a piece of text to the knowledge base."""
        if not text.strip():
            return False
        
        with self.lock:
            # Avoid exact duplicates
            if any(doc['content'] == text for doc in self.documents):
                return True
                
            self.documents.append({
                "content": text, 
                "source": source,
                "timestamp": os.path.getmtime(self.data_file) if self.data_file.exists() else 0
            })
        
        self.save_to_disk()
        self.refresh_index()
        return True

    def add_file(self, file_path: Path):
        """Reads a file and adds its content to the knowledge base."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
            
            if content:
                # Save a copy to learning_data for persistence if needed
                self.learning_dir.mkdir(parents=True, exist_ok=True)
                dest = self.learning_dir / file_path.name
                if not dest.exists():
                    with open(dest, "w", encoding="utf-8") as f_out:
                        f_out.write(content)
                
                return self.add_text(content, source=file_path.name)
            return False
        except Exception as e:
            logger.error(f"Failed to add file to index: {e}")
            return False

    def get_context(self, query: str, k: int = 3) -> str:
        """Retrieves relevant chunks based on query similarity + recent items."""
        with self.lock:
            if not self.documents:
                return ""

            results = []
            
            # 1. Similarity Search (if we have an index)
            if self.tfidf_matrix is not None:
                try:
                    query_vec = self.vectorizer.transform([query])
                    cosine_similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
                    
                    # Get top k indices
                    related_docs_indices = cosine_similarities.argsort()[-k:][::-1]
                    
                    for i in related_docs_indices:
                        if cosine_similarities[i] > 0.05: # Lowered threshold for better recall
                            results.append(self.documents[i]['content'])
                except Exception as e:
                    logger.error(f"Search similarity error: {e}")

            # 2. Always include the very last manual addition if it's not already in results
            # This ensures "immediate usability" for the user.
            if self.documents:
                last_doc = self.documents[-1]['content']
                if last_doc not in results:
                    results.insert(0, last_doc)

            # Deduplicate while preserving order
            seen = set()
            unique_results = []
            for r in results:
                if r not in seen:
                    unique_results.append(r)
                    seen.add(r)

            return "\n\n".join(unique_results[:k+1])

