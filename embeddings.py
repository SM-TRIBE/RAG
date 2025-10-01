"""
Embedding handlers for the RAG system.
"""

import streamlit as st
from langchain_ollama import OllamaEmbeddings
from config import EMBEDDING_CONFIGS


class StableBERTEmbeddings:
    """A stable BERT embedding implementation that avoids PyTorch compatibility issues."""
    
    def __init__(self):
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the BERT model with proper error handling."""
        try:
            # Try to use a lightweight, stable BERT model
            from sentence_transformers import SentenceTransformer
            config = EMBEDDING_CONFIGS["bert"]
            self.model = SentenceTransformer(config["model_name"])
            print("✅ BERT embeddings loaded successfully!")
            if hasattr(st, 'success'):
                st.success("✅ BERT embeddings loaded successfully!")
        except Exception as e:
            print(f"⚠️ BERT model failed to load: {e}")
            if hasattr(st, 'warning'):
                st.warning(f"⚠️ BERT model failed to load: {e}")
                st.info("🔄 Falling back to Ollama embeddings...")
            self.model = None
    
    def embed_documents(self, texts):
        """Embed a list of documents."""
        if self.model is None:
            # Fallback to Ollama
            return self._get_ollama_embeddings().embed_documents(texts)
        
        try:
            return self.model.encode(texts).tolist()
        except Exception as e:
            st.warning(f"BERT embedding failed: {e}, using fallback")
            return self._get_ollama_embeddings().embed_documents(texts)
    
    def embed_query(self, text):
        """Embed a single query."""
        if self.model is None:
            # Fallback to Ollama
            return self._get_ollama_embeddings().embed_query(text)
        
        try:
            return self.model.encode([text])[0].tolist()
        except Exception as e:
            st.warning(f"BERT embedding failed: {e}, using fallback")
            return self._get_ollama_embeddings().embed_query(text)
    
    def _get_ollama_embeddings(self):
        """Get Ollama embeddings as fallback."""
        config = EMBEDDING_CONFIGS["ollama"]
        return OllamaEmbeddings(model=config["model"])


def get_embeddings():
    """Get the appropriate embedding model."""
    return StableBERTEmbeddings()
