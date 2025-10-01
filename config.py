"""
Configuration settings for the RAG system.
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Constants
PERSIST_DIRECTORY = "./chroma_db"
DEFAULT_COLLECTION_NAME = "default_library"

# Model configurations
MODEL_CONFIGS = {
    "phi3-mini": {
        "type": "ollama",
        "model": "phi3-mini",
        "temperature": 0.3
    },
    "gemini": {
        "type": "gemini",
        "model": "gemini-1.5-pro",
        "temperature": 0.3,
        "api_key": os.getenv("GOOGLE_API_KEY")
    },
    "cerebras-llama-3.3-70b": {
        "type": "cerebras",
        "model": "llama-3.3-70b",
        "temperature": 0.3,  # Lower temperature for more focused responses
        "top_p": 0.9,  # Higher top_p for better quality
        "max_completion_tokens": 2000,  # Reduced for efficiency
        "api_key": os.getenv("CEREBRAS_API_KEY")
    },
    "cerebras-llama-3.1-8b": {
        "type": "cerebras",
        "model": "llama-3.1-8b",
        "temperature": 0.3,
        "top_p": 0.9,
        "max_completion_tokens": 2000,
        "api_key": os.getenv("CEREBRAS_API_KEY")
    },
    "cerebras-llama-3.1-70b": {
        "type": "cerebras",
        "model": "llama-3.1-70b",
        "temperature": 0.3,
        "top_p": 0.9,
        "max_completion_tokens": 2000,
        "api_key": os.getenv("CEREBRAS_API_KEY")
    },
    "cerebras-qwen-2.5-72b": {
        "type": "cerebras",
        "model": "qwen-2.5-72b",
        "temperature": 0.3,
        "top_p": 0.9,
        "max_completion_tokens": 2000,
        "api_key": os.getenv("CEREBRAS_API_KEY")
    },
    "cerebras-qwen-2.5-32b": {
        "type": "cerebras",
        "model": "qwen-2.5-32b",
        "temperature": 0.3,
        "top_p": 0.9,
        "max_completion_tokens": 2000,
        "api_key": os.getenv("CEREBRAS_API_KEY")
    }
}

# Embedding configurations
EMBEDDING_CONFIGS = {
    "bert": {
        "model_name": "all-MiniLM-L6-v2",
        "device": "cpu",
        "normalize_embeddings": True
    },
    "ollama": {
        "model": "nomic-embed-text"
    }
}

# Chunking configurations
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
MIN_CHUNK_SIZE = 500
MAX_CHUNK_SIZE = 2000
MIN_CHUNK_OVERLAP = 0
MAX_CHUNK_OVERLAP = 500

# Supported file types
SUPPORTED_FILE_TYPES = ["txt", "csv", "docx", "pdf"]