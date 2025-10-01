# Conversational RAG System

A streamlined Retrieval-Augmented Generation (RAG) system built with Streamlit, featuring BERT embeddings and support for multiple LLM providers.

## 🏗️ Project Structure

```
PHI/
├── app.py                 # Main Streamlit application
├── config.py             # Configuration settings and constants
├── embeddings.py         # BERT embedding handlers with fallback
├── document_handlers.py  # Document processing and loading
├── vector_store.py       # Vector database management
├── llm_handlers.py       # LLM provider management
├── rag_chain.py          # RAG chain setup and management
├── ui_components.py      # Streamlit UI components
├── requirements.txt      # Python dependencies
├── .env                  # Environment variables
└── chroma_db/           # Vector database storage
```

## 🚀 Quick Start

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up Environment:**
   - Copy your Google API key to `.env` file:
   ```
   GOOGLE_API_KEY=your_api_key_here
   ```

3. **Run the Application:**
   ```bash
   streamlit run app.py
   ```

## 📁 File Descriptions

### Core Files

- **`app.py`** - Main application entry point
- **`config.py`** - All configuration settings and constants
- **`requirements.txt`** - Python package dependencies

### Handler Modules

- **`embeddings.py`** - BERT embedding implementation with Ollama fallback
- **`document_handlers.py`** - Document loading and processing utilities
- **`vector_store.py`** - ChromaDB vector store management
- **`llm_handlers.py`** - LLM provider configuration and management
- **`rag_chain.py`** - RAG chain creation and memory management
- **`ui_components.py`** - Streamlit UI components and layouts

## 🔧 Features

- **BERT Embeddings** with automatic fallback to Ollama
- **Multiple LLM Support** (Local Ollama, Google Gemini)
- **Document Processing** (PDF, CSV, DOCX, TXT)
- **Persistent Vector Storage** with ChromaDB
- **Conversational Memory** with chat history
- **Clean Modular Architecture** for easy maintenance

## 🎯 Usage

1. **Upload Documents** - Add your documents via the sidebar
2. **Configure Settings** - Adjust chunk size and overlap as needed
3. **Index Documents** - Process and store documents in vector database
4. **Ask Questions** - Chat with your documents using natural language

## 🔄 Architecture Benefits

- **Modular Design** - Easy to maintain and extend
- **Separation of Concerns** - Each module has a specific responsibility
- **Error Handling** - Graceful fallbacks for embedding and LLM issues
- **Configuration Management** - Centralized settings in config.py
- **Clean Main File** - app.py focuses only on application flow
