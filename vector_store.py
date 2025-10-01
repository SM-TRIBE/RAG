"""
Advanced vector store management with hybrid search and parent document retrieval.
"""

import streamlit as st
import chromadb
from langchain_community.vectorstores import Chroma
from embeddings import get_embeddings
from advanced_document_processor import process_uploaded_files_advanced
from hybrid_search import get_hybrid_retriever, add_documents_to_hybrid_retriever, test_hybrid_retrieval
from parent_document_retriever import create_parent_document_retriever
from config import PERSIST_DIRECTORY, DEFAULT_COLLECTION_NAME


@st.cache_resource(show_spinner="Initializing Advanced RAG System...")
def get_persistent_retriever(collection_name=DEFAULT_COLLECTION_NAME):
    """Initializes and returns an advanced hybrid retriever with parent document support."""
    # Get the hybrid retriever
    hybrid_retriever = get_hybrid_retriever(collection_name)
    
    # Store the hybrid retriever in session state for document addition
    if 'hybrid_retriever' not in st.session_state:
        st.session_state.hybrid_retriever = hybrid_retriever
    
    return hybrid_retriever


@st.cache_data(show_spinner="Processing and indexing new documents with advanced chunking...")
def add_documents_to_library(_uploaded_files, collection_name, chunk_size, chunk_overlap):
    """Processes uploaded files with advanced chunking and adds them to the hybrid retriever."""
    # Use advanced document processing
    all_splits = process_uploaded_files_advanced(_uploaded_files, chunk_size, chunk_overlap)
    
    if all_splits:
        # Get the hybrid retriever from session state
        if 'hybrid_retriever' in st.session_state:
            hybrid_retriever = st.session_state.hybrid_retriever
        else:
            hybrid_retriever = get_hybrid_retriever(collection_name)
            st.session_state.hybrid_retriever = hybrid_retriever
        
        # Add documents to hybrid retriever
        result = add_documents_to_hybrid_retriever(hybrid_retriever, all_splits)
        
        # Store documents for parent document retrieval
        st.session_state.processed_documents = all_splits
        
        return f"✅ Advanced indexing complete: {result}"
    
    return "No new documents to index."


def clear_vector_store(collection_name=DEFAULT_COLLECTION_NAME):
    """Clear the vector store collection."""
    try:
        client = chromadb.PersistentClient(path=PERSIST_DIRECTORY)
        client.delete_collection(collection_name)
        return True
    except:
        return False


def test_document_retrieval(retriever, test_query="test"):
    """Test if the hybrid retriever can find documents."""
    try:
        # Test hybrid retrieval
        has_docs, message = test_hybrid_retrieval(retriever, test_query)
        return has_docs, message
    except Exception as e:
        return False, f"Hybrid retrieval test failed: {str(e)}"


def get_enhanced_retriever(collection_name=DEFAULT_COLLECTION_NAME):
    """Get an enhanced retriever with parent document support."""
    # Get the base hybrid retriever
    hybrid_retriever = get_persistent_retriever(collection_name)
    
    # Check if we have processed documents for parent document retrieval
    if 'processed_documents' in st.session_state:
        # Create parent document retriever
        enhanced_retriever = create_parent_document_retriever(
            hybrid_retriever, 
            st.session_state.processed_documents
        )
        return enhanced_retriever
    
    return hybrid_retriever