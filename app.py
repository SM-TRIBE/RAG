"""
Main Streamlit application for the Conversational RAG System.
"""

import warnings
import streamlit as st
# import time  # Removed unused import

# Filter out common warnings
warnings.filterwarnings('ignore', category=UserWarning, module='streamlit')
warnings.filterwarnings('ignore', category=UserWarning, module='tensorflow')
warnings.filterwarnings('ignore', category=UserWarning, module='tf_keras')
from config import DEFAULT_COLLECTION_NAME
from vector_store import get_enhanced_retriever
from llm_handlers import get_llm
from rag_chain import create_rag_chain
from ui_components import render_sidebar, render_chat_interface, render_document_indexing

# Performance optimizations
@st.cache_resource(ttl=300)  # Cache for 5 minutes - use cache_resource for unserializable objects
def get_cached_retriever():
    """Cache the retriever for better performance."""
    return get_enhanced_retriever(DEFAULT_COLLECTION_NAME)

@st.cache_resource(ttl=600)  # Cache for 10 minutes - use cache_resource for model instances
def get_cached_llm(model_choice):
    """Cache the LLM for better performance."""
    return get_llm(model_choice)

# RAG chain creation without caching due to unhashable LLM objects
def create_rag_chain_direct(llm, retriever):
    """Create RAG chain directly without caching."""
    from rag_chain import create_rag_chain
    return create_rag_chain(llm, retriever)

# --- Initial Setup ---
st.set_page_config(
    page_title="AI Document Assistant", 
    page_icon="🤖", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling and performance
st.markdown("""
<style>
    /* Main header styling */
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    .main-header p {
        color: rgba(255,255,255,0.9);
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
    }
    
    /* Custom button styles */
    .stButton > button {
        border-radius: 8px;
        transition: all 0.2s ease;
        font-weight: 600;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    
    /* Enhanced chat input */
    .stChatInput > div > div > input {
        border-radius: 25px !important;
        border: 2px solid #e0e0e0 !important;
        padding: 12px 20px !important;
        font-size: 16px !important;
        transition: all 0.3s ease !important;
    }
    .stChatInput > div > div > input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1) !important;
    }
    
    /* Chat message styling */
    .stChatMessage {
        margin: 1rem 0;
        border-radius: 15px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    /* Progress bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    /* Enhanced info boxes */
    .stAlert {
        border-radius: 10px;
        border-left: 4px solid;
    }
</style>
""", unsafe_allow_html=True)

# Enhanced header
st.markdown("""
<div class="main-header">
    <h1>🤖 AI Document Assistant</h1>
    <p>Intelligent document analysis powered by advanced AI models</p>
</div>
""", unsafe_allow_html=True)

# --- Main Application Logic ---
def main():
    """Main application function with performance optimizations."""
    # Render sidebar and get configuration
    model_choice, uploaded_files, chunk_size, chunk_overlap = render_sidebar()
    
    # Use cached components for better performance
    retriever = get_cached_retriever()
    llm = get_cached_llm(model_choice)
    
    if llm:
        # Create RAG chain directly
        conversational_rag_chain, msgs = create_rag_chain_direct(llm, retriever)
        
        # Render document indexing interface
        render_document_indexing(uploaded_files, chunk_size, chunk_overlap)
        
        # Render chat interface
        render_chat_interface(conversational_rag_chain, msgs)
    else:
        st.info("Please select a valid AI model and provide an API key if required.")


if __name__ == "__main__":
    main()
