"""
RAG (Retrieval-Augmented Generation) chain setup and management.
"""

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from llm_handlers import get_rag_prompt, get_contextualize_prompt
from enhanced_cerebras_rag import create_enhanced_cerebras_rag
from direct_document_rag import create_direct_document_rag
from optimized_cerebras_rag import create_optimized_cerebras_rag


def create_rag_chain(llm, retriever):
    """Create the complete RAG chain with memory using optimized system for Cerebras models."""
    
    # Check if using Cerebras model
    is_cerebras = False
    if hasattr(llm, 'model_name'):
        is_cerebras = 'cerebras' in llm.model_name.lower()
    elif hasattr(llm, '__class__') and 'CerebrasLLM' in str(llm.__class__):
        is_cerebras = True
    
    if is_cerebras:
        st.info("🚀 Using Optimized Cerebras RAG System - Maximum Efficiency")
        optimized_rag = create_optimized_cerebras_rag(llm)
        # Return the RAG object itself for direct method access
        return optimized_rag, optimized_rag.message_history
    else:
        # Use direct document RAG system for other models
        st.info("🔗 Using Direct Document RAG System - Guaranteed Document Access")
        direct_rag = create_direct_document_rag(llm)
        return direct_rag.create_direct_rag_chain(), direct_rag.message_history
