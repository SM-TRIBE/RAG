"""
Optimized Cerebras RAG system for maximum efficiency and performance.
"""

import streamlit as st
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from in_memory_retriever import OptimizedInMemoryRetriever
import re


# Remove the old OptimizedCerebrasRetriever class since we're using the new one


class OptimizedCerebrasRAG:
    """Highly optimized RAG system specifically designed for Cerebras models."""
    
    def __init__(self, llm):
        self.llm = llm
        self.retriever = OptimizedInMemoryRetriever()
        self.message_history = StreamlitChatMessageHistory(key="optimized_cerebras_messages")
        
    def get_optimized_system_prompt(self) -> str:
        """Get an optimized system prompt for Cerebras models."""
        return """You are a precise document analysis assistant. Answer questions based ONLY on the provided documents.

INSTRUCTIONS:
1. Read documents carefully
2. Answer directly and concisely
3. Use only document information
4. Be specific and factual

DOCUMENTS:
{context}

QUESTION: {input}

ANSWER:"""
    
    def get_contextualize_prompt(self) -> str:
        """Get a concise contextualize prompt for Cerebras."""
        return """Reformulate this question for document search. Keep it focused and specific.

Chat History: {chat_history}
Question: {input}

Reformulated:"""
    
    def create_optimized_rag_chain(self):
        """Create an optimized RAG chain for Cerebras models."""
        
        # Simple QA prompt (no history-aware retriever for efficiency)
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", self.get_optimized_system_prompt()),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])
        
        # Create document chain
        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        
        # Create simple retrieval chain (no complex history processing)
        from langchain.chains import create_retrieval_chain
        rag_chain = create_retrieval_chain(self.retriever, question_answer_chain)
        
        # Create conversational chain with memory
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            lambda session_id: self.message_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )
        
        return conversational_rag_chain
    
    def get_optimized_response(self, query: str, session_id: str = "default") -> Dict[str, Any]:
        """Get an optimized response using minimal processing."""
        try:
            # Get relevant documents using optimized search
            relevant_docs = self.retriever.invoke(query)
            
            if not relevant_docs:
                return {
                    "answer": "No relevant documents found for your query.",
                    "source_documents": [],
                    "success": True,
                    "error": None
                }
            
            # Limit documents to top 3 for efficiency
            relevant_docs = relevant_docs[:3]
            
            # Create concise context
            context = "\n\n".join([doc.page_content for doc in relevant_docs])
            
            # Create optimized prompt
            prompt = self.get_optimized_system_prompt().format(
                context=context,
                input=query
            )
            
            # Get response from LLM
            response = self.llm.invoke(prompt)
            answer = response.content if hasattr(response, 'content') else str(response)
            
            return {
                "answer": answer,
                "source_documents": relevant_docs,
                "success": True,
                "error": None
            }
            
        except Exception as e:
            return {
                "answer": f"Error processing request: {str(e)}",
                "source_documents": [],
                "success": False,
                "error": str(e)
            }
    
    def get_document_access_info(self) -> Dict[str, Any]:
        """Get information about document access."""
        from in_memory_document_processor import get_memory_stats, get_all_documents_from_memory
        memory_stats = get_memory_stats()
        all_docs = get_all_documents_from_memory()
        
        return {
            "memory_stats": memory_stats,
            "total_documents": len(all_docs),
            "has_documents": len(all_docs) > 0,
            "sources": memory_stats.get('sources', [])
        }


def create_optimized_cerebras_rag(llm) -> OptimizedCerebrasRAG:
    """Create an optimized Cerebras RAG system."""
    return OptimizedCerebrasRAG(llm)


def test_cerebras_efficiency(llm, test_query: str = "What products are available?") -> Dict[str, Any]:
    """Test the efficiency of the optimized Cerebras RAG system."""
    try:
        # Create optimized RAG
        optimized_rag = create_optimized_cerebras_rag(llm)
        
        # Get document access info
        access_info = optimized_rag.get_document_access_info()
        
        # Test response
        if access_info["has_documents"]:
            result = optimized_rag.get_optimized_response(test_query)
            return {
                "success": True,
                "has_documents": True,
                "document_count": access_info["total_documents"],
                "sources": access_info["sources"],
                "test_response": result["answer"][:200] + "..." if len(result["answer"]) > 200 else result["answer"],
                "access_info": access_info,
                "efficiency_optimizations": [
                    "Limited to 3 documents per query",
                    "Concise system prompt",
                    "Direct document retrieval",
                    "Optimized token usage",
                    "No complex history processing"
                ]
            }
        else:
            return {
                "success": True,
                "has_documents": False,
                "message": "No documents uploaded yet",
                "access_info": access_info
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "has_documents": False
        }
