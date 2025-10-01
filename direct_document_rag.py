"""
Direct document RAG system that ensures AI models have access to uploaded documents.
"""

from typing import List, Dict, Any
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
try:
    from langchain.chains import create_retrieval_chain
except ImportError:
    from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from in_memory_retriever import InMemoryDocumentRetriever
from in_memory_document_processor import get_all_documents_from_memory


# Use the new InMemoryDocumentRetriever instead of the old DirectDocumentRetriever
DirectDocumentRetriever = InMemoryDocumentRetriever
    


class DirectDocumentRAG:
    """Direct document RAG system."""
    
    def __init__(self, llm):
        self.llm = llm
        self.retriever = DirectDocumentRetriever()
        self.message_history = StreamlitChatMessageHistory(key="direct_messages")
    
    def get_document_focused_prompt(self) -> str:
        """Get a prompt that ensures AI uses document content."""
        return """You are a document analysis assistant. You have access to uploaded documents and must answer questions based ONLY on the document content provided.

CRITICAL INSTRUCTIONS:
1. **Read the documents carefully** - The documents below contain the information you need
2. **Answer based on documents** - Use ONLY the information from the provided documents
3. **Be comprehensive yet brief** - Cover the question fully but concisely
4. **Include specific details** - Use exact information from the documents
5. **If information is missing** - Clearly state that the documents don't contain the requested information

DOCUMENT CONTENT:
{context}

USER QUESTION:
{input}

RESPONSE:
Based on the documents above, provide a direct answer to the user's question. Use specific information from the documents and cite relevant details."""


    def create_direct_rag_chain(self):
        """Create a direct RAG chain that uses document memory."""
        
        # Document-focused QA prompt
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", self.get_document_focused_prompt()),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])
        
        # Create document chain
        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        
        # Create retrieval chain using our direct retriever (no history-aware modification)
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

    def get_direct_response(self, query: str, session_id: str = "default") -> Dict[str, Any]:
        """Get a direct response using document memory."""
        try:
            # Get relevant documents directly from our retriever
            relevant_docs = self.retriever.invoke(query)
            
            if not relevant_docs:
                return {
                    "answer": "No relevant documents found for your query.",
                    "source_documents": [],
                    "success": True,
                    "error": None
                }
            
            # Create context from documents
            context = "\n\n".join([doc.page_content for doc in relevant_docs])
            
            # Create prompt with context
            prompt = self.get_document_focused_prompt().format(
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
        from in_memory_document_processor import get_memory_stats
        memory_stats = get_memory_stats()
        all_docs = get_all_documents_from_memory()
        
        return {
            "memory_stats": memory_stats,
            "total_documents": len(all_docs),
            "has_documents": len(all_docs) > 0,
            "sources": memory_stats.get('sources', [])
        }


def create_direct_document_rag(llm) -> DirectDocumentRAG:
    """Create a direct document RAG system."""
    return DirectDocumentRAG(llm)


def test_document_access(llm, test_query: str = "What documents are available?") -> Dict[str, Any]:
    """Test if the AI can access uploaded documents."""
    try:
        # Create direct RAG
        direct_rag = create_direct_document_rag(llm)
        
        # Get document access info
        access_info = direct_rag.get_document_access_info()
        
        # Test response
        if access_info["has_documents"]:
            result = direct_rag.get_direct_response(test_query)
            return {
                "success": True,
                "has_documents": True,
                "document_count": access_info["total_documents"],
                "sources": access_info["sources"],
                "test_response": result["answer"][:200] + "..." if len(result["answer"]) > 200 else result["answer"],
                "access_info": access_info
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
