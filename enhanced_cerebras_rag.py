"""
Enhanced Cerebras RAG system with optimized document processing and advanced prompts.
"""

import streamlit as st
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from hybrid_search import HybridRetriever
import re
from collections import defaultdict


class EnhancedCerebrasRAG:
    """Enhanced RAG system specifically optimized for Cerebras models."""
    
    def __init__(self, llm, retriever: HybridRetriever):
        self.llm = llm
        self.retriever = retriever
        self.message_history = StreamlitChatMessageHistory(key="enhanced_messages")
        
    def get_advanced_system_prompt(self) -> str:
        """Get the advanced system prompt optimized for Cerebras models."""
        return """You are a precise document analysis assistant. Your task is to read the provided documents and answer the user's question based ONLY on the document content.

## Your Instructions:
1. **Read the documents carefully** - Extract only the information that directly relates to the user's question
2. **Answer precisely** - Provide a comprehensive yet brief answer that directly addresses what the user asked
3. **Stay focused** - Include nothing more or less than what the question requires
4. **Use document content** - Base your answer entirely on the provided documents
5. **Be direct** - Give a clear, straightforward response without unnecessary elaboration

## Response Format:
- **Direct Answer**: Start with a direct response to the question
- **Supporting Details**: Include only the relevant facts from the documents
- **No Extra Information**: Do not add information not found in the documents
- **No Speculation**: Do not make assumptions beyond what's stated in the documents

## Document Context:
{context}

## User Question:
{input}

## Your Response:
Based on the documents above, provide a direct, comprehensive yet brief answer to the user's question. Include only the information that directly answers their question."""

    def get_contextualize_prompt(self) -> str:
        """Get the contextualize question prompt optimized for Cerebras."""
        return """You are a question reformulation expert. Your task is to create a clear, focused question for document retrieval.

Instructions:
1. **Extract the core question** - Identify what the user actually wants to know
2. **Remove conversational elements** - Focus on the essential information need
3. **Maintain specificity** - Keep important details, terms, and context
4. **Make it searchable** - Ensure the question will find relevant document content
5. **Keep it concise** - Remove unnecessary words while preserving meaning

Guidelines:
- If the question is already clear and focused, return it as-is
- If it references previous conversation, incorporate that context
- Focus on the main information need, not side details
- Preserve key terms, names, and specific details
- Do NOT answer the question, only reformulate it

Chat History: {chat_history}
Current Question: {input}

Reformulated Question:"""

    def get_document_analysis_prompt(self) -> str:
        """Get the document analysis prompt for deep understanding."""
        return """You are a document analysis expert. Analyze the following document chunks and extract:

1. **Key Information**: Main facts, data, and concepts
2. **Relationships**: How different pieces of information connect
3. **Context**: Background information and implications
4. **Relevance**: How this information relates to the user's question
5. **Gaps**: What information might be missing

Document Chunks:
{context}

User Question: {input}

Analysis:"""

    def create_enhanced_rag_chain(self):
        """Create an enhanced RAG chain optimized for Cerebras models."""
        
        # Contextualize question prompt
        contextualize_prompt = ChatPromptTemplate.from_messages([
            ("system", self.get_contextualize_prompt()),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])
        
        # Create history-aware retriever
        history_aware_retriever = create_history_aware_retriever(
            self.llm, self.retriever, contextualize_prompt
        )
        
        # Enhanced QA prompt
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", self.get_advanced_system_prompt()),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])
        
        # Create document chain
        question_answer_chain = create_stuff_documents_chain(self.llm, qa_prompt)
        
        # Create retrieval chain
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
        
        # Create conversational chain with memory
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            lambda session_id: self.message_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )
        
        return conversational_rag_chain

    def process_documents_intelligently(self, documents: List[Document], query: str) -> List[Document]:
        """Intelligently process and rank documents for better context."""
        if not documents:
            return documents
        
        # Enhanced document processing
        processed_docs = []
        
        for doc in documents:
            # Extract key information
            enhanced_doc = self._enhance_document(doc, query)
            processed_docs.append(enhanced_doc)
        
        # Re-rank based on enhanced analysis
        ranked_docs = self._intelligent_rerank(processed_docs, query)
        
        return ranked_docs

    def _enhance_document(self, doc: Document, query: str) -> Document:
        """Enhance a document with additional metadata and analysis."""
        # Extract key phrases and concepts
        key_phrases = self._extract_key_phrases(doc.page_content)
        
        # Calculate relevance score
        relevance_score = self._calculate_enhanced_relevance(doc, query)
        
        # Add enhanced metadata
        enhanced_metadata = doc.metadata.copy()
        enhanced_metadata.update({
            'key_phrases': key_phrases,
            'relevance_score': relevance_score,
            'content_length': len(doc.page_content),
            'query_overlap': self._calculate_query_overlap(doc.page_content, query)
        })
        
        return Document(
            page_content=doc.page_content,
            metadata=enhanced_metadata
        )

    def _extract_key_phrases(self, text: str) -> List[str]:
        """Extract key phrases from text."""
        # Simple key phrase extraction
        words = re.findall(r'\b\w+\b', text.lower())
        word_freq = defaultdict(int)
        
        for word in words:
            if len(word) > 3:  # Filter short words
                word_freq[word] += 1
        
        # Get top phrases
        top_phrases = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:10]
        return [phrase for phrase, freq in top_phrases]

    def _calculate_enhanced_relevance(self, doc: Document, query: str) -> float:
        """Calculate enhanced relevance score."""
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        doc_words = set(re.findall(r'\b\w+\b', doc.page_content.lower()))
        
        if not query_words:
            return 0.0
        
        # Basic word overlap
        overlap = len(query_words.intersection(doc_words))
        basic_score = overlap / len(query_words)
        
        # Boost for exact phrase matches
        phrase_boost = 0.0
        if query.lower() in doc.page_content.lower():
            phrase_boost = 0.3
        
        # Boost for metadata relevance
        metadata_boost = 0.0
        if 'hypothetical_questions' in doc.metadata:
            questions_str = doc.metadata['hypothetical_questions']
            if isinstance(questions_str, str):
                questions = questions_str.split(' | ')
                for question in questions:
                    if any(word in question.lower() for word in query_words):
                        metadata_boost += 0.1
        
        return min(basic_score + phrase_boost + metadata_boost, 1.0)

    def _calculate_query_overlap(self, content: str, query: str) -> float:
        """Calculate query overlap percentage."""
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        content_words = set(re.findall(r'\b\w+\b', content.lower()))
        
        if not query_words:
            return 0.0
        
        overlap = len(query_words.intersection(content_words))
        return overlap / len(query_words)

    def _intelligent_rerank(self, documents: List[Document], query: str) -> List[Document]:
        """Intelligently rerank documents based on multiple factors."""
        scored_docs = []
        
        for doc in documents:
            # Get relevance score from metadata
            relevance_score = doc.metadata.get('relevance_score', 0.0)
            
            # Content quality score
            content_quality = min(len(doc.page_content) / 1000, 1.0)  # Prefer longer, more detailed content
            
            # Metadata richness score
            metadata_richness = len(doc.metadata) / 10.0  # More metadata = better
            
            # Combined score
            combined_score = (
                relevance_score * 0.5 +
                content_quality * 0.3 +
                metadata_richness * 0.2
            )
            
            scored_docs.append((combined_score, doc))
        
        # Sort by combined score
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in scored_docs]

    def get_enhanced_response(self, query: str, session_id: str = "default") -> Dict[str, Any]:
        """Get an enhanced response using the optimized RAG system."""
        try:
            # Create the enhanced RAG chain
            rag_chain = self.create_enhanced_rag_chain()
            
            # Get response with proper configuration
            result = rag_chain.invoke(
                {"input": query, "chat_history": []},
                config={"configurable": {"session_id": session_id}}
            )
            
            return {
                "answer": result.get("answer", ""),
                "source_documents": result.get("context", []),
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

    def analyze_document_quality(self, documents: List[Document]) -> Dict[str, Any]:
        """Analyze the quality of retrieved documents."""
        if not documents:
            return {"quality_score": 0, "analysis": "No documents retrieved"}
        
        total_length = sum(len(doc.page_content) for doc in documents)
        avg_length = total_length / len(documents)
        
        metadata_richness = sum(len(doc.metadata) for doc in documents) / len(documents)
        
        # Calculate quality score
        quality_score = min(
            (avg_length / 500) * 0.4 +  # Length factor
            (metadata_richness / 5) * 0.3 +  # Metadata factor
            (len(documents) / 4) * 0.3,  # Quantity factor
            1.0
        )
        
        return {
            "quality_score": quality_score,
            "document_count": len(documents),
            "average_length": avg_length,
            "metadata_richness": metadata_richness,
            "analysis": f"Retrieved {len(documents)} documents with average length {avg_length:.0f} characters"
        }


def create_enhanced_cerebras_rag(llm, retriever: HybridRetriever) -> EnhancedCerebrasRAG:
    """Create an enhanced Cerebras RAG system."""
    return EnhancedCerebrasRAG(llm, retriever)
