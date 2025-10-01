"""
Hybrid search system combining semantic and keyword retrieval with reranking.
"""

import streamlit as st
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma
try:
    from langchain_community.retrievers import BM25Retriever
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    BM25Retriever = None
from embeddings import get_embeddings
from config import PERSIST_DIRECTORY, DEFAULT_COLLECTION_NAME
import chromadb
import numpy as np
from collections import Counter
import re


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining semantic and keyword search with reranking."""
    
    # Define Pydantic fields
    vectorstore: Chroma
    bm25_retriever: Optional[BM25Retriever] = None
    semantic_weight: float = 0.7
    keyword_weight: float = 0.3
    rerank_top_k: int = 20
    final_k: int = 4
    
    class Config:
        arbitrary_types_allowed = True
    
    def _get_relevant_documents(
        self, 
        query: str, 
        *, 
        run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Retrieve relevant documents using hybrid search."""
        return self.get_relevant_documents(query)
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Get relevant documents using hybrid search with reranking."""
        # Get semantic results
        semantic_docs = self.vectorstore.similarity_search(
            query, 
            k=self.rerank_top_k
        )
        
        # Get keyword results
        keyword_docs = []
        if self.bm25_retriever and BM25_AVAILABLE:
            try:
                keyword_docs = self.bm25_retriever.get_relevant_documents(query)
                # Limit keyword results
                keyword_docs = keyword_docs[:self.rerank_top_k]
            except Exception as e:
                st.warning(f"BM25 retrieval failed: {e}, using only semantic search")
                keyword_docs = []
        else:
            # Fallback: use semantic search with keyword boosting
            keyword_docs = self._keyword_boosted_search(query)
        
        # Combine and rerank results
        reranked_docs = self._rerank_documents(query, semantic_docs, keyword_docs)
        
        return reranked_docs[:self.final_k]
    
    def _rerank_documents(
        self, 
        query: str, 
        semantic_docs: List[Document], 
        keyword_docs: List[Document]
    ) -> List[Document]:
        """Rerank documents using hybrid scoring."""
        # Create document score mapping
        doc_scores = {}
        
        # Score semantic documents
        for i, doc in enumerate(semantic_docs):
            semantic_score = (len(semantic_docs) - i) / len(semantic_docs)  # Higher rank = higher score
            doc_id = self._get_doc_id(doc)
            doc_scores[doc_id] = {
                'doc': doc,
                'semantic_score': semantic_score,
                'keyword_score': 0.0
            }
        
        # Score keyword documents
        for i, doc in enumerate(keyword_docs):
            keyword_score = (len(keyword_docs) - i) / len(keyword_docs)  # Higher rank = higher score
            doc_id = self._get_doc_id(doc)
            
            if doc_id in doc_scores:
                doc_scores[doc_id]['keyword_score'] = keyword_score
            else:
                doc_scores[doc_id] = {
                    'doc': doc,
                    'semantic_score': 0.0,
                    'keyword_score': keyword_score
                }
        
        # Calculate hybrid scores and rerank
        reranked_docs = []
        for doc_id, scores in doc_scores.items():
            hybrid_score = (
                self.semantic_weight * scores['semantic_score'] + 
                self.keyword_weight * scores['keyword_score']
            )
            
            # Add content-based scoring
            content_score = self._calculate_content_relevance(query, scores['doc'])
            final_score = hybrid_score + (0.1 * content_score)  # 10% weight for content relevance
            
            reranked_docs.append((final_score, scores['doc']))
        
        # Sort by final score and return documents
        reranked_docs.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in reranked_docs]
    
    def _get_doc_id(self, doc: Document) -> str:
        """Generate a unique ID for a document."""
        return f"{doc.metadata.get('source', 'unknown')}_{doc.metadata.get('chunk_index', 0)}"
    
    def _calculate_content_relevance(self, query: str, doc: Document) -> float:
        """Calculate content-based relevance score."""
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        doc_words = set(re.findall(r'\b\w+\b', doc.page_content.lower()))
        
        if not query_words:
            return 0.0
        
        # Calculate word overlap
        overlap = len(query_words.intersection(doc_words))
        relevance = overlap / len(query_words)
        
        # Boost score for exact phrase matches
        if query.lower() in doc.page_content.lower():
            relevance += 0.5
        
        # Boost score for metadata matches
        if 'hypothetical_questions' in doc.metadata:
            questions_str = doc.metadata['hypothetical_questions']
            if isinstance(questions_str, str):
                questions = questions_str.split(' | ')
                for question in questions:
                    if any(word in question.lower() for word in query_words):
                        relevance += 0.2
        
        return min(relevance, 1.0)  # Cap at 1.0
    
    def _keyword_boosted_search(self, query: str) -> List[Document]:
        """Fallback keyword search using semantic search with keyword boosting."""
        # Get more semantic results for keyword analysis
        semantic_docs = self.vectorstore.similarity_search(query, k=self.rerank_top_k * 2)
        
        # Score documents based on keyword matches
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        scored_docs = []
        
        for doc in semantic_docs:
            doc_words = set(re.findall(r'\b\w+\b', doc.page_content.lower()))
            keyword_score = len(query_words.intersection(doc_words)) / len(query_words) if query_words else 0
            
            # Boost score for exact phrase matches
            if query.lower() in doc.page_content.lower():
                keyword_score += 0.5
            
            scored_docs.append((keyword_score, doc))
        
        # Sort by keyword score and return top results
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in scored_docs[:self.rerank_top_k] if score > 0]


@st.cache_resource(show_spinner="Initializing Hybrid Search System...")
def get_hybrid_retriever(collection_name: str = DEFAULT_COLLECTION_NAME) -> HybridRetriever:
    """Initialize and return a hybrid retriever."""
    embeddings = get_embeddings()
    
    client = chromadb.PersistentClient(path=PERSIST_DIRECTORY)
    
    # Always delete and recreate collection to ensure compatibility
    try:
        client.delete_collection(collection_name)
        st.info("🔄 Recreating collection with fresh embeddings...")
    except:
        pass
    
    # Create vector store
    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )
    
    # Create BM25 retriever if available
    bm25_retriever = None
    if BM25_AVAILABLE:
        try:
            # Initialize with a dummy text to avoid division by zero
            bm25_retriever = BM25Retriever.from_texts(["dummy text for initialization"])
        except Exception as e:
            st.warning(f"BM25 retriever initialization failed: {e}, using fallback")
            bm25_retriever = None
    
    return HybridRetriever(
        vectorstore=vectorstore,
        bm25_retriever=bm25_retriever,
        semantic_weight=0.7,
        keyword_weight=0.3,
        rerank_top_k=20,
        final_k=4
    )


def add_documents_to_hybrid_retriever(
    retriever: HybridRetriever, 
    documents: List[Document]
) -> str:
    """Add documents to the hybrid retriever."""
    if not documents:
        return "No documents to add."
    
    # Add to vector store
    retriever.vectorstore.add_documents(documents)
    
    # Update BM25 retriever with new documents if available
    if BM25_AVAILABLE and retriever.bm25_retriever is not None:
        try:
            texts = [doc.page_content for doc in documents]
            retriever.bm25_retriever = BM25Retriever.from_texts(texts)
        except Exception as e:
            st.warning(f"BM25 retriever update failed: {e}")
    
    return f"Added {len(documents)} documents to hybrid retriever."


def test_hybrid_retrieval(retriever: HybridRetriever, test_query: str = "test") -> Tuple[bool, str]:
    """Test hybrid retrieval functionality."""
    try:
        docs = retriever.get_relevant_documents(test_query)
        return len(docs) > 0, f"Found {len(docs)} relevant documents using hybrid search"
    except Exception as e:
        return False, f"Hybrid retrieval test failed: {str(e)}"
