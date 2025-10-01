"""
In-Memory Document Processing System with BERT/Sentence Transformer Chunking.
Processes documents immediately when uploaded and keeps chunked data in memory.
"""

import streamlit as st
import os
import tempfile
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader, CSVLoader, Docx2txtLoader, PyPDFLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from sentence_transformers import SentenceTransformer
import hashlib


class InMemoryDocumentProcessor:
    """In-memory document processor with BERT/sentence transformer chunking."""
    
    def __init__(self):
        # Initialize sentence transformer for semantic chunking
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # In-memory storage
        self.documents = {}  # chunk_id -> document_data
        self.document_index = {}  # word -> [chunk_ids]
        self.semantic_index = {}  # semantic_embedding -> chunk_id
        self.file_metadata = {}  # file_name -> metadata
        
        # Text splitter for initial chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        print("✅ In-Memory Document Processor initialized with BERT embeddings")
    
    def process_uploaded_files(self, uploaded_files: List[Any], chunk_size: int = 500, chunk_overlap: int = 100) -> str:
        """Process uploaded files immediately and store in memory."""
        if not uploaded_files:
            return "No files to process"
        
        # Update text splitter parameters
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        total_chunks = 0
        processed_files = []
        
        for uploaded_file in uploaded_files:
            try:
                # Create temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_file_path = temp_file.name
                
                # Load document
                loader = self._get_loader(temp_file_path, uploaded_file.name)
                docs = loader.load()
                
                # Process each document
                for doc_idx, doc in enumerate(docs):
                    # Initial chunking
                    chunks = self.text_splitter.split_documents([doc])
                    
                    # Process each chunk with BERT embeddings
                    for i, chunk in enumerate(chunks):
                        chunk_id = f"{uploaded_file.name}_{doc_idx}_{i}"
                        
                        # Generate BERT embedding for semantic search
                        embedding = self.embedder.encode(chunk.page_content)
                        
                        # Create document entry
                        self.documents[chunk_id] = {
                            'content': chunk.page_content,
                            'metadata': chunk.metadata,
                            'source': uploaded_file.name,
                            'chunk_index': i,
                            'total_chunks': len(chunks),
                            'embedding': embedding.tolist(),  # Convert numpy array to list
                            'file_hash': hashlib.md5(uploaded_file.getvalue()).hexdigest()
                        }
                        
                        # Add to word-based index
                        self._add_to_word_index(chunk_id, chunk.page_content)
                        
                        # Add to semantic index
                        self._add_to_semantic_index(chunk_id, embedding)
                        
                        total_chunks += 1
                
                # Store file metadata
                self.file_metadata[uploaded_file.name] = {
                    'size': len(uploaded_file.getvalue()),
                    'type': uploaded_file.type,
                    'chunks': len(chunks),
                    'processed_at': st.session_state.get('current_time', 'unknown')
                }
                
                processed_files.append(uploaded_file.name)
                
                # Clean up temporary file
                os.remove(temp_file_path)
                
            except Exception as e:
                print(f"⚠️ Error processing {uploaded_file.name}: {e}")
                continue
        
        return f"✅ Processed {total_chunks} chunks from {len(processed_files)} files in memory"
    
    def _get_loader(self, file_path: str, file_name: str):
        """Get appropriate document loader."""
        extension = os.path.splitext(file_name)[1].lower()
        
        if extension == ".pdf":
            return PyPDFLoader(file_path)
        elif extension == ".csv":
            return CSVLoader(file_path=file_path)
        elif extension == ".docx":
            return Docx2txtLoader(file_path=file_path)
        elif extension == ".txt":
            return TextLoader(file_path=file_path)
        
        # Default to text loader
        return TextLoader(file_path)
    
    def _add_to_word_index(self, chunk_id: str, content: str):
        """Add document chunk to word-based search index."""
        words = content.lower().split()
        for word in words:
            if len(word) > 2:  # Skip short words
                if word not in self.document_index:
                    self.document_index[word] = []
                if chunk_id not in self.document_index[word]:
                    self.document_index[word].append(chunk_id)
    
    def _add_to_semantic_index(self, chunk_id: str, embedding: np.ndarray):
        """Add document chunk to semantic index."""
        # Use embedding hash as key for semantic index
        embedding_hash = hashlib.md5(embedding.tobytes()).hexdigest()
        self.semantic_index[embedding_hash] = chunk_id
    
    def search_documents(self, query: str, max_results: int = 5, use_semantic: bool = True) -> List[Dict[str, Any]]:
        """Search documents using both word-based and semantic search."""
        results = []
        scored_chunks = {}
        
        if use_semantic:
            # Semantic search using BERT embeddings
            query_embedding = self.embedder.encode(query)
            
            # Calculate similarity scores
            for chunk_id, doc_data in self.documents.items():
                doc_embedding = np.array(doc_data['embedding'])
                similarity = np.dot(query_embedding, doc_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                )
                scored_chunks[chunk_id] = similarity
        
        # Word-based search as fallback or supplement
        query_words = query.lower().split()
        stop_words = {'what', 'are', 'is', 'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        meaningful_words = [word for word in query_words if word not in stop_words]
        
        for word in meaningful_words:
            if word in self.document_index:
                for chunk_id in self.document_index[word]:
                    if chunk_id not in scored_chunks:
                        scored_chunks[chunk_id] = 0
                    scored_chunks[chunk_id] += 1
        
        # Sort by score and return top results
        sorted_chunks = sorted(scored_chunks.items(), key=lambda x: x[1], reverse=True)
        
        for chunk_id, score in sorted_chunks[:max_results]:
            if chunk_id in self.documents:
                doc_data = self.documents[chunk_id].copy()
                doc_data['relevance_score'] = float(score)
                # Remove embedding from result to save memory
                if 'embedding' in doc_data:
                    del doc_data['embedding']
                results.append(doc_data)
        
        return results
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Get all documents in memory."""
        results = []
        for doc_data in self.documents.values():
            result = doc_data.copy()
            if 'embedding' in result:
                del result['embedding']  # Remove embedding to save memory
            results.append(result)
        return results
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        total_content_length = sum(len(doc['content']) for doc in self.documents.values())
        sources = list(set(doc['source'] for doc in self.documents.values()))
        
        return {
            'total_chunks': len(self.documents),
            'total_sources': len(sources),
            'sources': sources,
            'total_content_length': total_content_length,
            'average_chunk_length': total_content_length / len(self.documents) if self.documents else 0,
            'memory_type': 'in_memory_bert_processed'
        }
    
    def clear_memory(self) -> str:
        """Clear all documents from memory."""
        self.documents.clear()
        self.document_index.clear()
        self.semantic_index.clear()
        self.file_metadata.clear()
        return "✅ All documents cleared from memory"
    
    def get_document_by_source(self, source: str) -> List[Dict[str, Any]]:
        """Get all chunks from a specific source file."""
        results = []
        for doc_data in self.documents.values():
            if doc_data['source'] == source:
                result = doc_data.copy()
                if 'embedding' in result:
                    del result['embedding']
                results.append(result)
        return results


# Global instance for the application
_processor_instance = None

def get_in_memory_processor() -> InMemoryDocumentProcessor:
    """Get the global in-memory document processor instance."""
    global _processor_instance
    if _processor_instance is None:
        _processor_instance = InMemoryDocumentProcessor()
    return _processor_instance

def process_documents_in_memory(uploaded_files: List[Any], chunk_size: int = 500, chunk_overlap: int = 100) -> str:
    """Process uploaded documents and store in memory."""
    processor = get_in_memory_processor()
    return processor.process_uploaded_files(uploaded_files, chunk_size, chunk_overlap)

def search_documents_in_memory(query: str, max_results: int = 5, use_semantic: bool = True) -> List[Dict[str, Any]]:
    """Search documents in memory."""
    processor = get_in_memory_processor()
    return processor.search_documents(query, max_results, use_semantic)

def get_all_documents_from_memory() -> List[Dict[str, Any]]:
    """Get all documents from memory."""
    processor = get_in_memory_processor()
    return processor.get_all_documents()

def get_memory_stats() -> Dict[str, Any]:
    """Get memory statistics."""
    processor = get_in_memory_processor()
    return processor.get_memory_stats()

def clear_memory() -> str:
    """Clear all documents from memory."""
    processor = get_in_memory_processor()
    return processor.clear_memory()

