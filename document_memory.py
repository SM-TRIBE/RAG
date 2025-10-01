"""
Direct document memory system for AI models to access uploaded documents.
"""

import streamlit as st
import os
import json
import hashlib
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader, CSVLoader, Docx2txtLoader, PyPDFLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tempfile


class DocumentMemory:
    """Persistent document memory system for AI access."""
    
    def __init__(self):
        self.documents = {}
        self.document_index = {}
        self.memory_file = "document_memory.json"
        self.load_memory()
    
    def load_memory(self):
        """Load document memory from file."""
        try:
            if os.path.exists(self.memory_file):
                with open(self.memory_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.documents = data.get('documents', {})
                    self.document_index = data.get('index', {})
                print(f"✅ Loaded {len(self.documents)} documents from memory")
        except Exception as e:
            print(f"⚠️ Could not load document memory: {e}")
            self.documents = {}
            self.document_index = {}
    
    def save_memory(self):
        """Save document memory to file."""
        try:
            data = {
                'documents': self.documents,
                'index': self.document_index
            }
            with open(self.memory_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"✅ Saved {len(self.documents)} documents to memory")
        except Exception as e:
            print(f"⚠️ Could not save document memory: {e}")
    
    def add_documents(self, uploaded_files: List[Any], chunk_size: int = 1000, chunk_overlap: int = 200):
        """Add uploaded files to document memory."""
        if not uploaded_files:
            return "No files to process"
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
        )
        
        total_chunks = 0
        
        for uploaded_file in uploaded_files:
            try:
                # Create temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    temp_file_path = tmp_file.name
                
                # Load document
                loader = self._get_loader(temp_file_path, uploaded_file.name)
                if not loader:
                    continue
                
                docs = loader.load()
                
                # Process each document
                for doc_idx, doc in enumerate(docs):
                    # Split into chunks
                    chunks = text_splitter.split_documents([doc])
                    
                    # Add each chunk to memory
                    for i, chunk in enumerate(chunks):
                        chunk_id = f"{uploaded_file.name}_{doc_idx}_{i}"
                        
                        # Create document entry
                        self.documents[chunk_id] = {
                            'content': chunk.page_content,
                            'metadata': chunk.metadata,
                            'source': uploaded_file.name,
                            'chunk_index': i,
                            'total_chunks': len(chunks)
                        }
                        
                        # Add to search index
                        self._add_to_index(chunk_id, chunk.page_content, uploaded_file.name)
                        
                        total_chunks += 1
                
                # Clean up temporary file
                os.remove(temp_file_path)
                
            except Exception as e:
                print(f"⚠️ Error processing {uploaded_file.name}: {e}")
                continue
        
        # Save to memory
        self.save_memory()
        
        return f"✅ Added {total_chunks} document chunks from {len(uploaded_files)} files"
    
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
        
        return None
    
    def _add_to_index(self, chunk_id: str, content: str, source: str):
        """Add document chunk to search index."""
        # Simple keyword indexing
        words = content.lower().split()
        for word in words:
            if len(word) > 2:  # Skip short words
                if word not in self.document_index:
                    self.document_index[word] = []
                if chunk_id not in self.document_index[word]:
                    self.document_index[word].append(chunk_id)
    
    def search_documents(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Search documents by query using improved OR logic with plural handling."""
        query_words = query.lower().split()
        results = []
        scored_chunks = {}
        
        # Remove common stop words that don't help with search
        stop_words = {'what', 'are', 'is', 'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between', 'among', 'under', 'over', 'behind', 'beyond', 'within', 'without', 'upon', 'across', 'around', 'near', 'far', 'here', 'there', 'where', 'when', 'why', 'how', 'who', 'which', 'that', 'this', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their', 'mine', 'yours', 'hers', 'ours', 'theirs', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'shall'}
        
        # Filter out stop words
        meaningful_words = [word for word in query_words if word not in stop_words]
        
        # If no meaningful words, use original query words
        if not meaningful_words:
            meaningful_words = query_words
        
        # Add word variations (singular/plural)
        search_words = set(meaningful_words)
        for word in meaningful_words:
            # Add singular version if word ends with 's'
            if word.endswith('s') and len(word) > 3:
                singular = word[:-1]
                search_words.add(singular)
            # Add plural version if word doesn't end with 's'
            elif not word.endswith('s') and len(word) > 2:
                plural = word + 's'
                search_words.add(plural)
        
        # Score chunks based on word matches (OR logic - any word match gets a score)
        for word in search_words:
            if word in self.document_index:
                for chunk_id in self.document_index[word]:
                    if chunk_id not in scored_chunks:
                        scored_chunks[chunk_id] = 0
                    scored_chunks[chunk_id] += 1
        
        # If no results found with meaningful words, try with original words
        if not scored_chunks:
            for word in query_words:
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
                doc_data['relevance_score'] = score
                results.append(doc_data)
        
        return results
    
    def search_documents_optimized(self, query: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """Optimized search for Cerebras models - faster and more focused."""
        # Use the same logic but with fewer results for efficiency
        return self.search_documents(query, max_results)
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Get all documents in memory."""
        return list(self.documents.values())
    
    def get_document_by_source(self, source: str) -> List[Dict[str, Any]]:
        """Get all chunks from a specific source file."""
        results = []
        for chunk_id, doc_data in self.documents.items():
            if doc_data['source'] == source:
                results.append(doc_data)
        return results
    
    def clear_memory(self):
        """Clear all document memory."""
        self.documents = {}
        self.document_index = {}
        self.save_memory()
        return "✅ Document memory cleared"
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        total_chunks = len(self.documents)
        sources = set()
        total_content_length = 0
        
        for doc_data in self.documents.values():
            sources.add(doc_data['source'])
            total_content_length += len(doc_data['content'])
        
        return {
            'total_chunks': total_chunks,
            'total_sources': len(sources),
            'sources': list(sources),
            'total_content_length': total_content_length,
            'average_chunk_length': total_content_length / total_chunks if total_chunks > 0 else 0
        }


# Global document memory instance
_document_memory = None

def get_document_memory() -> DocumentMemory:
    """Get the global document memory instance."""
    global _document_memory
    if _document_memory is None:
        _document_memory = DocumentMemory()
    return _document_memory

def add_documents_to_memory(uploaded_files: List[Any], chunk_size: int = 1000, chunk_overlap: int = 200) -> str:
    """Add documents to memory."""
    memory = get_document_memory()
    return memory.add_documents(uploaded_files, chunk_size, chunk_overlap)

def search_documents_in_memory(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Search documents in memory."""
    memory = get_document_memory()
    return memory.search_documents(query, max_results)

def get_all_documents_from_memory() -> List[Dict[str, Any]]:
    """Get all documents from memory."""
    memory = get_document_memory()
    return memory.get_all_documents()

def clear_document_memory() -> str:
    """Clear document memory."""
    memory = get_document_memory()
    return memory.clear_memory()

def get_document_memory_stats() -> Dict[str, Any]:
    """Get document memory statistics."""
    memory = get_document_memory()
    return memory.get_memory_stats()
