"""
Advanced document processing with semantic chunking and metadata enrichment.
"""

import tempfile
import os
import hashlib
from typing import List, Dict, Any, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
)
from langchain_core.documents import Document
# from langchain_community.vectorstores.utils import filter_complex_metadata
from config import SUPPORTED_FILE_TYPES


class AdvancedDocumentProcessor:
    """Advanced document processor with semantic chunking and metadata enrichment."""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,  # Optimal size for most models
            chunk_overlap=200,  # 20% overlap for context preservation
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
        )
    
    def get_document_loader(self, file_path: str, file_extension: str):
        """Returns the appropriate document loader based on the file extension."""
        if file_extension == ".pdf": 
            return PyPDFLoader(file_path)
        if file_extension == ".csv": 
            return CSVLoader(file_path=file_path)
        if file_extension == ".docx": 
            return Docx2txtLoader(file_path=file_path)
        if file_extension == ".txt": 
            return TextLoader(file_path=file_path)
        return None
    
    def enrich_metadata(self, doc: Document, source_name: str, chunk_index: int, total_chunks: int) -> Dict[str, Any]:
        """Enrich document metadata with additional context."""
        # Generate content hash for deduplication
        content_hash = hashlib.md5(doc.page_content.encode()).hexdigest()
        
        # Extract key information from content
        content_preview = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
        word_count = len(doc.page_content.split())
        
        # Generate hypothetical questions for better retrieval
        hypothetical_questions = self._generate_hypothetical_questions(doc.page_content)
        
        return {
            "source": source_name,
            "file_type": os.path.splitext(source_name)[1],
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            "content_hash": content_hash,
            "content_preview": content_preview,
            "word_count": word_count,
            "hypothetical_questions": " | ".join(hypothetical_questions),  # Convert list to string
            "chunk_size": len(doc.page_content),
            "is_header": self._is_likely_header(doc.page_content),
            "contains_numbers": any(char.isdigit() for char in doc.page_content),
            "contains_dates": self._contains_dates(doc.page_content)
        }
    
    def _generate_hypothetical_questions(self, content: str) -> List[str]:
        """Generate hypothetical questions that this chunk might answer."""
        questions = []
        
        # Simple heuristic-based question generation
        if "what" in content.lower() or "definition" in content.lower():
            questions.append("What is this about?")
        
        if "how" in content.lower() or "process" in content.lower():
            questions.append("How does this work?")
        
        if "why" in content.lower() or "reason" in content.lower():
            questions.append("Why is this important?")
        
        if any(char.isdigit() for char in content):
            questions.append("What are the numbers or statistics?")
        
        if ":" in content and len(content.split(":")) > 1:
            questions.append("What are the key points?")
        
        return questions[:3]  # Limit to 3 questions
    
    def _is_likely_header(self, content: str) -> bool:
        """Determine if content is likely a header."""
        return (
            len(content) < 100 and 
            (content.isupper() or 
             content.count('\n') == 0 and 
             len(content.split()) <= 10)
        )
    
    def _contains_dates(self, content: str) -> bool:
        """Check if content contains date-like patterns."""
        import re
        date_patterns = [
            r'\d{4}',  # Years
            r'\d{1,2}/\d{1,2}/\d{2,4}',  # MM/DD/YYYY
            r'\d{1,2}-\d{1,2}-\d{2,4}',  # MM-DD-YYYY
        ]
        return any(re.search(pattern, content) for pattern in date_patterns)
    
    def _filter_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Filter metadata to ensure ChromaDB compatibility."""
        filtered = {}
        for key, value in metadata.items():
            # Only keep simple types that ChromaDB supports
            if isinstance(value, (str, int, float, bool, type(None))):
                filtered[key] = value
            elif isinstance(value, list):
                # Convert lists to strings
                filtered[key] = " | ".join(str(item) for item in value)
            else:
                # Convert other types to strings
                filtered[key] = str(value)
        return filtered
    
    def process_documents(self, uploaded_files: List[Any], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
        """Process uploaded files with advanced chunking and metadata enrichment."""
        all_chunks = []
        
        # Update splitter parameters
        self.text_splitter.chunk_size = chunk_size
        self.text_splitter.chunk_overlap = chunk_overlap
        
        for source_doc in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(source_doc.name)[1]) as tmp_file:
                tmp_file.write(source_doc.read())
                temp_file_path = tmp_file.name
            
            loader = self.get_document_loader(temp_file_path, os.path.splitext(source_doc.name)[1])
            if loader:
                docs = loader.load()
                
                # Process each document
                for doc in docs:
                    # Filter original document metadata first
                    doc.metadata = self._filter_metadata(doc.metadata)
                    
                    # Split into chunks
                    chunks = self.text_splitter.split_documents([doc])
                    
                    # Enrich each chunk with metadata
                    for i, chunk in enumerate(chunks):
                        enriched_metadata = self.enrich_metadata(
                            chunk, 
                            source_doc.name, 
                            i, 
                            len(chunks)
                        )
                        chunk.metadata.update(enriched_metadata)
                        
                        # Filter metadata to ensure ChromaDB compatibility
                        chunk.metadata = self._filter_metadata(chunk.metadata)
                    
                    all_chunks.extend(chunks)
            
            # Clean up temporary file
            os.remove(temp_file_path)
        
        return all_chunks


def process_uploaded_files_advanced(uploaded_files: List[Any], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """Advanced document processing function."""
    processor = AdvancedDocumentProcessor()
    return processor.process_documents(uploaded_files, chunk_size, chunk_overlap)
