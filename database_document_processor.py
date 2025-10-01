"""
Database-integrated document processor that combines file processing with database storage.
"""

import os
import tempfile
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    TextLoader, CSVLoader, Docx2txtLoader, PyPDFLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np

from database_manager import get_database_manager
from database_migrations import run_database_migrations
from database_models import ProcessingLog
from sqlalchemy import desc


class DatabaseDocumentProcessor:
    """Document processor that integrates with the database system."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize the database document processor."""
        # Initialize database
        run_database_migrations()
        self.db_manager = get_database_manager()
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
        )
        
        # Initialize embedding model
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        print("✅ Database Document Processor initialized")
    
    def process_uploaded_files(
        self, 
        uploaded_files: List[Any], 
        chunk_size: int = 1000, 
        chunk_overlap: int = 200,
        collection_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """Process uploaded files and store in database."""
        if not uploaded_files:
            return {
                "success": False,
                "message": "No files to process",
                "processed_files": [],
                "total_chunks": 0
            }
        
        # Update text splitter parameters
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " "]
        )
        
        processed_files = []
        total_chunks = 0
        errors = []
        
        for uploaded_file in uploaded_files:
            try:
                # Process individual file
                result = self._process_single_file(uploaded_file, collection_name)
                
                if result["success"]:
                    processed_files.append({
                        "filename": uploaded_file.name,
                        "document_id": result["document_id"],
                        "chunks_added": result["chunks_added"]
                    })
                    total_chunks += result["chunks_added"]
                else:
                    errors.append(f"{uploaded_file.name}: {result['message']}")
                    
            except Exception as e:
                error_msg = f"Error processing {uploaded_file.name}: {str(e)}"
                errors.append(error_msg)
                print(f"⚠️ {error_msg}")
        
        return {
            "success": len(processed_files) > 0,
            "message": f"Processed {len(processed_files)} files with {total_chunks} total chunks",
            "processed_files": processed_files,
            "total_chunks": total_chunks,
            "errors": errors
        }
    
    def _process_single_file(
        self, 
        uploaded_file: Any, 
        collection_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """Process a single uploaded file."""
        try:
            # Create document record
            file_content = uploaded_file.getvalue()
            file_type = self._get_file_type(uploaded_file.name)
            
            success, message, document_id = self.db_manager.create_document(
                filename=uploaded_file.name,
                file_content=file_content,
                file_type=file_type,
                additional_metadata={
                    "original_name": uploaded_file.name,
                    "collection": collection_name,
                    "processor_version": "1.0"
                }
            )
            
            if not success:
                return {"success": False, "message": message, "document_id": None, "chunks_added": 0}
            
            # Update status to processing
            self.db_manager.update_document_status(document_id, "processing")
            
            # Process file content
            chunks_data = self._extract_and_chunk_file(uploaded_file)
            
            if not chunks_data:
                self.db_manager.update_document_status(document_id, "failed", "No content extracted")
                return {"success": False, "message": "No content extracted", "document_id": document_id, "chunks_added": 0}
            
            # Add chunks to database
            success, message, chunks_added = self.db_manager.add_document_chunks(
                document_id, chunks_data, "all-MiniLM-L6-v2"
            )
            
            if not success:
                self.db_manager.update_document_status(document_id, "failed", message)
                return {"success": False, "message": message, "document_id": document_id, "chunks_added": 0}
            
            # Update status to completed
            self.db_manager.update_document_status(document_id, "completed")
            
            return {
                "success": True,
                "message": f"Successfully processed {uploaded_file.name}",
                "document_id": document_id,
                "chunks_added": chunks_added
            }
            
        except Exception as e:
            error_msg = f"Error processing file: {str(e)}"
            if 'document_id' in locals():
                self.db_manager.update_document_status(document_id, "failed", error_msg)
            return {"success": False, "message": error_msg, "document_id": None, "chunks_added": 0}
    
    def _get_file_type(self, filename: str) -> str:
        """Get file type from filename."""
        extension = os.path.splitext(filename)[1].lower()
        type_mapping = {
            '.pdf': 'pdf',
            '.txt': 'text',
            '.docx': 'docx',
            '.csv': 'csv',
            '.md': 'markdown'
        }
        return type_mapping.get(extension, 'unknown')
    
    def _extract_and_chunk_file(self, uploaded_file: Any) -> List[Dict[str, Any]]:
        """Extract content from file and split into chunks."""
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as temp_file:
                temp_file.write(uploaded_file.getvalue())
                temp_file_path = temp_file.name
            
            # Load document
            loader = self._get_loader(temp_file_path, uploaded_file.name)
            if not loader:
                return []
            
            docs = loader.load()
            chunks_data = []
            
            # Process each document
            for doc_idx, doc in enumerate(docs):
                # Split into chunks
                chunks = self.text_splitter.split_documents([doc])
                
                # Process each chunk
                for i, chunk in enumerate(chunks):
                    # Generate embedding
                    embedding = self.embedder.encode(chunk.page_content)
                    
                    # Create chunk data
                    chunk_data = {
                        'content': chunk.page_content,
                        'metadata': chunk.metadata,
                        'embedding': embedding.tolist(),
                        'chunk_index': i,
                        'total_chunks': len(chunks)
                    }
                    
                    chunks_data.append(chunk_data)
            
            # Clean up temporary file
            os.remove(temp_file_path)
            
            return chunks_data
            
        except Exception as e:
            print(f"Error extracting content: {e}")
            return []
    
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
            return TextLoader(file_path)
        elif extension == ".md":
            return TextLoader(file_path)
        
        return None
    
    def search_documents(
        self, 
        query: str, 
        limit: int = 10, 
        document_id: Optional[int] = None,
        use_embeddings: bool = True
    ) -> List[Dict[str, Any]]:
        """Search documents using database."""
        if use_embeddings:
            return self._semantic_search(query, limit, document_id)
        else:
            return self.db_manager.search_chunks(query, limit, document_id)
    
    def _semantic_search(
        self, 
        query: str, 
        limit: int = 10, 
        document_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Perform semantic search using embeddings."""
        try:
            # Get query embedding
            query_embedding = self.embedder.encode(query)
            
            # Get all chunks (or from specific document)
            if document_id:
                chunks = self.db_manager.get_document_chunks(document_id, limit=1000)
            else:
                # Get chunks from all documents
                chunks = []
                documents = self.db_manager.list_documents(limit=100)
                for doc in documents:
                    doc_chunks = self.db_manager.get_document_chunks(doc['id'], limit=100)
                    chunks.extend(doc_chunks)
            
            # Calculate similarities
            scored_chunks = []
            for chunk in chunks:
                if chunk.get('embedding_vector'):
                    chunk_embedding = np.array(chunk['embedding_vector'])
                    similarity = np.dot(query_embedding, chunk_embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(chunk_embedding)
                    )
                    scored_chunks.append((chunk, similarity))
            
            # Sort by similarity and return top results
            scored_chunks.sort(key=lambda x: x[1], reverse=True)
            
            return [chunk for chunk, score in scored_chunks[:limit]]
            
        except Exception as e:
            print(f"Error in semantic search: {e}")
            return []
    
    def get_document_info(self, document_id: int) -> Optional[Dict[str, Any]]:
        """Get comprehensive document information."""
        document = self.db_manager.get_document(document_id)
        if not document:
            return None
        
        # Get chunks
        chunks = self.db_manager.get_document_chunks(document_id)
        
        # Get processing logs
        session = self.db_manager.get_session()
        try:
            logs = session.query(ProcessingLog).filter(
                ProcessingLog.document_id == document_id
            ).order_by(desc(ProcessingLog.created_timestamp)).limit(10).all()
            
            log_data = []
            for log in logs:
                log_data.append({
                    'operation': log.operation,
                    'status': log.status,
                    'message': log.message,
                    'timestamp': log.created_timestamp.isoformat(),
                    'processing_time_ms': log.processing_time_ms
                })
        except Exception as e:
            print(f"Error getting logs: {e}")
            log_data = []
        finally:
            self.db_manager.close_session(session)
        
        return {
            'document': document,
            'chunks': chunks,
            'chunk_count': len(chunks),
            'processing_logs': log_data
        }
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get comprehensive database statistics."""
        return self.db_manager.get_database_stats()
    
    def delete_document(self, document_id: int, soft_delete: bool = True) -> bool:
        """Delete a document."""
        return self.db_manager.delete_document(document_id, soft_delete)
    
    def list_documents(
        self, 
        limit: int = 100, 
        offset: int = 0, 
        file_type: Optional[str] = None,
        status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List documents with filtering."""
        return self.db_manager.list_documents(limit, offset, file_type, status)


# Global processor instance
_processor_instance = None

def get_database_processor() -> DatabaseDocumentProcessor:
    """Get the global database document processor instance."""
    global _processor_instance
    if _processor_instance is None:
        _processor_instance = DatabaseDocumentProcessor()
    return _processor_instance

def process_documents_with_database(
    uploaded_files: List[Any], 
    chunk_size: int = 1000, 
    chunk_overlap: int = 200,
    collection_name: Optional[str] = None
) -> Dict[str, Any]:
    """Process documents using the database system."""
    processor = get_database_processor()
    return processor.process_uploaded_files(uploaded_files, chunk_size, chunk_overlap, collection_name)

def search_documents_in_database(
    query: str, 
    limit: int = 10, 
    document_id: Optional[int] = None,
    use_embeddings: bool = True
) -> List[Dict[str, Any]]:
    """Search documents using the database system."""
    processor = get_database_processor()
    return processor.search_documents(query, limit, document_id, use_embeddings)

def get_database_document_info(document_id: int) -> Optional[Dict[str, Any]]:
    """Get document information from database."""
    processor = get_database_processor()
    return processor.get_document_info(document_id)

def get_database_statistics() -> Dict[str, Any]:
    """Get database statistics."""
    processor = get_database_processor()
    return processor.get_database_stats()
