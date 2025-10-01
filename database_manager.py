"""
Database manager for document management system.
Provides comprehensive CRUD operations and query capabilities.
"""

import os
import json
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from sqlalchemy import create_engine, func, and_, or_, desc, asc
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from database_models import (
    Base, Document, DocumentChunk, SearchIndex, DocumentCollection, 
    CollectionDocument, ProcessingLog, SystemConfig,
    calculate_file_hash, calculate_chunk_hash, serialize_embedding,
    deserialize_embedding, create_document_metadata, create_chunk_metadata
)


class DatabaseManager:
    """Comprehensive database manager for document operations."""
    
    def __init__(self, database_url: str = "sqlite:///./document_database.db"):
        """Initialize database manager with connection."""
        self.database_url = database_url
        self.engine = create_engine(database_url, echo=False)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        
        # Create all tables
        Base.metadata.create_all(bind=self.engine)
        
        print(f"✅ Database manager initialized with {database_url}")
    
    def get_session(self) -> Session:
        """Get database session."""
        return self.SessionLocal()
    
    def close_session(self, session: Session):
        """Close database session."""
        session.close()
    
    # Document CRUD Operations
    def create_document(
        self, 
        filename: str, 
        file_content: bytes, 
        file_type: str,
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> Tuple[bool, str, Optional[int]]:
        """Create a new document record."""
        session = self.get_session()
        try:
            # Calculate file hash for deduplication
            file_hash = calculate_file_hash(file_content)
            
            # Check if document already exists
            existing_doc = session.query(Document).filter(Document.file_hash == file_hash).first()
            if existing_doc:
                return False, f"Document with hash {file_hash} already exists", existing_doc.id
            
            # Create document record
            document = Document(
                filename=filename,
                original_filename=filename,
                file_type=file_type,
                file_size=len(file_content),
                file_hash=file_hash,
                processing_status='pending',
                metadata_json=create_document_metadata(
                    filename, file_type, len(file_content), additional_metadata
                )
            )
            
            session.add(document)
            session.commit()
            session.refresh(document)
            
            # Log the operation
            self._log_processing_operation(
                session, document.id, 'upload', 'completed', 
                f"Document uploaded successfully", None
            )
            
            return True, "Document created successfully", document.id
            
        except IntegrityError as e:
            session.rollback()
            return False, f"Database integrity error: {str(e)}", None
        except Exception as e:
            session.rollback()
            return False, f"Error creating document: {str(e)}", None
        finally:
            self.close_session(session)
    
    def get_document(self, document_id: int) -> Optional[Dict[str, Any]]:
        """Get document by ID."""
        session = self.get_session()
        try:
            document = session.query(Document).filter(Document.id == document_id).first()
            if document:
                return self._document_to_dict(document)
            return None
        except Exception as e:
            print(f"Error getting document: {e}")
            return None
        finally:
            self.close_session(session)
    
    def get_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """Get document by file hash."""
        session = self.get_session()
        try:
            document = session.query(Document).filter(Document.file_hash == file_hash).first()
            if document:
                return self._document_to_dict(document)
            return None
        except Exception as e:
            print(f"Error getting document by hash: {e}")
            return None
        finally:
            self.close_session(session)
    
    def list_documents(
        self, 
        limit: int = 100, 
        offset: int = 0, 
        file_type: Optional[str] = None,
        status: Optional[str] = None,
        active_only: bool = True
    ) -> List[Dict[str, Any]]:
        """List documents with filtering options."""
        session = self.get_session()
        try:
            query = session.query(Document)
            
            if active_only:
                query = query.filter(Document.is_active == True)
            
            if file_type:
                query = query.filter(Document.file_type == file_type)
            
            if status:
                query = query.filter(Document.processing_status == status)
            
            documents = query.order_by(desc(Document.upload_timestamp)).offset(offset).limit(limit).all()
            
            return [self._document_to_dict(doc) for doc in documents]
            
        except Exception as e:
            print(f"Error listing documents: {e}")
            return []
        finally:
            self.close_session(session)
    
    def update_document_status(
        self, 
        document_id: int, 
        status: str, 
        error_message: Optional[str] = None
    ) -> bool:
        """Update document processing status."""
        session = self.get_session()
        try:
            document = session.query(Document).filter(Document.id == document_id).first()
            if not document:
                return False
            
            document.processing_status = status
            if error_message:
                document.processing_error = error_message
            
            session.commit()
            
            # Log the status change
            self._log_processing_operation(
                session, document_id, 'status_update', 'completed',
                f"Status updated to {status}", None
            )
            
            return True
            
        except Exception as e:
            session.rollback()
            print(f"Error updating document status: {e}")
            return False
        finally:
            self.close_session(session)
    
    def delete_document(self, document_id: int, soft_delete: bool = True) -> bool:
        """Delete document (soft or hard delete)."""
        session = self.get_session()
        try:
            document = session.query(Document).filter(Document.id == document_id).first()
            if not document:
                return False
            
            if soft_delete:
                document.is_active = False
                session.commit()
                self._log_processing_operation(
                    session, document_id, 'soft_delete', 'completed',
                    "Document soft deleted", None
                )
            else:
                # Hard delete - remove all related records
                session.query(SearchIndex).filter(SearchIndex.document_id == document_id).delete()
                session.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete()
                session.query(CollectionDocument).filter(CollectionDocument.document_id == document_id).delete()
                session.delete(document)
                session.commit()
                self._log_processing_operation(
                    session, document_id, 'hard_delete', 'completed',
                    "Document hard deleted", None
                )
            
            return True
            
        except Exception as e:
            session.rollback()
            print(f"Error deleting document: {e}")
            return False
        finally:
            self.close_session(session)
    
    # Document Chunk Operations
    def add_document_chunks(
        self, 
        document_id: int, 
        chunks: List[Dict[str, Any]], 
        embedding_model: str = "all-MiniLM-L6-v2"
    ) -> Tuple[bool, str, int]:
        """Add chunks to a document."""
        session = self.get_session()
        try:
            # Verify document exists
            document = session.query(Document).filter(Document.id == document_id).first()
            if not document:
                return False, "Document not found", 0
            
            added_chunks = 0
            
            for i, chunk_data in enumerate(chunks):
                content = chunk_data.get('content', '')
                if not content:
                    continue
                
                # Calculate chunk hash
                chunk_hash = calculate_chunk_hash(content)
                
                # Check if chunk already exists
                existing_chunk = session.query(DocumentChunk).filter(
                    and_(
                        DocumentChunk.document_id == document_id,
                        DocumentChunk.chunk_hash == chunk_hash
                    )
                ).first()
                
                if existing_chunk:
                    continue
                
                # Create chunk record
                chunk = DocumentChunk(
                    document_id=document_id,
                    chunk_index=i,
                    content=content,
                    content_length=len(content),
                    chunk_hash=chunk_hash,
                    embedding_vector=serialize_embedding(chunk_data.get('embedding', [])),
                    embedding_model=embedding_model,
                    metadata_json=create_chunk_metadata(
                        i, len(chunks), len(content), chunk_data.get('metadata', {})
                    )
                )
                
                session.add(chunk)
                session.flush()  # Flush to get the chunk ID
                added_chunks += 1
                
                # Add to search index
                self._add_to_search_index(session, document_id, chunk.id, content)
            
            session.commit()
            
            # Update document status
            self.update_document_status(document_id, 'completed')
            
            self._log_processing_operation(
                session, document_id, 'chunk_processing', 'completed',
                f"Added {added_chunks} chunks", None
            )
            
            return True, f"Added {added_chunks} chunks", added_chunks
            
        except Exception as e:
            session.rollback()
            return False, f"Error adding chunks: {str(e)}", 0
        finally:
            self.close_session(session)
    
    def get_document_chunks(
        self, 
        document_id: int, 
        limit: int = 100, 
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """Get chunks for a document."""
        session = self.get_session()
        try:
            chunks = session.query(DocumentChunk).filter(
                DocumentChunk.document_id == document_id
            ).order_by(asc(DocumentChunk.chunk_index)).offset(offset).limit(limit).all()
            
            return [self._chunk_to_dict(chunk) for chunk in chunks]
            
        except Exception as e:
            print(f"Error getting document chunks: {e}")
            return []
        finally:
            self.close_session(session)
    
    def search_chunks(
        self, 
        query: str, 
        limit: int = 10, 
        document_id: Optional[int] = None,
        use_embeddings: bool = False
    ) -> List[Dict[str, Any]]:
        """Search chunks by text content."""
        session = self.get_session()
        try:
            # Basic text search
            search_query = session.query(DocumentChunk).join(Document)
            
            if document_id:
                search_query = search_query.filter(DocumentChunk.document_id == document_id)
            
            # Search in content
            search_query = search_query.filter(
                DocumentChunk.content.ilike(f"%{query}%")
            )
            
            chunks = search_query.order_by(desc(DocumentChunk.created_timestamp)).limit(limit).all()
            
            return [self._chunk_to_dict(chunk) for chunk in chunks]
            
        except Exception as e:
            print(f"Error searching chunks: {e}")
            return []
        finally:
            self.close_session(session)
    
    # Search Index Operations
    def _add_to_search_index(self, session: Session, document_id: int, chunk_id: int, content: str):
        """Add words to search index."""
        words = content.lower().split()
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
            'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'shall'
        }
        
        for position, word in enumerate(words):
            if len(word) > 2 and word not in stop_words:
                # Check if word already indexed for this chunk
                existing = session.query(SearchIndex).filter(
                    and_(
                        SearchIndex.chunk_id == chunk_id,
                        SearchIndex.word == word
                    )
                ).first()
                
                if existing:
                    existing.word_frequency += 1
                else:
                    search_entry = SearchIndex(
                        document_id=document_id,
                        chunk_id=chunk_id,
                        word=word,
                        word_position=position,
                        word_frequency=1,
                        is_stop_word=word in stop_words
                    )
                    session.add(search_entry)
    
    def search_documents_by_keywords(
        self, 
        keywords: List[str], 
        limit: int = 10,
        document_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Search documents by keywords using search index."""
        session = self.get_session()
        try:
            # Build search query
            search_query = session.query(DocumentChunk).join(SearchIndex).join(Document)
            
            if document_id:
                search_query = search_query.filter(DocumentChunk.document_id == document_id)
            
            # Search for any of the keywords
            keyword_conditions = [SearchIndex.word.ilike(f"%{keyword}%") for keyword in keywords]
            search_query = search_query.filter(or_(*keyword_conditions))
            
            # Group by chunk and order by relevance
            chunks = search_query.group_by(DocumentChunk.id).order_by(
                desc(func.sum(SearchIndex.word_frequency))
            ).limit(limit).all()
            
            return [self._chunk_to_dict(chunk) for chunk in chunks]
            
        except Exception as e:
            print(f"Error searching by keywords: {e}")
            return []
        finally:
            self.close_session(session)
    
    # Statistics and Analytics
    def get_database_stats(self) -> Dict[str, Any]:
        """Get comprehensive database statistics."""
        session = self.get_session()
        try:
            stats = {
                'total_documents': session.query(Document).filter(Document.is_active == True).count(),
                'total_chunks': session.query(DocumentChunk).count(),
                'total_search_entries': session.query(SearchIndex).count(),
                'documents_by_type': {},
                'documents_by_status': {},
                'total_file_size': 0,
                'average_chunk_size': 0
            }
            
            # Documents by type
            type_counts = session.query(
                Document.file_type, func.count()
            ).filter(Document.is_active == True).group_by(Document.file_type).all()
            
            stats['documents_by_type'] = {file_type: count for file_type, count in type_counts}
            
            # Documents by status
            status_counts = session.query(
                Document.processing_status, func.count()
            ).filter(Document.is_active == True).group_by(Document.processing_status).all()
            
            stats['documents_by_status'] = {status: count for status, count in status_counts}
            
            # Total file size
            total_size = session.query(func.sum(Document.file_size)).filter(
                Document.is_active == True
            ).scalar()
            stats['total_file_size'] = total_size or 0
            
            # Average chunk size
            avg_chunk_size = session.query(func.avg(DocumentChunk.content_length)).scalar()
            stats['average_chunk_size'] = round(avg_chunk_size or 0, 2)
            
            return stats
            
        except Exception as e:
            print(f"Error getting database stats: {e}")
            return {}
        finally:
            self.close_session(session)
    
    # Utility Methods
    def _document_to_dict(self, document: Document) -> Dict[str, Any]:
        """Convert document model to dictionary."""
        return {
            'id': document.id,
            'filename': document.filename,
            'original_filename': document.original_filename,
            'file_type': document.file_type,
            'file_size': document.file_size,
            'file_hash': document.file_hash,
            'upload_timestamp': document.upload_timestamp.isoformat() if document.upload_timestamp else None,
            'last_modified': document.last_modified.isoformat() if document.last_modified else None,
            'processing_status': document.processing_status,
            'processing_error': document.processing_error,
            'metadata': document.metadata_json,
            'is_active': document.is_active
        }
    
    def _chunk_to_dict(self, chunk: DocumentChunk) -> Dict[str, Any]:
        """Convert chunk model to dictionary."""
        return {
            'id': chunk.id,
            'document_id': chunk.document_id,
            'chunk_index': chunk.chunk_index,
            'content': chunk.content,
            'content_length': chunk.content_length,
            'chunk_hash': chunk.chunk_hash,
            'embedding_vector': deserialize_embedding(chunk.embedding_vector) if chunk.embedding_vector else None,
            'embedding_model': chunk.embedding_model,
            'metadata': chunk.metadata_json,
            'created_timestamp': chunk.created_timestamp.isoformat() if chunk.created_timestamp else None
        }
    
    def _log_processing_operation(
        self, 
        session: Session, 
        document_id: int, 
        operation: str, 
        status: str, 
        message: str, 
        processing_time_ms: Optional[int] = None
    ):
        """Log a processing operation."""
        try:
            log_entry = ProcessingLog(
                document_id=document_id,
                operation=operation,
                status=status,
                message=message,
                processing_time_ms=processing_time_ms
            )
            session.add(log_entry)
        except Exception as e:
            print(f"Error logging operation: {e}")
    
    def cleanup_old_logs(self, days_to_keep: int = 30) -> int:
        """Clean up old processing logs."""
        session = self.get_session()
        try:
            cutoff_date = datetime.utcnow() - timedelta(days=days_to_keep)
            deleted_count = session.query(ProcessingLog).filter(
                ProcessingLog.created_timestamp < cutoff_date
            ).delete()
            session.commit()
            return deleted_count
        except Exception as e:
            session.rollback()
            print(f"Error cleaning up logs: {e}")
            return 0
        finally:
            self.close_session(session)


# Global database manager instance
_database_manager = None

def get_database_manager() -> DatabaseManager:
    """Get the global database manager instance."""
    global _database_manager
    if _database_manager is None:
        _database_manager = DatabaseManager()
    return _database_manager
