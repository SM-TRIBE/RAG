"""
Database models for document management system.
"""

from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, Boolean, ForeignKey, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.dialects.sqlite import JSON
from datetime import datetime
import hashlib
import json
from typing import Dict, Any, List, Optional

Base = declarative_base()


class Document(Base):
    """Main document table storing document metadata and file information."""
    
    __tablename__ = 'documents'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_type = Column(String(50), nullable=False)
    file_size = Column(Integer, nullable=False)
    file_hash = Column(String(64), nullable=False, unique=True)  # MD5 hash for deduplication
    upload_timestamp = Column(DateTime, default=datetime.utcnow)
    last_modified = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    processing_status = Column(String(50), default='pending')  # pending, processing, completed, failed
    processing_error = Column(Text, nullable=True)
    metadata_json = Column(JSON, nullable=True)  # Store additional metadata as JSON
    is_active = Column(Boolean, default=True)
    
    # Relationships
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")
    search_indexes = relationship("SearchIndex", back_populates="document", cascade="all, delete-orphan")
    
    # Indexes
    __table_args__ = (
        Index('idx_filename', 'filename'),
        Index('idx_file_hash', 'file_hash'),
        Index('idx_upload_timestamp', 'upload_timestamp'),
        Index('idx_processing_status', 'processing_status'),
    )


class DocumentChunk(Base):
    """Document chunks table storing individual text chunks with embeddings."""
    
    __tablename__ = 'document_chunks'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey('documents.id'), nullable=False)
    chunk_index = Column(Integer, nullable=False)  # Order within the document
    content = Column(Text, nullable=False)
    content_length = Column(Integer, nullable=False)
    chunk_hash = Column(String(64), nullable=False)  # Hash of content for deduplication
    embedding_vector = Column(JSON, nullable=True)  # Store embedding as JSON array
    embedding_model = Column(String(100), nullable=True)  # Model used for embedding
    metadata_json = Column(JSON, nullable=True)  # Additional chunk metadata
    created_timestamp = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    document = relationship("Document", back_populates="chunks")
    search_indexes = relationship("SearchIndex", back_populates="chunk", cascade="all, delete-orphan")
    
    # Indexes
    __table_args__ = (
        Index('idx_document_id', 'document_id'),
        Index('idx_chunk_index', 'chunk_index'),
        Index('idx_chunk_hash', 'chunk_hash'),
        Index('idx_content_length', 'content_length'),
    )


class SearchIndex(Base):
    """Search index table for fast text search capabilities."""
    
    __tablename__ = 'search_index'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey('documents.id'), nullable=False)
    chunk_id = Column(Integer, ForeignKey('document_chunks.id'), nullable=False)
    word = Column(String(100), nullable=False)
    word_position = Column(Integer, nullable=False)  # Position of word in chunk
    word_frequency = Column(Integer, default=1)  # How many times word appears in chunk
    is_stop_word = Column(Boolean, default=False)
    created_timestamp = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    document = relationship("Document", back_populates="search_indexes")
    chunk = relationship("DocumentChunk", back_populates="search_indexes")
    
    # Indexes
    __table_args__ = (
        Index('idx_word', 'word'),
        Index('idx_document_word', 'document_id', 'word'),
        Index('idx_chunk_word', 'chunk_id', 'word'),
        Index('idx_word_frequency', 'word_frequency'),
    )


class DocumentCollection(Base):
    """Collections table for organizing documents into groups."""
    
    __tablename__ = 'document_collections'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False, unique=True)
    description = Column(Text, nullable=True)
    created_timestamp = Column(DateTime, default=datetime.utcnow)
    last_modified = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    metadata_json = Column(JSON, nullable=True)
    
    # Indexes
    __table_args__ = (
        Index('idx_collection_name', 'name'),
        Index('idx_collection_active', 'is_active'),
    )


class CollectionDocument(Base):
    """Many-to-many relationship between collections and documents."""
    
    __tablename__ = 'collection_documents'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    collection_id = Column(Integer, ForeignKey('document_collections.id'), nullable=False)
    document_id = Column(Integer, ForeignKey('documents.id'), nullable=False)
    added_timestamp = Column(DateTime, default=datetime.utcnow)
    
    # Indexes
    __table_args__ = (
        Index('idx_collection_doc', 'collection_id', 'document_id'),
    )


class ProcessingLog(Base):
    """Log table for tracking document processing operations."""
    
    __tablename__ = 'processing_logs'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey('documents.id'), nullable=False)
    operation = Column(String(100), nullable=False)  # upload, process, index, delete, etc.
    status = Column(String(50), nullable=False)  # started, completed, failed
    message = Column(Text, nullable=True)
    processing_time_ms = Column(Integer, nullable=True)
    created_timestamp = Column(DateTime, default=datetime.utcnow)
    metadata_json = Column(JSON, nullable=True)
    
    # Indexes
    __table_args__ = (
        Index('idx_document_operation', 'document_id', 'operation'),
        Index('idx_processing_timestamp', 'created_timestamp'),
        Index('idx_processing_status', 'status'),
    )


class SystemConfig(Base):
    """System configuration table for storing application settings."""
    
    __tablename__ = 'system_config'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    config_key = Column(String(255), nullable=False, unique=True)
    config_value = Column(Text, nullable=False)
    config_type = Column(String(50), default='string')  # string, int, float, bool, json
    description = Column(Text, nullable=True)
    created_timestamp = Column(DateTime, default=datetime.utcnow)
    last_modified = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Indexes
    __table_args__ = (
        Index('idx_config_key', 'config_key'),
    )


# Utility functions for working with the models
def calculate_file_hash(file_content: bytes) -> str:
    """Calculate MD5 hash of file content."""
    return hashlib.md5(file_content).hexdigest()


def calculate_chunk_hash(content: str) -> str:
    """Calculate MD5 hash of chunk content."""
    return hashlib.md5(content.encode('utf-8')).hexdigest()


def serialize_embedding(embedding: List[float]) -> str:
    """Serialize embedding vector to JSON string."""
    return json.dumps(embedding)


def deserialize_embedding(embedding_json: str) -> List[float]:
    """Deserialize embedding vector from JSON string."""
    return json.loads(embedding_json)


def create_document_metadata(
    filename: str,
    file_type: str,
    file_size: int,
    additional_metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Create standardized document metadata."""
    metadata = {
        'filename': filename,
        'file_type': file_type,
        'file_size': file_size,
        'upload_timestamp': datetime.utcnow().isoformat(),
        'processing_version': '1.0'
    }
    
    if additional_metadata:
        metadata.update(additional_metadata)
    
    return metadata


def create_chunk_metadata(
    chunk_index: int,
    total_chunks: int,
    content_length: int,
    additional_metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Create standardized chunk metadata."""
    metadata = {
        'chunk_index': chunk_index,
        'total_chunks': total_chunks,
        'content_length': content_length,
        'created_timestamp': datetime.utcnow().isoformat()
    }
    
    if additional_metadata:
        metadata.update(additional_metadata)
    
    return metadata
