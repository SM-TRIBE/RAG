# Database System for Document Management

A comprehensive database system for saving and managing uploaded documents in the PHI RAG application.

## 🏗️ Architecture

The database system consists of several interconnected components:

### Core Components

1. **Database Models** (`database_models.py`)
   - SQLAlchemy models for all database tables
   - Document, DocumentChunk, SearchIndex, and related tables
   - Utility functions for data serialization

2. **Database Manager** (`database_manager.py`)
   - CRUD operations for documents and chunks
   - Search functionality with keyword and semantic search
   - Statistics and analytics
   - Data integrity and cleanup operations

3. **Migration System** (`database_migrations.py`)
   - Database schema versioning
   - Automated migrations for schema updates
   - Health checks and integrity validation
   - Backup and restore functionality

4. **Document Processor** (`database_document_processor.py`)
   - File upload and processing
   - Chunking with embeddings
   - Integration with existing document processing pipeline
   - Search and retrieval operations

5. **API Endpoints** (`database_api.py`)
   - REST API for document management
   - File upload endpoints
   - Search and query endpoints
   - Statistics and health monitoring

6. **UI Components** (`database_ui_components.py`)
   - Streamlit components for database management
   - Document listing and management interface
   - Search interface
   - Statistics and analytics dashboard

7. **Integration Module** (`database_integration.py`)
   - Unified interface for all database operations
   - Backward compatibility with existing RAG system
   - Health monitoring and system status

## 📊 Database Schema

### Main Tables

#### Documents Table
- `id`: Primary key
- `filename`: Original filename
- `file_type`: File extension/type
- `file_size`: Size in bytes
- `file_hash`: MD5 hash for deduplication
- `upload_timestamp`: When uploaded
- `processing_status`: pending/processing/completed/failed
- `metadata_json`: Additional metadata as JSON
- `is_active`: Soft delete flag

#### Document Chunks Table
- `id`: Primary key
- `document_id`: Foreign key to documents
- `chunk_index`: Order within document
- `content`: Chunk text content
- `content_length`: Character count
- `chunk_hash`: Hash for deduplication
- `embedding_vector`: BERT embedding as JSON
- `embedding_model`: Model used for embedding
- `metadata_json`: Chunk-specific metadata

#### Search Index Table
- `id`: Primary key
- `document_id`: Foreign key to documents
- `chunk_id`: Foreign key to chunks
- `word`: Indexed word
- `word_position`: Position in chunk
- `word_frequency`: How many times word appears
- `is_stop_word`: Stop word flag

#### Additional Tables
- `document_collections`: For organizing documents
- `collection_documents`: Many-to-many relationship
- `processing_logs`: Operation tracking
- `system_config`: Configuration storage
- `schema_migrations`: Migration tracking

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Initialize Database

```python
from database_integration import get_database_system

# Initialize the database system
system = get_database_system()

# Check health
health = system.get_health_status()
print(f"Database Status: {health['status']}")
```

### 3. Process Documents

```python
# Process uploaded files
result = system.process_documents(
    uploaded_files=uploaded_files,
    chunk_size=1000,
    chunk_overlap=200,
    collection_name="My Collection"
)

print(f"Processed {result['total_chunks']} chunks from {len(result['processed_files'])} files")
```

### 4. Search Documents

```python
# Search documents
results = system.search_documents(
    query="your search query",
    limit=10,
    use_embeddings=True
)

for result in results:
    print(f"Document {result['document_id']}: {result['content'][:100]}...")
```

## 🔧 Configuration

### Database URL
The system uses SQLite by default, but can be configured for other databases:

```python
# SQLite (default)
database_url = "sqlite:///./document_database.db"

# PostgreSQL
database_url = "postgresql://user:password@localhost/dbname"

# MySQL
database_url = "mysql://user:password@localhost/dbname"
```

### Processing Parameters
- `chunk_size`: Size of text chunks (default: 1000)
- `chunk_overlap`: Overlap between chunks (default: 200)
- `embedding_model`: Model for embeddings (default: all-MiniLM-L6-v2)

## 📈 Features

### Document Management
- ✅ Upload and process multiple file types (PDF, TXT, DOCX, CSV, MD)
- ✅ Automatic chunking with configurable parameters
- ✅ BERT embeddings for semantic search
- ✅ Deduplication using file hashes
- ✅ Soft delete functionality
- ✅ Processing status tracking

### Search Capabilities
- ✅ Semantic search using BERT embeddings
- ✅ Keyword search with word indexing
- ✅ Hybrid search combining both methods
- ✅ Relevance scoring
- ✅ Filtering by document type and status

### Data Management
- ✅ Comprehensive statistics and analytics
- ✅ Processing logs and audit trail
- ✅ Database health monitoring
- ✅ Automated cleanup of old logs
- ✅ Backup and restore functionality

### API Interface
- ✅ REST API for all operations
- ✅ File upload endpoints
- ✅ Search and query endpoints
- ✅ Statistics and health endpoints
- ✅ Error handling and validation

### UI Components
- ✅ Streamlit integration
- ✅ Document management interface
- ✅ Search interface
- ✅ Statistics dashboard
- ✅ Upload interface

## 🔍 Usage Examples

### Basic Document Processing

```python
from database_integration import process_documents_with_database

# Process files
result = process_documents_with_database(
    uploaded_files=files,
    chunk_size=1000,
    chunk_overlap=200
)

if result['success']:
    print(f"Success: {result['message']}")
    print(f"Processed files: {result['processed_files']}")
else:
    print(f"Error: {result['message']}")
```

### Advanced Search

```python
from database_integration import search_documents_in_database

# Semantic search
results = search_documents_in_database(
    query="machine learning algorithms",
    limit=5,
    use_embeddings=True
)

# Keyword search
results = search_documents_in_database(
    query="machine learning algorithms",
    limit=5,
    use_embeddings=False
)
```

### Database Statistics

```python
from database_integration import get_database_statistics

stats = get_database_statistics()
print(f"Total documents: {stats['total_documents']}")
print(f"Total chunks: {stats['total_chunks']}")
print(f"Total file size: {stats['total_file_size'] / (1024*1024):.1f} MB")
```

### API Server

```python
from database_integration import run_database_api_server

# Run API server
run_database_api_server(host='0.0.0.0', port=5000, debug=True)
```

## 🛠️ Maintenance

### Health Checks

```python
from database_integration import get_database_health

health = get_database_health()
if health['status'] != 'healthy':
    print(f"Database issues: {health['database_health']['issues']}")
```

### Cleanup

```python
from database_integration import get_database_system

system = get_database_system()
deleted_logs = system.cleanup_old_logs(days_to_keep=30)
print(f"Cleaned up {deleted_logs} old log entries")
```

### Backup

```python
system = get_database_system()
success = system.backup_database("backup_2024.db")
if success:
    print("Backup created successfully")
```

## 🔒 Security Considerations

- File uploads are validated by extension
- File size limits are enforced (100MB default)
- SQL injection protection through SQLAlchemy ORM
- Input validation on all API endpoints
- Soft delete preserves data integrity

## 📝 Migration Guide

### From In-Memory System

The database system is designed to work alongside the existing in-memory system:

```python
# Old way (in-memory)
from in_memory_document_processor import process_documents_in_memory
result = process_documents_in_memory(files, chunk_size, chunk_overlap)

# New way (database)
from database_integration import process_documents_with_database
result = process_documents_with_database(files, chunk_size, chunk_overlap)
```

### RAG Integration

```python
# Create database-powered RAG system
from database_integration import create_database_rag_system

rag_system = create_database_rag_system(llm)
response = rag_system.get_direct_response("your question")
```

## 🐛 Troubleshooting

### Common Issues

1. **Database not found**: Run migrations first
2. **Import errors**: Install all dependencies from requirements.txt
3. **Memory issues**: Reduce chunk_size or use database cleanup
4. **Search not working**: Check if embeddings are generated

### Debug Mode

```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Check system health
health = get_database_health()
print(json.dumps(health, indent=2))
```

## 📚 API Reference

### REST API Endpoints

- `GET /api/health` - System health check
- `GET /api/status` - Database statistics
- `GET /api/documents` - List documents
- `GET /api/documents/{id}` - Get document details
- `POST /api/documents/upload` - Upload documents
- `DELETE /api/documents/{id}` - Delete document
- `POST /api/search` - Search documents
- `GET /api/database/stats` - Database statistics

### Python API

- `get_database_system()` - Get system instance
- `process_documents_with_database()` - Process files
- `search_documents_in_database()` - Search documents
- `get_database_statistics()` - Get statistics
- `run_database_api_server()` - Run API server

## 🤝 Contributing

1. Follow the existing code structure
2. Add tests for new features
3. Update documentation
4. Ensure backward compatibility
5. Run health checks before submitting

## 📄 License

This database system is part of the PHI RAG application and follows the same license terms.
