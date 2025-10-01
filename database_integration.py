"""
Database integration module that ties together all database components.
Provides a unified interface for the database system.
"""

import os
import sys
from typing import List, Dict, Any, Optional
from datetime import datetime

# Import all database components
from database_models import Base, Document, DocumentChunk, SearchIndex
from database_manager import get_database_manager, DatabaseManager
from database_migrations import get_migration_manager, run_database_migrations, check_database_health
from database_document_processor import get_database_processor, DatabaseDocumentProcessor
from database_api import get_document_api, DocumentAPI
from database_ui_components import get_database_ui_components


class DatabaseSystem:
    """Unified database system interface."""
    
    def __init__(self, database_url: str = "sqlite:///./document_database.db"):
        """Initialize the complete database system."""
        self.database_url = database_url
        self.manager = None
        self.processor = None
        self.api = None
        self.migration_manager = None
        self.ui_components = None
        
        # Initialize components
        self._initialize_system()
    
    def _initialize_system(self):
        """Initialize all database system components."""
        try:
            print("🚀 Initializing Database System...")
            
            # Run migrations first
            print("📋 Running database migrations...")
            run_database_migrations()
            
            # Initialize components
            print("🔧 Initializing database manager...")
            self.manager = get_database_manager()
            
            print("📄 Initializing document processor...")
            self.processor = get_database_processor()
            
            print("🌐 Initializing API...")
            self.api = get_document_api()
            
            print("📊 Initializing migration manager...")
            self.migration_manager = get_migration_manager()
            
            print("🎨 Initializing UI components...")
            self.ui_components = get_database_ui_components()
            
            print("✅ Database System initialized successfully!")
            
        except Exception as e:
            print(f"❌ Error initializing database system: {str(e)}")
            raise
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get comprehensive system health status."""
        try:
            # Check database health
            db_health = check_database_health()
            
            # Get statistics
            stats = self.manager.get_database_stats()
            
            return {
                'status': 'healthy' if db_health['status'] == 'healthy' else 'unhealthy',
                'database_health': db_health,
                'statistics': stats,
                'timestamp': datetime.utcnow().isoformat(),
                'components': {
                    'manager': self.manager is not None,
                    'processor': self.processor is not None,
                    'api': self.api is not None,
                    'migration_manager': self.migration_manager is not None,
                    'ui_components': self.ui_components is not None
                }
            }
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.utcnow().isoformat()
            }
    
    def process_documents(
        self, 
        uploaded_files: List[Any], 
        chunk_size: int = 1000, 
        chunk_overlap: int = 200,
        collection_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """Process and store documents in the database."""
        return self.processor.process_uploaded_files(
            uploaded_files, chunk_size, chunk_overlap, collection_name
        )
    
    def search_documents(
        self, 
        query: str, 
        limit: int = 10, 
        document_id: Optional[int] = None,
        use_embeddings: bool = True
    ) -> List[Dict[str, Any]]:
        """Search documents in the database."""
        return self.processor.search_documents(query, limit, document_id, use_embeddings)
    
    def get_document_info(self, document_id: int) -> Optional[Dict[str, Any]]:
        """Get detailed information about a document."""
        return self.processor.get_document_info(document_id)
    
    def list_documents(
        self, 
        limit: int = 100, 
        offset: int = 0, 
        file_type: Optional[str] = None,
        status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """List documents with optional filtering."""
        return self.manager.list_documents(limit, offset, file_type, status)
    
    def delete_document(self, document_id: int, soft_delete: bool = True) -> bool:
        """Delete a document."""
        return self.manager.delete_document(document_id, soft_delete)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics."""
        return self.manager.get_database_stats()
    
    def cleanup_old_logs(self, days_to_keep: int = 30) -> int:
        """Clean up old processing logs."""
        return self.manager.cleanup_old_logs(days_to_keep)
    
    def backup_database(self, backup_path: str) -> bool:
        """Create a backup of the database."""
        return self.migration_manager.backup_database(backup_path)
    
    def restore_database(self, backup_path: str) -> bool:
        """Restore database from backup."""
        return self.migration_manager.restore_database(backup_path)
    
    def run_api_server(self, host: str = '0.0.0.0', port: int = 5000, debug: bool = False):
        """Run the API server."""
        self.api.run(host=host, port=port, debug=debug)
    
    def get_ui_components(self) -> Dict[str, Any]:
        """Get UI components for Streamlit integration."""
        return self.ui_components


# Global database system instance
_database_system = None

def get_database_system() -> DatabaseSystem:
    """Get the global database system instance."""
    global _database_system
    if _database_system is None:
        _database_system = DatabaseSystem()
    return _database_system

def initialize_database_system(database_url: str = "sqlite:///./document_database.db") -> DatabaseSystem:
    """Initialize the database system with custom URL."""
    global _database_system
    _database_system = DatabaseSystem(database_url)
    return _database_system

def get_database_health() -> Dict[str, Any]:
    """Get database system health status."""
    system = get_database_system()
    return system.get_health_status()

def process_documents_with_database(
    uploaded_files: List[Any], 
    chunk_size: int = 1000, 
    chunk_overlap: int = 200,
    collection_name: Optional[str] = None
) -> Dict[str, Any]:
    """Process documents using the database system."""
    system = get_database_system()
    return system.process_documents(uploaded_files, chunk_size, chunk_overlap, collection_name)

def search_documents_in_database(
    query: str, 
    limit: int = 10, 
    document_id: Optional[int] = None,
    use_embeddings: bool = True
) -> List[Dict[str, Any]]:
    """Search documents using the database system."""
    system = get_database_system()
    return system.search_documents(query, limit, document_id, use_embeddings)

def get_database_statistics() -> Dict[str, Any]:
    """Get database statistics."""
    system = get_database_system()
    return system.get_statistics()

def run_database_api_server(host: str = '0.0.0.0', port: int = 5000, debug: bool = False):
    """Run the database API server."""
    system = get_database_system()
    system.run_api_server(host=host, port=port, debug=debug)


# Convenience functions for backward compatibility
def create_database_rag_system(llm):
    """Create a RAG system that uses the database."""
    from direct_document_rag import DirectDocumentRAG
    
    class DatabaseRAG(DirectDocumentRAG):
        """RAG system that uses the database for document storage and retrieval."""
        
        def __init__(self, llm):
            super().__init__(llm)
            self.db_system = get_database_system()
        
        def get_direct_response(self, query: str, session_id: str = "default") -> Dict[str, Any]:
            """Get response using database search."""
            try:
                # Search documents in database
                results = self.db_system.search_documents(query, limit=5, use_embeddings=True)
                
                if not results:
                    return {
                        "answer": "No relevant documents found for your query.",
                        "source_documents": [],
                        "success": True,
                        "error": None
                    }
                
                # Convert results to Document objects
                from langchain_core.documents import Document
                source_docs = []
                for result in results:
                    doc = Document(
                        page_content=result['content'],
                        metadata={
                            'source': f"Document {result.get('document_id', 'Unknown')}",
                            'chunk_index': result.get('chunk_index', 0),
                            'relevance_score': result.get('relevance_score', 0.0)
                        }
                    )
                    source_docs.append(doc)
                
                # Create context from documents
                context = "\n\n".join([doc.page_content for doc in source_docs])
                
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
                    "source_documents": source_docs,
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
            """Get information about document access from database."""
            stats = self.db_system.get_statistics()
            
            return {
                "memory_stats": stats,
                "total_documents": stats.get('total_documents', 0),
                "has_documents": stats.get('total_documents', 0) > 0,
                "sources": f"Database with {stats.get('total_documents', 0)} documents"
            }
    
    return DatabaseRAG(llm)


if __name__ == "__main__":
    # Test the database system
    print("🧪 Testing Database System...")
    
    # Initialize system
    system = get_database_system()
    
    # Check health
    health = system.get_health_status()
    print(f"Health Status: {health['status']}")
    
    # Get statistics
    stats = system.get_statistics()
    print(f"Database Statistics: {stats}")
    
    print("✅ Database System test completed!")
