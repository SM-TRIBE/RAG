"""
API endpoints for document management operations.
Provides REST API interface for the database system.
"""

import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from flask import Flask, request, jsonify, send_file
from werkzeug.utils import secure_filename
import os
import tempfile

from database_manager import get_database_manager
from database_document_processor import get_database_processor
from database_migrations import get_migration_manager, check_database_health


class DocumentAPI:
    """REST API for document management operations."""
    
    def __init__(self):
        """Initialize the API."""
        self.app = Flask(__name__)
        self.app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
        self.db_manager = get_database_manager()
        self.processor = get_database_processor()
        self.migration_manager = get_migration_manager()
        
        # Configure allowed file extensions
        self.ALLOWED_EXTENSIONS = {'txt', 'pdf', 'docx', 'csv', 'md'}
        
        self._setup_routes()
    
    def _setup_routes(self):
        """Setup API routes."""
        
        # Health and status endpoints
        @self.app.route('/api/health', methods=['GET'])
        def health_check():
            """Check API and database health."""
            try:
                db_health = check_database_health()
                stats = self.db_manager.get_database_stats()
                
                return jsonify({
                    'status': 'healthy',
                    'timestamp': datetime.utcnow().isoformat(),
                    'database': db_health,
                    'statistics': stats
                })
            except Exception as e:
                return jsonify({
                    'status': 'unhealthy',
                    'error': str(e),
                    'timestamp': datetime.utcnow().isoformat()
                }), 500
        
        @self.app.route('/api/status', methods=['GET'])
        def get_status():
            """Get system status and statistics."""
            try:
                stats = self.db_manager.get_database_stats()
                return jsonify({
                    'success': True,
                    'data': stats,
                    'timestamp': datetime.utcnow().isoformat()
                })
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        # Document management endpoints
        @self.app.route('/api/documents', methods=['GET'])
        def list_documents():
            """List documents with optional filtering."""
            try:
                # Get query parameters
                limit = int(request.args.get('limit', 100))
                offset = int(request.args.get('offset', 0))
                file_type = request.args.get('file_type')
                status = request.args.get('status')
                
                documents = self.db_manager.list_documents(
                    limit=limit,
                    offset=offset,
                    file_type=file_type,
                    status=status
                )
                
                return jsonify({
                    'success': True,
                    'data': documents,
                    'count': len(documents),
                    'limit': limit,
                    'offset': offset
                })
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/api/documents/<int:document_id>', methods=['GET'])
        def get_document(document_id):
            """Get specific document information."""
            try:
                document = self.db_manager.get_document(document_id)
                if not document:
                    return jsonify({
                        'success': False,
                        'error': 'Document not found'
                    }), 404
                
                return jsonify({
                    'success': True,
                    'data': document
                })
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/api/documents/<int:document_id>/chunks', methods=['GET'])
        def get_document_chunks(document_id):
            """Get chunks for a specific document."""
            try:
                limit = int(request.args.get('limit', 100))
                offset = int(request.args.get('offset', 0))
                
                chunks = self.db_manager.get_document_chunks(
                    document_id, limit=limit, offset=offset
                )
                
                return jsonify({
                    'success': True,
                    'data': chunks,
                    'count': len(chunks),
                    'document_id': document_id
                })
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/api/documents/<int:document_id>', methods=['DELETE'])
        def delete_document(document_id):
            """Delete a document."""
            try:
                soft_delete = request.args.get('soft', 'true').lower() == 'true'
                
                success = self.db_manager.delete_document(document_id, soft_delete)
                
                if success:
                    return jsonify({
                        'success': True,
                        'message': f'Document {document_id} deleted successfully'
                    })
                else:
                    return jsonify({
                        'success': False,
                        'error': 'Failed to delete document'
                    }), 500
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        # Document upload and processing endpoints
        @self.app.route('/api/documents/upload', methods=['POST'])
        def upload_documents():
            """Upload and process documents."""
            try:
                if 'files' not in request.files:
                    return jsonify({
                        'success': False,
                        'error': 'No files provided'
                    }), 400
                
                files = request.files.getlist('files')
                if not files or all(file.filename == '' for file in files):
                    return jsonify({
                        'success': False,
                        'error': 'No files selected'
                    }), 400
                
                # Validate file types
                valid_files = []
                for file in files:
                    if file and self._allowed_file(file.filename):
                        valid_files.append(file)
                
                if not valid_files:
                    return jsonify({
                        'success': False,
                        'error': 'No valid files provided'
                    }), 400
                
                # Get processing parameters
                chunk_size = int(request.form.get('chunk_size', 1000))
                chunk_overlap = int(request.form.get('chunk_overlap', 200))
                collection_name = request.form.get('collection_name')
                
                # Process files
                result = self.processor.process_uploaded_files(
                    valid_files, chunk_size, chunk_overlap, collection_name
                )
                
                return jsonify({
                    'success': result['success'],
                    'message': result['message'],
                    'data': {
                        'processed_files': result['processed_files'],
                        'total_chunks': result['total_chunks'],
                        'errors': result.get('errors', [])
                    }
                })
                
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        # Search endpoints
        @self.app.route('/api/search', methods=['POST'])
        def search_documents():
            """Search documents by query."""
            try:
                data = request.get_json()
                if not data or 'query' not in data:
                    return jsonify({
                        'success': False,
                        'error': 'Query parameter required'
                    }), 400
                
                query = data['query']
                limit = data.get('limit', 10)
                document_id = data.get('document_id')
                use_embeddings = data.get('use_embeddings', True)
                
                results = self.processor.search_documents(
                    query, limit, document_id, use_embeddings
                )
                
                return jsonify({
                    'success': True,
                    'data': results,
                    'count': len(results),
                    'query': query
                })
                
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/api/search/keywords', methods=['POST'])
        def search_by_keywords():
            """Search documents by keywords."""
            try:
                data = request.get_json()
                if not data or 'keywords' not in data:
                    return jsonify({
                        'success': False,
                        'error': 'Keywords parameter required'
                    }), 400
                
                keywords = data['keywords']
                if not isinstance(keywords, list):
                    return jsonify({
                        'success': False,
                        'error': 'Keywords must be a list'
                    }), 400
                
                limit = data.get('limit', 10)
                document_id = data.get('document_id')
                
                results = self.db_manager.search_documents_by_keywords(
                    keywords, limit, document_id
                )
                
                return jsonify({
                    'success': True,
                    'data': results,
                    'count': len(results),
                    'keywords': keywords
                })
                
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        # Collection management endpoints
        @self.app.route('/api/collections', methods=['GET'])
        def list_collections():
            """List document collections."""
            try:
                # This would need to be implemented in the database manager
                return jsonify({
                    'success': True,
                    'data': [],
                    'message': 'Collections feature coming soon'
                })
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        # Database management endpoints
        @self.app.route('/api/database/stats', methods=['GET'])
        def get_database_stats():
            """Get detailed database statistics."""
            try:
                stats = self.db_manager.get_database_stats()
                return jsonify({
                    'success': True,
                    'data': stats
                })
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/api/database/cleanup', methods=['POST'])
        def cleanup_database():
            """Clean up old logs and optimize database."""
            try:
                data = request.get_json() or {}
                days_to_keep = data.get('days_to_keep', 30)
                
                deleted_logs = self.db_manager.cleanup_old_logs(days_to_keep)
                
                return jsonify({
                    'success': True,
                    'message': f'Cleaned up {deleted_logs} old log entries',
                    'deleted_logs': deleted_logs
                })
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        # Error handlers
        @self.app.errorhandler(413)
        def too_large(e):
            return jsonify({
                'success': False,
                'error': 'File too large. Maximum size is 100MB.'
            }), 413
        
        @self.app.errorhandler(404)
        def not_found(e):
            return jsonify({
                'success': False,
                'error': 'Endpoint not found'
            }), 404
        
        @self.app.errorhandler(500)
        def internal_error(e):
            return jsonify({
                'success': False,
                'error': 'Internal server error'
            }), 500
    
    def _allowed_file(self, filename):
        """Check if file extension is allowed."""
        return '.' in filename and \
               filename.rsplit('.', 1)[1].lower() in self.ALLOWED_EXTENSIONS
    
    def run(self, host='0.0.0.0', port=5000, debug=False):
        """Run the API server."""
        print(f"🚀 Starting Document Management API on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug)


# Global API instance
_api_instance = None

def get_document_api() -> DocumentAPI:
    """Get the global API instance."""
    global _api_instance
    if _api_instance is None:
        _api_instance = DocumentAPI()
    return _api_instance

def run_api_server(host='0.0.0.0', port=5000, debug=False):
    """Run the API server."""
    api = get_document_api()
    api.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    # Run the API server
    run_api_server(debug=True)
