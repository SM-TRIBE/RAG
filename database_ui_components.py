"""
UI components for database-integrated document management.
Provides Streamlit components that work with the database system.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import json

from database_document_processor import get_database_processor
from database_manager import get_database_manager
from database_migrations import check_database_health


def render_database_status():
    """Render database status and health information."""
    st.subheader("🗄️ Database Status")
    
    try:
        # Get database health
        health = check_database_health()
        
        # Display health status
        if health['status'] == 'healthy':
            st.success("✅ Database is healthy")
        elif health['status'] == 'unhealthy':
            st.warning("⚠️ Database has issues")
            for issue in health['issues']:
                st.error(f"• {issue}")
        else:
            st.error("❌ Database health check failed")
        
        # Display table information
        if 'tables' in health:
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Database Tables:**")
                for table_name, table_info in health['tables'].items():
                    status = "✅" if table_info['exists'] else "❌"
                    st.write(f"{status} {table_name}")
            
            with col2:
                st.write("**Migration Status:**")
                st.write(f"Applied Migrations: {health['migrations']['applied']}")
                st.write(f"Latest Version: {health['migrations']['latest']}")
        
    except Exception as e:
        st.error(f"Error checking database status: {str(e)}")


def render_database_statistics():
    """Render comprehensive database statistics."""
    st.subheader("📊 Database Statistics")
    
    try:
        processor = get_database_processor()
        stats = processor.get_database_stats()
        
        if not stats:
            st.warning("No statistics available")
            return
        
        # Create columns for metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Total Documents",
                value=stats.get('total_documents', 0),
                delta=None
            )
        
        with col2:
            st.metric(
                label="Total Chunks",
                value=stats.get('total_chunks', 0),
                delta=None
            )
        
        with col3:
            st.metric(
                label="Total File Size",
                value=f"{stats.get('total_file_size', 0) / (1024*1024):.1f} MB",
                delta=None
            )
        
        with col4:
            st.metric(
                label="Avg Chunk Size",
                value=f"{stats.get('average_chunk_size', 0):.0f} chars",
                delta=None
            )
        
        # Documents by type chart
        if 'documents_by_type' in stats and stats['documents_by_type']:
            st.write("**Documents by Type:**")
            type_data = stats['documents_by_type']
            
            fig = px.pie(
                values=list(type_data.values()),
                names=list(type_data.keys()),
                title="Document Distribution by Type"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Documents by status chart
        if 'documents_by_status' in stats and stats['documents_by_status']:
            st.write("**Documents by Processing Status:**")
            status_data = stats['documents_by_status']
            
            fig = px.bar(
                x=list(status_data.keys()),
                y=list(status_data.values()),
                title="Document Processing Status",
                labels={'x': 'Status', 'y': 'Count'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # File size over time (if we have upload timestamps)
        st.write("**Database Health Metrics:**")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"Search Index Entries: {stats.get('total_search_entries', 0)}")
        
        with col2:
            st.write(f"Average Chunk Size: {stats.get('average_chunk_size', 0):.0f} characters")
        
    except Exception as e:
        st.error(f"Error loading database statistics: {str(e)}")


def render_document_management():
    """Render document management interface."""
    st.subheader("📁 Document Management")
    
    # Document list with filtering
    col1, col2, col3 = st.columns(3)
    
    with col1:
        file_type_filter = st.selectbox(
            "Filter by File Type",
            ["All", "pdf", "txt", "docx", "csv", "md"]
        )
    
    with col2:
        status_filter = st.selectbox(
            "Filter by Status",
            ["All", "pending", "processing", "completed", "failed"]
        )
    
    with col3:
        limit = st.number_input("Documents to Show", min_value=10, max_value=1000, value=50)
    
    try:
        processor = get_database_processor()
        
        # Get documents
        documents = processor.list_documents(
            limit=limit,
            file_type=file_type_filter if file_type_filter != "All" else None,
            status=status_filter if status_filter != "All" else None
        )
        
        if not documents:
            st.info("No documents found")
            return
        
        # Display documents in a table
        st.write(f"**Found {len(documents)} documents:**")
        
        # Create DataFrame for better display
        df_data = []
        for doc in documents:
            df_data.append({
                'ID': doc['id'],
                'Filename': doc['filename'],
                'Type': doc['file_type'],
                'Size (MB)': f"{doc['file_size'] / (1024*1024):.2f}",
                'Status': doc['processing_status'],
                'Uploaded': doc['upload_timestamp'][:10] if doc['upload_timestamp'] else 'Unknown',
                'Active': 'Yes' if doc['is_active'] else 'No'
            })
        
        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True)
        
        # Document actions
        st.write("**Document Actions:**")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🔄 Refresh List"):
                st.rerun()
        
        with col2:
            if st.button("🗑️ Clear All (Soft Delete)"):
                if st.session_state.get('confirm_clear', False):
                    # Perform soft delete for all documents
                    db_manager = get_database_manager()
                    for doc in documents:
                        db_manager.delete_document(doc['id'], soft_delete=True)
                    st.success("All documents soft deleted")
                    st.session_state.confirm_clear = False
                    st.rerun()
                else:
                    st.session_state.confirm_clear = True
                    st.warning("Click again to confirm clearing all documents")
        
        with col3:
            if st.button("📊 View Statistics"):
                st.session_state.show_stats = True
        
    except Exception as e:
        st.error(f"Error loading documents: {str(e)}")


def render_document_details(document_id: int):
    """Render detailed information for a specific document."""
    st.subheader(f"📄 Document Details - ID: {document_id}")
    
    try:
        processor = get_database_processor()
        doc_info = processor.get_document_info(document_id)
        
        if not doc_info:
            st.error("Document not found")
            return
        
        document = doc_info['document']
        chunks = doc_info['chunks']
        logs = doc_info['processing_logs']
        
        # Document information
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Document Information:**")
            st.write(f"**Filename:** {document['filename']}")
            st.write(f"**Type:** {document['file_type']}")
            st.write(f"**Size:** {document['file_size'] / (1024*1024):.2f} MB")
            st.write(f"**Status:** {document['processing_status']}")
            st.write(f"**Uploaded:** {document['upload_timestamp']}")
        
        with col2:
            st.write("**Processing Information:**")
            st.write(f"**Chunks:** {len(chunks)}")
            st.write(f"**Hash:** {document['file_hash'][:16]}...")
            st.write(f"**Active:** {'Yes' if document['is_active'] else 'No'}")
            if document['processing_error']:
                st.error(f"**Error:** {document['processing_error']}")
        
        # Chunks preview
        st.write("**Document Chunks:**")
        if chunks:
            # Show first few chunks
            for i, chunk in enumerate(chunks[:5]):
                with st.expander(f"Chunk {chunk['chunk_index']} ({chunk['content_length']} chars)"):
                    st.text(chunk['content'][:500] + "..." if len(chunk['content']) > 500 else chunk['content'])
            
            if len(chunks) > 5:
                st.info(f"... and {len(chunks) - 5} more chunks")
        else:
            st.info("No chunks available")
        
        # Processing logs
        if logs:
            st.write("**Processing Logs:**")
            for log in logs:
                status_icon = "✅" if log['status'] == 'completed' else "❌" if log['status'] == 'failed' else "⏳"
                st.write(f"{status_icon} **{log['operation']}** - {log['status']} ({log['timestamp']})")
                if log['message']:
                    st.write(f"   {log['message']}")
        
        # Document actions
        st.write("**Actions:**")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🗑️ Delete Document", key=f"delete_{document_id}"):
                if processor.delete_document(document_id, soft_delete=True):
                    st.success("Document deleted")
                    st.rerun()
                else:
                    st.error("Failed to delete document")
        
        with col2:
            if st.button("🔄 Refresh", key=f"refresh_{document_id}"):
                st.rerun()
        
        with col3:
            if st.button("📊 View Chunks", key=f"chunks_{document_id}"):
                st.session_state.show_chunks = document_id
        
    except Exception as e:
        st.error(f"Error loading document details: {str(e)}")


def render_database_search():
    """Render database search interface."""
    st.subheader("🔍 Database Search")
    
    # Search options
    col1, col2 = st.columns(2)
    
    with col1:
        search_query = st.text_input("Search Query", placeholder="Enter your search query...")
        search_type = st.selectbox("Search Type", ["Semantic", "Keyword", "Both"])
    
    with col2:
        limit = st.number_input("Results Limit", min_value=1, max_value=100, value=10)
        document_id = st.number_input("Document ID (optional)", min_value=1, value=0)
    
    if st.button("🔍 Search") and search_query:
        try:
            processor = get_database_processor()
            
            # Perform search based on type
            if search_type == "Semantic":
                results = processor.search_documents(
                    search_query, limit, document_id if document_id > 0 else None, use_embeddings=True
                )
            elif search_type == "Keyword":
                results = processor.search_documents(
                    search_query, limit, document_id if document_id > 0 else None, use_embeddings=False
                )
            else:  # Both
                semantic_results = processor.search_documents(
                    search_query, limit//2, document_id if document_id > 0 else None, use_embeddings=True
                )
                keyword_results = processor.search_documents(
                    search_query, limit//2, document_id if document_id > 0 else None, use_embeddings=False
                )
                results = semantic_results + keyword_results
            
            if not results:
                st.info("No results found")
                return
            
            st.write(f"**Found {len(results)} results:**")
            
            # Display results
            for i, result in enumerate(results):
                with st.expander(f"Result {i+1} - Document ID: {result.get('document_id', 'Unknown')}"):
                    st.write(f"**Content:** {result['content'][:300]}...")
                    st.write(f"**Chunk Index:** {result.get('chunk_index', 'Unknown')}")
                    st.write(f"**Length:** {result.get('content_length', 'Unknown')} characters")
                    if 'relevance_score' in result:
                        st.write(f"**Relevance Score:** {result['relevance_score']:.3f}")
        
        except Exception as e:
            st.error(f"Error performing search: {str(e)}")


def render_database_upload():
    """Render database upload interface."""
    st.subheader("📤 Upload Documents to Database")
    
    # Upload files
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=['txt', 'pdf', 'docx', 'csv', 'md'],
        accept_multiple_files=True,
        help="Upload multiple files at once. Supported formats: TXT, PDF, DOCX, CSV, MD"
    )
    
    if uploaded_files:
        # Processing options
        col1, col2, col3 = st.columns(3)
        
        with col1:
            chunk_size = st.number_input("Chunk Size", min_value=100, max_value=2000, value=1000)
        
        with col2:
            chunk_overlap = st.number_input("Chunk Overlap", min_value=0, max_value=500, value=200)
        
        with col3:
            collection_name = st.text_input("Collection Name (optional)", placeholder="My Collection")
        
        # Process files
        if st.button("🚀 Process and Store Documents"):
            try:
                processor = get_database_processor()
                
                with st.spinner("Processing documents..."):
                    result = processor.process_uploaded_files(
                        uploaded_files, chunk_size, chunk_overlap, collection_name
                    )
                
                if result['success']:
                    st.success(f"✅ {result['message']}")
                    
                    # Show processed files
                    if result['processed_files']:
                        st.write("**Processed Files:**")
                        for file_info in result['processed_files']:
                            st.write(f"• {file_info['filename']} - {file_info['chunks_added']} chunks")
                    
                    # Show errors if any
                    if result.get('errors'):
                        st.write("**Errors:**")
                        for error in result['errors']:
                            st.error(f"• {error}")
                else:
                    st.error(f"❌ {result['message']}")
            
            except Exception as e:
                st.error(f"Error processing files: {str(e)}")


def render_database_sidebar():
    """Render database management sidebar."""
    with st.sidebar:
        st.header("🗄️ Database Management")
        
        # Quick stats
        try:
            processor = get_database_processor()
            stats = processor.get_database_stats()
            
            st.metric("Documents", stats.get('total_documents', 0))
            st.metric("Chunks", stats.get('total_chunks', 0))
            st.metric("File Size", f"{stats.get('total_file_size', 0) / (1024*1024):.1f} MB")
        
        except Exception as e:
            st.error(f"Error loading stats: {str(e)}")
        
        # Navigation
        st.write("**Navigation:**")
        if st.button("📊 Statistics"):
            st.session_state.db_page = "stats"
        
        if st.button("📁 Documents"):
            st.session_state.db_page = "documents"
        
        if st.button("🔍 Search"):
            st.session_state.db_page = "search"
        
        if st.button("📤 Upload"):
            st.session_state.db_page = "upload"
        
        if st.button("⚙️ Settings"):
            st.session_state.db_page = "settings"


def render_database_main():
    """Render main database management interface."""
    # Initialize session state
    if 'db_page' not in st.session_state:
        st.session_state.db_page = "stats"
    
    # Render sidebar
    render_database_sidebar()
    
    # Render main content based on selected page
    if st.session_state.db_page == "stats":
        render_database_status()
        st.divider()
        render_database_statistics()
    
    elif st.session_state.db_page == "documents":
        render_document_management()
        
        # Show document details if selected
        if 'selected_document' in st.session_state:
            st.divider()
            render_document_details(st.session_state.selected_document)
    
    elif st.session_state.db_page == "search":
        render_database_search()
    
    elif st.session_state.db_page == "upload":
        render_database_upload()
    
    elif st.session_state.db_page == "settings":
        st.subheader("⚙️ Database Settings")
        st.info("Database settings and maintenance options will be available here.")
        
        # Database cleanup
        if st.button("🧹 Clean Old Logs"):
            try:
                db_manager = get_database_manager()
                deleted = db_manager.cleanup_old_logs(30)
                st.success(f"Cleaned up {deleted} old log entries")
            except Exception as e:
                st.error(f"Error cleaning logs: {str(e)}")


# Export functions for use in main app
def get_database_ui_components():
    """Get all database UI components."""
    return {
        'render_database_status': render_database_status,
        'render_database_statistics': render_database_statistics,
        'render_document_management': render_document_management,
        'render_document_details': render_document_details,
        'render_database_search': render_database_search,
        'render_database_upload': render_database_upload,
        'render_database_sidebar': render_database_sidebar,
        'render_database_main': render_database_main
    }
