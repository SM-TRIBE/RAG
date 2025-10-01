"""
In-Memory Document Retriever for direct AI access to chunked data.
"""

from typing import List, Any
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from in_memory_document_processor import get_in_memory_processor


class InMemoryDocumentRetriever(BaseRetriever):
    """In-memory document retriever with direct access to chunked data."""
    
    # Define Pydantic fields
    processor: Any = None
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self):
        super().__init__()
        self.processor = get_in_memory_processor()
    
    def _get_relevant_documents(
        self, 
        query: str, 
        *, 
        run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Get relevant documents from in-memory processor."""
        return self.get_relevant_documents(query)
    
    def get_relevant_documents(self, query: str, *, run_manager=None, **kwargs) -> List[Document]:
        """Get relevant documents using semantic and word-based search."""
        # Search documents in memory
        results = self.processor.search_documents(query, max_results=5, use_semantic=True)
        
        # Convert to LangChain Document format
        documents = []
        for result in results:
            doc = Document(
                page_content=result['content'],
                metadata=result['metadata']
            )
            # Add additional metadata
            if hasattr(doc.metadata, 'update'):
                doc.metadata.update({
                    'source': result['source'],
                    'chunk_index': result['chunk_index'],
                    'total_chunks': result['total_chunks'],
                    'relevance_score': result.get('relevance_score', 0)
                })
            else:
                # If metadata is not a dict, create a new dict with all metadata
                doc.metadata = {
                    **result['metadata'],
                    'source': result['source'],
                    'chunk_index': result['chunk_index'],
                    'total_chunks': result['total_chunks'],
                    'relevance_score': result.get('relevance_score', 0)
                }
            documents.append(doc)
        
        return documents


class OptimizedInMemoryRetriever(InMemoryDocumentRetriever):
    """Optimized in-memory retriever for Cerebras models."""
    
    def get_relevant_documents(self, query: str, *, run_manager=None, **kwargs) -> List[Document]:
        """Get relevant documents with optimized search for Cerebras models."""
        # Use fewer results for efficiency
        results = self.processor.search_documents(query, max_results=3, use_semantic=True)
        
        # Convert to LangChain Document format
        documents = []
        for result in results:
            doc = Document(
                page_content=result['content'],
                metadata=result['metadata']
            )
            # Add additional metadata
            if hasattr(doc.metadata, 'update'):
                doc.metadata.update({
                    'source': result['source'],
                    'chunk_index': result['chunk_index'],
                    'total_chunks': result['total_chunks'],
                    'relevance_score': result.get('relevance_score', 0)
                })
            else:
                # If metadata is not a dict, create a new dict with all metadata
                doc.metadata = {
                    **result['metadata'],
                    'source': result['source'],
                    'chunk_index': result['chunk_index'],
                    'total_chunks': result['total_chunks'],
                    'relevance_score': result.get('relevance_score', 0)
                }
            documents.append(doc)
        
        return documents
