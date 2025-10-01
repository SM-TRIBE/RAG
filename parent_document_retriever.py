"""
Parent Document Retrieval system for better context preservation.
"""

from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
import streamlit as st


class ParentDocumentRetriever(BaseRetriever):
    """Retriever that returns parent documents for better context."""
    
    # Define Pydantic fields
    child_retriever: BaseRetriever
    parent_documents: Dict[str, Document]
    search_kwargs: Dict[str, Any] = {}
    
    class Config:
        arbitrary_types_allowed = True
    
    def _get_relevant_documents(
        self, 
        query: str, 
        *, 
        run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Retrieve relevant parent documents."""
        return self.get_relevant_documents(query)
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Get relevant parent documents based on child document matches."""
        # Get child documents
        child_docs = self.child_retriever.invoke(query)
        
        # Map child documents to parent documents
        parent_docs = []
        seen_parents = set()
        
        for child_doc in child_docs:
            parent_id = self._get_parent_id(child_doc)
            if parent_id and parent_id not in seen_parents:
                if parent_id in self.parent_documents:
                    parent_doc = self.parent_documents[parent_id]
                    # Add metadata about which child documents matched
                    parent_doc.metadata['matched_children'] = [
                        {
                            'chunk_index': child_doc.metadata.get('chunk_index', 0),
                            'content_preview': child_doc.metadata.get('content_preview', ''),
                            'relevance_score': child_doc.metadata.get('relevance_score', 0.0)
                        }
                    ]
                    parent_docs.append(parent_doc)
                    seen_parents.add(parent_id)
        
        return parent_docs
    
    def _get_parent_id(self, child_doc: Document) -> Optional[str]:
        """Get parent document ID from child document metadata."""
        source = child_doc.metadata.get('source', '')
        if source:
            return source
        return None


def create_parent_documents(child_documents: List[Document]) -> Dict[str, Document]:
    """Create parent documents from child documents."""
    parent_docs = {}
    
    # Group child documents by source
    source_groups = {}
    for doc in child_documents:
        source = doc.metadata.get('source', 'unknown')
        if source not in source_groups:
            source_groups[source] = []
        source_groups[source].append(doc)
    
    # Create parent documents
    for source, children in source_groups.items():
        # Sort children by chunk index
        children.sort(key=lambda x: x.metadata.get('chunk_index', 0))
        
        # Combine content
        combined_content = "\n\n".join([child.page_content for child in children])
        
        # Create parent document
        parent_doc = Document(
            page_content=combined_content,
            metadata={
                'source': source,
                'document_type': 'parent',
                'total_chunks': len(children),
                'file_type': children[0].metadata.get('file_type', ''),
                'word_count': len(combined_content.split()),
                'chunk_indices': [child.metadata.get('chunk_index', 0) for child in children]
            }
        )
        
        parent_docs[source] = parent_doc
    
    return parent_docs


def create_parent_document_retriever(
    child_retriever: BaseRetriever,
    child_documents: List[Document]
) -> ParentDocumentRetriever:
    """Create a parent document retriever."""
    parent_docs = create_parent_documents(child_documents)
    return ParentDocumentRetriever(
        child_retriever=child_retriever, 
        parent_documents=parent_docs
    )
