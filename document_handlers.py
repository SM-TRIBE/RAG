"""
Document processing and loading handlers.
"""

import tempfile
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
)
from config import SUPPORTED_FILE_TYPES


def get_document_loader(file_path, file_extension):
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


def process_uploaded_files(uploaded_files, chunk_size, chunk_overlap):
    """Process uploaded files and return document chunks."""
    all_splits = []
    
    for source_doc in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(source_doc.name)[1]) as tmp_file:
            tmp_file.write(source_doc.read())
            temp_file_path = tmp_file.name
        
        loader = get_document_loader(temp_file_path, os.path.splitext(source_doc.name)[1])
        if loader:
            docs = loader.load()
            
            # Add metadata to documents
            for doc in docs:
                doc.metadata.update({
                    "source": source_doc.name,
                    "file_type": os.path.splitext(source_doc.name)[1],
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap
                })
            
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size, 
                chunk_overlap=chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", " ", ""]
            )
            splits = text_splitter.split_documents(docs)
            
            # Add chunk index to metadata
            for i, split in enumerate(splits):
                split.metadata["chunk_index"] = i
                split.metadata["total_chunks"] = len(splits)
            
            all_splits.extend(splits)
        
        # Clean up temporary file
        os.remove(temp_file_path)
    
    return all_splits


def format_chat_history_for_download(messages):
    """Formats chat history from LangChain message objects to a string for download."""
    formatted_lines = []
    for msg in messages:
        msg_role = "User" if msg.type == "human" else "Assistant"
        formatted_lines.append(f"{msg_role}: {msg.content}")
    return "\n\n".join(formatted_lines)
