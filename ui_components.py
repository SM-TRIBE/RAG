"""
UI components for the Streamlit interface.
"""

import streamlit as st
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from config import (
    SUPPORTED_FILE_TYPES, 
    DEFAULT_CHUNK_SIZE, 
    DEFAULT_CHUNK_OVERLAP,
    MIN_CHUNK_SIZE,
    MAX_CHUNK_SIZE,
    MIN_CHUNK_OVERLAP,
    MAX_CHUNK_OVERLAP
)


def inject_dark_mode_css():
    """Inject CSS for dark mode compatibility."""
    st.markdown("""
    <style>
    :root {
        /* Light mode defaults */
        --background-color: #e8f5e8;
        --text-color: #2e7d32;
        --welcome-bg-1: #f5f7fa;
        --welcome-bg-2: #c3cfe2;
        --welcome-title-color: #667eea;
        --welcome-text-color: #666;
        --file-bg-color: white;
        --file-name-color: #2e7d32;
        --file-info-color: #666;
        --source-bg-1: #f8f9fa;
        --source-bg-2: #e9ecef;
        --content-bg-color: #f8f9fa;
        --content-border-color: #dee2e6;
        --content-text-color: inherit;
        --processed-file-bg: #f8f9fa;
    }
    
    /* Dark mode overrides */
    @media (prefers-color-scheme: dark) {
        :root {
            --background-color: #2d3748;
            --text-color: #e2e8f0;
            --welcome-bg-1: #2d3748;
            --welcome-bg-2: #4a5568;
            --welcome-title-color: #90cdf4;
            --welcome-text-color: #e2e8f0;
            --file-bg-color: #2d3748;
            --file-name-color: #68d391;
            --file-info-color: #a0aec0;
            --source-bg-1: #2d3748;
            --source-bg-2: #4a5568;
            --content-bg-color: #2d3748;
            --content-border-color: #4a5568;
            --content-text-color: #e2e8f0;
            --processed-file-bg: #2d3748;
        }
    }
    
    /* Streamlit dark mode detection */
    .stApp[data-theme="dark"] {
        --background-color: #2d3748 !important;
        --text-color: #e2e8f0 !important;
        --welcome-bg-1: #2d3748 !important;
        --welcome-bg-2: #4a5568 !important;
        --welcome-title-color: #90cdf4 !important;
        --welcome-text-color: #e2e8f0 !important;
        --file-bg-color: #2d3748 !important;
        --file-name-color: #68d391 !important;
        --file-info-color: #a0aec0 !important;
        --source-bg-1: #2d3748 !important;
        --source-bg-2: #4a5568 !important;
        --content-bg-color: #2d3748 !important;
        --content-border-color: #4a5568 !important;
        --content-text-color: #e2e8f0 !important;
        --processed-file-bg: #2d3748 !important;
    }
    
    /* Ensure chat messages persist */
    .stChatMessage {
        margin-bottom: 1rem;
    }
    
    /* Fix chat container visibility */
    .chat-container {
        min-height: 400px;
    }
    </style>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render the enhanced sidebar with configuration options."""
    # Inject dark mode CSS
    inject_dark_mode_css()
    
    with st.sidebar:
        # Enhanced sidebar header with dark mode support
        st.markdown("""
        <div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 1rem;">
            <h2 style="color: white; margin: 0;">⚙️ Configuration</h2>
            <p style="color: rgba(255,255,255,0.9); margin: 0.5rem 0 0 0;">Customize your AI experience</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Model selection section
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.subheader("🤖 AI Model Selection")
        
        # Model selection - check available models
        model_options = []  # Start with empty list
        
        try:
            # from langchain_google_genai import ChatGoogleGenerativeAI  # Removed unused import
            model_options.append("Gemini")
        except ImportError:
            pass
        
        # Add Cerebras models
        try:
            # from cerebras_handler import CerebrasLLM  # Removed unused import
            cerebras_models = [
                "Cerebras Llama-3.3 70B",
                "Cerebras Llama-3.1 8B", 
                "Cerebras Llama-3.1 70B",
                "Cerebras Qwen-2.5 72B",
                "Cerebras Qwen-2.5 32B"
            ]
            model_options.extend(cerebras_models)
        except ImportError:
            pass
        
        model_options.append("Local (phi3-mini)")
        
        model_choice = st.selectbox("Select AI Model", model_options, help="Choose the AI model for document analysis")
        
        # Enhanced model status display
        if model_choice == "Gemini":
            st.markdown("""
            <div style="background: linear-gradient(135deg, #4285f4 0%, #34a853 100%); padding: 0.8rem; border-radius: 8px; margin: 0.5rem 0;">
                <p style="color: white; margin: 0; font-weight: 600;">🔵 Google Gemini Active</p>
                <p style="color: rgba(255,255,255,0.9); margin: 0.3rem 0 0 0; font-size: 0.9rem;">Fast and efficient processing</p>
            </div>
            """, unsafe_allow_html=True)
        elif model_choice.startswith("Cerebras"):
            st.markdown("""
            <div style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%); padding: 0.8rem; border-radius: 8px; margin: 0.5rem 0;">
                <p style="color: white; margin: 0; font-weight: 600;">🚀 Cerebras Cloud Active</p>
                <p style="color: rgba(255,255,255,0.9); margin: 0.3rem 0 0 0; font-size: 0.9rem;">Optimized for maximum efficiency</p>
            </div>
            """, unsafe_allow_html=True)
            # Show model details
            if "3.3 70B" in model_choice:
                st.info("📊 **Meta Llama 3.3 70B** - 65K context window")
            elif "3.1 8B" in model_choice:
                st.info("📊 **Meta Llama 3.1 8B** - 8K context window")
            elif "3.1 70B" in model_choice:
                st.info("📊 **Meta Llama 3.1 70B** - 65K context window")
            elif "2.5 72B" in model_choice:
                st.info("📊 **Qwen 2.5 72B** - 65K context window")
            elif "2.5 32B" in model_choice:
                st.info("📊 **Qwen 2.5 32B** - 65K context window")
        else:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%); padding: 0.8rem; border-radius: 8px; margin: 0.5rem 0;">
                <p style="color: white; margin: 0; font-weight: 600;">💻 Local Ollama Active</p>
                <p style="color: rgba(255,255,255,0.9); margin: 0.3rem 0 0 0; font-size: 0.9rem;">Private and secure processing</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Enhanced features section
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.subheader("🚀 Advanced Features")
        
        # Feature cards with dark mode support
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div style="background: var(--background-color, #e8f5e8); padding: 0.8rem; border-radius: 8px; margin: 0.3rem 0; border-left: 4px solid #4caf50;">
                <p style="margin: 0; font-weight: 600; color: var(--text-color, #2e7d32);">🔍 Hybrid Search</p>
                <p style="margin: 0.3rem 0 0 0; font-size: 0.8rem; color: #4caf50;">Semantic + Keyword</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div style="background: var(--background-color, #e3f2fd); padding: 0.8rem; border-radius: 8px; margin: 0.3rem 0; border-left: 4px solid #2196f3;">
                <p style="margin: 0; font-weight: 600; color: var(--text-color, #1565c0);">📊 Smart Chunking</p>
                <p style="margin: 0.3rem 0 0 0; font-size: 0.8rem; color: #2196f3;">With Metadata</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div style="background: var(--background-color, #fff3e0); padding: 0.8rem; border-radius: 8px; margin: 0.3rem 0; border-left: 4px solid #ff9800;">
                <p style="margin: 0; font-weight: 600; color: var(--text-color, #e65100);">🎯 Reranking</p>
                <p style="margin: 0.3rem 0 0 0; font-size: 0.8rem; color: #ff9800;">Smart Results</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div style="background: var(--background-color, #fce4ec); padding: 0.8rem; border-radius: 8px; margin: 0.3rem 0; border-left: 4px solid #e91e63;">
                <p style="margin: 0; font-weight: 600; color: var(--text-color, #ad1457);">📚 Parent Docs</p>
                <p style="margin: 0.3rem 0 0 0; font-size: 0.8rem; color: #e91e63;">Context Aware</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Document upload section
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.subheader("📄 Document Upload")
        
        uploaded_files = st.file_uploader(
            "Choose files to upload", 
            type=SUPPORTED_FILE_TYPES, 
            accept_multiple_files=True,
            help="Upload documents to create a searchable knowledge base"
        )
        
        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} file(s) selected")
            for file in uploaded_files:
                st.write(f"📄 {file.name}")
        
        # Enhanced indexing settings
        with st.expander("⚙️ Advanced Indexing Settings", expanded=False):
            st.markdown("**Chunk Configuration**")
            chunk_size = st.slider(
                "Chunk Size", 
                MIN_CHUNK_SIZE, 
                MAX_CHUNK_SIZE, 
                DEFAULT_CHUNK_SIZE, 
                100,
                help="Size of text chunks for processing"
            )
            chunk_overlap = st.slider(
                "Chunk Overlap", 
                MIN_CHUNK_OVERLAP, 
                MAX_CHUNK_OVERLAP, 
                DEFAULT_CHUNK_OVERLAP, 
                50,
                help="Overlap between chunks for better context"
            )
            
            # Show current settings
            st.info(f"📊 **Current Settings:** {chunk_size} chars per chunk, {chunk_overlap} chars overlap")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Quick actions section
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.subheader("⚡ Quick Actions")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Chat", help="Clear conversation history"):
                StreamlitChatMessageHistory(key="messages").clear()
                st.rerun()
        
        with col2:
            if st.button("🗄️ Clear DB", help="Clear document database"):
                from vector_store import clear_vector_store
                if clear_vector_store():
                    st.success("✅ Database cleared!")
                    st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Document access test
        if st.button("🔍 Test Document Access"):
            from direct_document_rag import test_document_access
            from llm_handlers import get_llm
            with st.spinner("Testing direct document access..."):
                llm = get_llm(model_choice)
                if llm:
                    result = test_document_access(llm)
                    if result["success"]:
                        if result["has_documents"]:
                            st.success("✅ AI has direct access to uploaded documents!")
                            st.info(f"📊 {result['document_count']} document chunks available")
                            st.write("📁 **Available Files:**")
                            for source in result["sources"]:
                                st.write(f"• {source}")
                            st.write("🧪 **Test Response:**")
                            st.write(result["test_response"])
                        else:
                            st.warning("⚠️ No documents uploaded yet")
                            st.info("Upload and index documents to enable AI access")
                    else:
                        st.error(f"❌ Document access test failed: {result['error']}")
                else:
                    st.error("❌ Could not initialize LLM for testing")
    
    return model_choice, uploaded_files, chunk_size, chunk_overlap


def render_chat_interface(conversational_rag_chain, msgs):
    """Render the enhanced chat interface with better styling and performance."""
    
    # Inject dark mode CSS
    inject_dark_mode_css()
    
    # Enhanced chat container
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    # Chat header with status
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.subheader("💬 Chat with Your Documents")
    with col2:
        # Check if using Cerebras system
        is_cerebras = hasattr(conversational_rag_chain, 'llm') and hasattr(conversational_rag_chain.llm, 'model_name') and 'cerebras' in str(conversational_rag_chain.llm.model_name).lower()
        if is_cerebras:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%); padding: 0.5rem; border-radius: 20px; text-align: center;">
                <p style="color: white; margin: 0; font-size: 0.8rem; font-weight: 600;">🚀 OPTIMIZED</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 0.5rem; border-radius: 20px; text-align: center;">
                <p style="color: white; margin: 0; font-size: 0.8rem; font-weight: 600;">⚡ STANDARD</p>
            </div>
            """, unsafe_allow_html=True)
    with col3:
        st.metric("Messages", len(msgs.messages))
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Enhanced chat messages display
    if msgs.messages:
        st.markdown("### 💭 Conversation History")
        
        # Add conversation stats
        user_messages = len([m for m in msgs.messages if m.type == "human"])
        ai_messages = len([m for m in msgs.messages if m.type == "ai"])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("👤 Your Messages", user_messages)
        with col2:
            st.metric("🤖 AI Responses", ai_messages)
        with col3:
            st.metric("💬 Total", len(msgs.messages))
        
        # Display messages with enhanced styling
        for message in msgs.messages:
            role = "user" if message.type == "human" else "assistant"
            with st.chat_message(role):
                if role == "user":
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%); padding: 1rem; border-radius: 15px; border-left: 4px solid #2196f3;">
                        <p style="margin: 0; font-weight: 600; color: #1565c0;">👤 You asked:</p>
                        <p style="margin: 0.5rem 0 0 0; color: #1976d2;">{message.content}</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #f3e5f5 0%, #e1bee7 100%); padding: 1rem; border-radius: 15px; border-left: 4px solid #9c27b0;">
                        <p style="margin: 0; font-weight: 600; color: #7b1fa2;">🤖 AI Response:</p>
                        <div style="margin: 0.5rem 0 0 0; color: #8e24aa;">{message.content}</div>
                    </div>
                    """, unsafe_allow_html=True)
    else:
        # Enhanced welcome message with dark mode support
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); padding: 3rem; border-radius: 15px; text-align: center; margin: 2rem 0; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
            <div style="font-size: 4rem; margin-bottom: 1rem;">🤖</div>
            <h3 style="color: #667eea; margin: 0 0 1rem 0; font-size: 1.8rem;">Welcome to AI Document Assistant</h3>
            <p style="color: #666; margin: 0 0 2rem 0; font-size: 1.1rem;">Ask questions about your uploaded documents and get intelligent answers!</p>
        </div>
        """, unsafe_allow_html=True)

    # Quick action buttons - only show when no messages exist
    if not msgs.messages:
        st.markdown("**💡 Quick Questions:**")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("💬 What documents do you have?", use_container_width=True, help="Ask about available documents"):
                st.session_state.quick_question = "What documents do you have?"
        
        with col2:
            if st.button("📊 Summarize the data", use_container_width=True, help="Get a summary of the data"):
                st.session_state.quick_question = "Summarize the data"
        
        with col3:
            if st.button("🔍 Find specific information", use_container_width=True, help="Search for specific information"):
                st.session_state.quick_question = "Find specific information"
    
    # Handle quick questions first
    if hasattr(st.session_state, 'quick_question'):
        prompt = st.session_state.quick_question
        del st.session_state.quick_question
    else:
        prompt = None
    
    if prompt:
        # Add user message to chat history
        msgs.add_user_message(prompt)
        st.chat_message("user").markdown(f"**You:** {prompt}")
        
        with st.chat_message("assistant"):
            # Enhanced processing indicators
            if is_cerebras:
                with st.spinner("🚀 Optimized Cerebras Processing: Fast document retrieval and response generation..."):
                    # Show optimized processing indicators
                    progress_col1, progress_col2, progress_col3 = st.columns(3)
                    with progress_col1:
                        st.markdown("""
                        <div style="background: #e8f5e8; padding: 0.8rem; border-radius: 8px; text-align: center; border-left: 4px solid #4caf50;">
                            <p style="margin: 0; font-weight: 600; color: #2e7d32;">⚡ Fast Retrieval</p>
                        </div>
                        """, unsafe_allow_html=True)
                    with progress_col2:
                        st.markdown("""
                        <div style="background: #e3f2fd; padding: 0.8rem; border-radius: 8px; text-align: center; border-left: 4px solid #2196f3;">
                            <p style="margin: 0; font-weight: 600; color: #1565c0;">🎯 Smart Analysis</p>
                        </div>
                        """, unsafe_allow_html=True)
                    with progress_col3:
                        st.markdown("""
                        <div style="background: #fff3e0; padding: 0.8rem; border-radius: 8px; text-align: center; border-left: 4px solid #ff9800;">
                            <p style="margin: 0; font-weight: 600; color: #e65100;">📝 Response</p>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                with st.spinner("🔍 Searching documents and generating response..."):
                    pass
            
            try:
                # For Cerebras models, use the optimized direct response method
                if is_cerebras and hasattr(conversational_rag_chain, 'get_optimized_response'):
                    response = conversational_rag_chain.get_optimized_response(prompt, "any_string")
                    # Convert to standard format for consistency
                    if isinstance(response, dict) and 'answer' in response:
                        response = {
                            "answer": response['answer'],
                            "context": response.get('source_documents', [])
                        }
                else:
                    response = conversational_rag_chain.invoke(
                        {"input": prompt},
                        config={"configurable": {"session_id": "any_string"}}
                    )
                
                # Add AI response to chat history
                msgs.add_ai_message(response["answer"])
                
                # Enhanced response display
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #f3e5f5 0%, #e1bee7 100%); padding: 1.5rem; border-radius: 15px; border-left: 4px solid #9c27b0; margin: 1rem 0; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                    <p style="margin: 0 0 1rem 0; font-weight: 600; color: #7b1fa2; font-size: 1.1rem;">🤖 AI Response:</p>
                    <div style="color: #8e24aa; line-height: 1.6;">{response["answer"]}</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Enhanced source display
                if response.get("context"):
                    with st.expander("📚 Document Sources & Analysis", expanded=False):
                        # Header with model-specific styling
                        if is_cerebras:
                            st.markdown("""
                            <div style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
                                <h4 style="color: white; margin: 0; text-align: center;">⚡ Optimized Cerebras Document Retrieval</h4>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
                                <h4 style="color: white; margin: 0; text-align: center;">🔍 Document Analysis Results</h4>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Source documents with enhanced styling and dark mode support
                        for i, doc in enumerate(response["context"]):
                            source_name = doc.metadata.get('source', 'Unknown')
                            st.markdown(f"""
                            <div style="background: linear-gradient(135deg, var(--source-bg-1, #f8f9fa) 0%, var(--source-bg-2, #e9ecef) 100%); padding: 1.5rem; border-radius: 10px; margin: 1rem 0; border-left: 4px solid #667eea; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                                <h5 style="color: #667eea; margin: 0 0 1rem 0;">📄 Source {i+1}: {source_name.split('/')[-1] if '/' in source_name else source_name}</h5>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Enhanced metadata display
                            if doc.metadata:
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    if 'relevance_score' in doc.metadata:
                                        st.metric("🎯 Relevance", f"{doc.metadata['relevance_score']:.2f}")
                                with col2:
                                    if 'content_length' in doc.metadata:
                                        st.metric("📏 Length", f"{doc.metadata['content_length']} chars")
                                with col3:
                                    if 'key_phrases' in doc.metadata:
                                        st.metric("🔑 Key Terms", len(doc.metadata['key_phrases']))
                                
                                if 'key_phrases' in doc.metadata and doc.metadata['key_phrases']:
                                    st.markdown("**🔑 Key Phrases:**")
                                    phrases = ', '.join(doc.metadata['key_phrases'][:5])
                                    st.markdown(f"""
                                    <div style="background: #e3f2fd; padding: 0.8rem; border-radius: 8px; border-left: 3px solid #2196f3;">
                                        <span style="color: #1565c0;">{phrases}</span>
                                    </div>
                                    """, unsafe_allow_html=True)
                            
                            # Content preview with better styling and dark mode support
                            st.markdown("**📖 Content Preview:**")
                            st.markdown(f"""
                            <div style="background: var(--content-bg-color, #f8f9fa); padding: 1rem; border-radius: 8px; border: 1px solid var(--content-border-color, #dee2e6); font-family: 'Courier New', monospace; font-size: 0.9rem; line-height: 1.4; color: var(--content-text-color, inherit);">
                                {doc.page_content[:400]}...
                            </div>
                            """, unsafe_allow_html=True)
                            
                            if i < len(response["context"]) - 1:
                                st.markdown("---")
                        
                        # Enhanced analysis summary
                        if is_cerebras:
                            st.markdown("""
                            <div style="background: linear-gradient(135deg, #e8f5e8 0%, #c8e6c9 100%); padding: 1.5rem; border-radius: 10px; margin-top: 1rem; border-left: 4px solid #4caf50;">
                                <h5 style="color: #2e7d32; margin: 0 0 1rem 0;">✅ Optimized Cerebras Analysis Complete</h5>
                                <ul style="color: #2e7d32; margin: 0; padding-left: 1.5rem;">
                                    <li>Documents retrieved with optimized search algorithm</li>
                                    <li>Response generated using efficient Cerebras processing</li>
                                    <li>Results optimized for accuracy and completeness</li>
                                    <li>Reduced token usage for faster responses</li>
                                </ul>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div style="background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%); padding: 1.5rem; border-radius: 10px; margin-top: 1rem; border-left: 4px solid #2196f3;">
                                <h5 style="color: #1565c0; margin: 0 0 1rem 0;">✅ Document Analysis Complete</h5>
                                <ul style="color: #1565c0; margin: 0; padding-left: 1.5rem;">
                                    <li>Documents analyzed with advanced relevance scoring</li>
                                    <li>Context synthesized using hybrid search</li>
                                    <li>Response generated with comprehensive analysis</li>
                                </ul>
                            </div>
                            """, unsafe_allow_html=True)
                                
            except Exception as e:  # pylint: disable=broad-except
                st.error(f"Error: {str(e)}")
                st.info("Try rephrasing your question or check if documents are indexed.")
    
    # Always show chat input at the bottom - this ensures it persists
    if not prompt:
        chat_input = st.chat_input("💬 Ask a question about your documents...")
        if chat_input:
            # Add the new message to session state for next iteration
            st.session_state.new_chat_input = chat_input
            st.rerun()
    
    # Handle new chat input from session state
    if hasattr(st.session_state, 'new_chat_input'):
        new_prompt = st.session_state.new_chat_input
        del st.session_state.new_chat_input
        
        # Process the new message
        msgs.add_user_message(new_prompt)
        st.chat_message("user").markdown(f"**You:** {new_prompt}")
        
        with st.chat_message("assistant"):
            # Enhanced processing indicators
            if is_cerebras:
                with st.spinner("🚀 Optimized Cerebras Processing: Fast document retrieval and response generation..."):
                    pass
            else:
                with st.spinner("🔍 Searching documents and generating response..."):
                    pass
            
            try:
                # For Cerebras models, use the optimized direct response method
                if is_cerebras and hasattr(conversational_rag_chain, 'get_optimized_response'):
                    response = conversational_rag_chain.get_optimized_response(new_prompt, "any_string")
                    # Convert to standard format for consistency
                    if isinstance(response, dict) and 'answer' in response:
                        response = {
                            "answer": response['answer'],
                            "context": response.get('source_documents', [])
                        }
                else:
                    response = conversational_rag_chain.invoke(
                        {"input": new_prompt},
                        config={"configurable": {"session_id": "any_string"}}
                    )
                
                # Add AI response to chat history
                msgs.add_ai_message(response["answer"])
                
                # Enhanced response display
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #f3e5f5 0%, #e1bee7 100%); padding: 1.5rem; border-radius: 15px; border-left: 4px solid #9c27b0; margin: 1rem 0; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
                    <p style="margin: 0 0 1rem 0; font-weight: 600; color: #7b1fa2; font-size: 1.1rem;">🤖 AI Response:</p>
                    <div style="color: #8e24aa; line-height: 1.6;">{response["answer"]}</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Enhanced source display
                if response.get("context"):
                    with st.expander("📚 Document Sources & Analysis", expanded=False):
                        # Header with model-specific styling
                        if is_cerebras:
                            st.markdown("""
                            <div style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
                                <h4 style="color: white; margin: 0; text-align: center;">⚡ Optimized Cerebras Document Retrieval</h4>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
                                <h4 style="color: white; margin: 0; text-align: center;">🔍 Document Analysis Results</h4>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        # Source documents with enhanced styling and dark mode support
                        for i, doc in enumerate(response["context"]):
                            source_name = doc.metadata.get('source', 'Unknown')
                            st.markdown(f"""
                            <div style="background: linear-gradient(135deg, var(--source-bg-1, #f8f9fa) 0%, var(--source-bg-2, #e9ecef) 100%); padding: 1.5rem; border-radius: 10px; margin: 1rem 0; border-left: 4px solid #667eea; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                                <h5 style="color: #667eea; margin: 0 0 1rem 0;">📄 Source {i+1}: {source_name.split('/')[-1] if '/' in source_name else source_name}</h5>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Enhanced metadata display
                            if doc.metadata:
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    if 'relevance_score' in doc.metadata:
                                        st.metric("🎯 Relevance", f"{doc.metadata['relevance_score']:.2f}")
                                with col2:
                                    if 'content_length' in doc.metadata:
                                        st.metric("📏 Length", f"{doc.metadata['content_length']} chars")
                                with col3:
                                    if 'key_phrases' in doc.metadata:
                                        st.metric("🔑 Key Terms", len(doc.metadata['key_phrases']))
                                
                                if 'key_phrases' in doc.metadata and doc.metadata['key_phrases']:
                                    st.markdown("**🔑 Key Phrases:**")
                                    phrases = ', '.join(doc.metadata['key_phrases'][:5])
                                    st.markdown(f"""
                                    <div style="background: #e3f2fd; padding: 0.8rem; border-radius: 8px; border-left: 3px solid #2196f3;">
                                        <span style="color: #1565c0;">{phrases}</span>
                                    </div>
                                    """, unsafe_allow_html=True)
                            
                            # Content preview with better styling and dark mode support
                            st.markdown("**📖 Content Preview:**")
                            st.markdown(f"""
                            <div style="background: var(--content-bg-color, #f8f9fa); padding: 1rem; border-radius: 8px; border: 1px solid var(--content-border-color, #dee2e6); font-family: 'Courier New', monospace; font-size: 0.9rem; line-height: 1.4; color: var(--content-text-color, inherit);">
                                {doc.page_content[:400]}...
                            </div>
                            """, unsafe_allow_html=True)
                            
                            if i < len(response["context"]) - 1:
                                st.markdown("---")
                        
                        # Enhanced analysis summary
                        if is_cerebras:
                            st.markdown("""
                            <div style="background: linear-gradient(135deg, #e8f5e8 0%, #c8e6c9 100%); padding: 1.5rem; border-radius: 10px; margin-top: 1rem; border-left: 4px solid #4caf50;">
                                <h5 style="color: #2e7d32; margin: 0 0 1rem 0;">✅ Optimized Cerebras Analysis Complete</h5>
                                <ul style="color: #2e7d32; margin: 0; padding-left: 1.5rem;">
                                    <li>Documents retrieved with optimized search algorithm</li>
                                    <li>Response generated using efficient Cerebras processing</li>
                                    <li>Results optimized for accuracy and completeness</li>
                                    <li>Reduced token usage for faster responses</li>
                                </ul>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div style="background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%); padding: 1.5rem; border-radius: 10px; margin-top: 1rem; border-left: 4px solid #2196f3;">
                                <h5 style="color: #1565c0; margin: 0 0 1rem 0;">✅ Document Analysis Complete</h5>
                                <ul style="color: #1565c0; margin: 0; padding-left: 1.5rem;">
                                    <li>Documents analyzed with advanced relevance scoring</li>
                                    <li>Context synthesized using hybrid search</li>
                                    <li>Response generated with comprehensive analysis</li>
                                </ul>
                            </div>
                            """, unsafe_allow_html=True)
                                
            except Exception as e:  # pylint: disable=broad-except
                st.error(f"Error: {str(e)}")
                st.info("Try rephrasing your question or check if documents are indexed.")


def render_document_indexing(uploaded_files, chunk_size, chunk_overlap):
    """Render enhanced document indexing interface."""
    if uploaded_files:
        # Enhanced indexing section
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); padding: 1.5rem; border-radius: 10px; margin: 1rem 0; border-left: 4px solid #667eea;">
            <h3 style="color: #667eea; margin: 0 0 1rem 0;">📚 Document Indexing</h3>
            <p style="color: #666; margin: 0;">Ready to process your documents with advanced AI analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        # File preview with dark mode support
        st.markdown("**📄 Files Ready for Processing:**")
        for file in uploaded_files:
            file_size = len(file.getvalue()) / 1024  # KB
            st.markdown(f"""
            <div style="background: var(--file-bg-color, white); padding: 0.8rem; border-radius: 8px; margin: 0.5rem 0; border-left: 4px solid #4caf50; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                <p style="margin: 0; font-weight: 600; color: var(--file-name-color, #2e7d32);">📄 {file.name}</p>
                <p style="margin: 0.3rem 0 0 0; font-size: 0.9rem; color: var(--file-info-color, #666);">Size: {file_size:.1f} KB | Type: {file.type}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Enhanced indexing button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 Start AI Document Processing", type="primary", use_container_width=True):
                from in_memory_document_processor import process_documents_in_memory, get_memory_stats
                
                # Enhanced progress display
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                with st.spinner("🤖 AI is processing your documents with BERT embeddings..."):
                    status_text.text("📖 Reading and analyzing documents...")
                    progress_bar.progress(25)
                    
                    result = process_documents_in_memory(uploaded_files, chunk_size, chunk_overlap)
                    progress_bar.progress(75)
                    
                    status_text.text("💾 Storing in AI memory...")
                    progress_bar.progress(100)
                    
                    # Enhanced success display
                    st.markdown("""
                    <div style="background: linear-gradient(135deg, #e8f5e8 0%, #c8e6c9 100%); padding: 1.5rem; border-radius: 10px; margin: 1rem 0; border-left: 4px solid #4caf50;">
                        <h4 style="color: #2e7d32; margin: 0 0 1rem 0;">✅ Documents Successfully Processed!</h4>
                        <p style="color: #2e7d32; margin: 0;">Your documents are now ready for AI analysis</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Enhanced memory stats
                    stats = get_memory_stats()
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("📊 Total Chunks", stats['total_chunks'])
                    with col2:
                        st.metric("📁 Source Files", stats['total_sources'])
                    with col3:
                        st.metric("🧠 Memory Type", "BERT Processed")
                    
                    # Enhanced sources display with dark mode support
                    if stats['sources']:
                        st.markdown("**📁 Processed Files:**")
                        for source in stats['sources']:
                            st.markdown(f"""
                            <div style="background: var(--processed-file-bg, #f8f9fa); padding: 0.5rem; border-radius: 5px; margin: 0.3rem 0; border-left: 3px solid #667eea;">
                                <span style="color: #667eea; font-weight: 600;">📄 {source}</span>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    st.cache_resource.clear()
                    st.rerun()
    else:
        # No files uploaded message
        st.markdown("""
        <div style="background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%); padding: 2rem; border-radius: 10px; text-align: center; margin: 2rem 0; border-left: 4px solid #ff9800;">
            <h3 style="color: #e65100; margin: 0 0 1rem 0;">📤 Upload Documents to Get Started</h3>
            <p style="color: #e65100; margin: 0;">Use the sidebar to upload your documents and start chatting with AI!</p>
        </div>
        """, unsafe_allow_html=True)