"""
LLM (Large Language Model) handlers for the RAG system.
"""

import streamlit as st
from langchain_ollama import OllamaLLM
from config import MODEL_CONFIGS

# Conditional import for Google Generative AI
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    GOOGLE_AI_AVAILABLE = True
except ImportError:
    GOOGLE_AI_AVAILABLE = False

# Import Cerebras handler
try:
    from cerebras_handler import CerebrasLLM
    CEREBRAS_AVAILABLE = True
except ImportError:
    CEREBRAS_AVAILABLE = False


def get_llm(model_choice):
    """Get the appropriate LLM based on user choice."""
    if model_choice == "Gemini":
        if not GOOGLE_AI_AVAILABLE:
            st.error("Google Generative AI is not available. Please use Cerebras or Local (phi3-mini) instead.")
            return None
            
        config = MODEL_CONFIGS["gemini"]
        if not config["api_key"]:
            st.error("Please provide your Google AI API key in the .env file.")
            return None
        else:
            return ChatGoogleGenerativeAI(
                model=config["model"], 
                google_api_key=config["api_key"], 
                temperature=config["temperature"]
            )
    elif model_choice.startswith("Cerebras"):
        if not CEREBRAS_AVAILABLE:
            st.error("Cerebras handler is not available.")
            return None
        
        # Map display names to config keys
        cerebras_model_map = {
            "Cerebras Llama-3.3 70B": "cerebras-llama-3.3-70b",
            "Cerebras Llama-3.1 8B": "cerebras-llama-3.1-8b", 
            "Cerebras Llama-3.1 70B": "cerebras-llama-3.1-70b",
            "Cerebras Qwen-2.5 72B": "cerebras-qwen-2.5-72b",
            "Cerebras Qwen-2.5 32B": "cerebras-qwen-2.5-32b"
        }
        
        config_key = cerebras_model_map.get(model_choice)
        if not config_key:
            st.error(f"Unknown Cerebras model: {model_choice}")
            return None
            
        config = MODEL_CONFIGS[config_key]
        if not config["api_key"]:
            st.error("Cerebras API key is not configured.")
            return None
        
        # Try to create Cerebras model using Hugging Face Inference API
        try:
            cerebras_llm = CerebrasLLM(
                model=config["model"],
                api_key=config["api_key"],
                temperature=config["temperature"],
                top_p=config["top_p"],
                max_completion_tokens=config["max_completion_tokens"]
            )
            
            # Test the connection
            try:
                # Quick test to see if API is accessible
                test_response = cerebras_llm.invoke([{"role": "user", "content": "test"}])
                return cerebras_llm
            except Exception as api_error:
                # API is not accessible, show warning and use fallback
                st.warning(f"⚠️ Cerebras API is currently not accessible. Using fallback model.")
                st.info("💡 The Cerebras API is being blocked. Using Gemini as fallback.")
                
                # Use Gemini as fallback
                try:
                    fallback_config = MODEL_CONFIGS["gemini"]
                    if fallback_config["api_key"]:
                        return ChatGoogleGenerativeAI(
                            model=fallback_config["model"], 
                            google_api_key=fallback_config["api_key"], 
                            temperature=config["temperature"]
                        )
                    else:
                        # Use local model as last resort
                        local_config = MODEL_CONFIGS["phi3-mini"]
                        return OllamaLLM(
                            model=local_config["model"], 
                            temperature=config["temperature"]
                        )
                except Exception as fallback_error:
                    st.error(f"Fallback failed: {str(fallback_error)}")
                    return None
                    
        except Exception as e:
            st.error(f"Error initializing Cerebras model: {str(e)}")
            return None
    else:  # Local (phi3-mini)
        config = MODEL_CONFIGS["phi3-mini"]
        return OllamaLLM(
            model=config["model"], 
            temperature=config["temperature"]
        )


def get_rag_prompt():
    """Get the focused RAG system prompt."""
    return """You are a precise document analysis assistant. Your task is to read the provided documents and answer the user's question based ONLY on the document content.

## Your Instructions:
1. **Read the documents carefully** - Extract only the information that directly relates to the user's question
2. **Answer precisely** - Provide a comprehensive yet brief answer that directly addresses what the user asked
3. **Stay focused** - Include nothing more or less than what the question requires
4. **Use document content** - Base your answer entirely on the provided documents
5. **Be direct** - Give a clear, straightforward response without unnecessary elaboration

## Response Format:
- **Direct Answer**: Start with a direct response to the question
- **Supporting Details**: Include only the relevant facts from the documents
- **No Extra Information**: Do not add information not found in the documents
- **No Speculation**: Do not make assumptions beyond what's stated in the documents

## Document Context:
{context}

## User Question:
{input}

## Your Response:
Based on the documents above, provide a direct, comprehensive yet brief answer to the user's question. Include only the information that directly answers their question."""


def get_contextualize_prompt():
    """Get the contextualize question prompt."""
    return """You are a question reformulation expert. Your task is to create a clear, focused question for document retrieval.

Instructions:
1. **Extract the core question** - Identify what the user actually wants to know
2. **Remove conversational elements** - Focus on the essential information need
3. **Maintain specificity** - Keep important details, terms, and context
4. **Make it searchable** - Ensure the question will find relevant document content
5. **Keep it concise** - Remove unnecessary words while preserving meaning

Guidelines:
- If the question is already clear and focused, return it as-is
- If it references previous conversation, incorporate that context
- Focus on the main information need, not side details
- Preserve key terms, names, and specific details
- Do NOT answer the question, only reformulate it

Chat History: {chat_history}
Current Question: {input}

Reformulated Question:"""