"""
Cerebras LLM handler for the RAG system using the official Cerebras Cloud SDK.
"""

import os
from typing import Any, Dict, List, Optional
from cerebras.cloud.sdk import Cerebras
from langchain_core.language_models.base import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain_core.outputs import LLMResult, Generation
from langchain_core.callbacks import CallbackManagerForLLMRun


def create_cerebras_llm(
    api_key: Optional[str] = None,
    model: str = "llama-3.3-70b",
    temperature: float = 0.7,
    top_p: float = 0.8,
    max_completion_tokens: int = 20000,
    **kwargs: Any,
) -> Cerebras:
    """Create a Cerebras LLM instance using the official Cerebras Cloud SDK."""
    # Get API key from environment if not provided
    if api_key is None:
        api_key = os.environ.get("CEREBRAS_API_KEY")
    
    if not api_key:
        raise ValueError("Cerebras API key is required")
    
    # Create and return the Cerebras client instance
    return Cerebras(
        api_key=api_key,
        **kwargs
    )


# For backward compatibility, create a LangChain-compatible wrapper
class CerebrasLLM(BaseLanguageModel):
    """LangChain-compatible wrapper for Cerebras LLM using the official Cerebras Cloud SDK."""
    
    # Define Pydantic fields
    model_name: str = "llama-3.3-70b"
    temperature: float = 0.7
    top_p: float = 0.8
    max_completion_tokens: int = 20000
    client: Any = None
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "llama-3.3-70b",
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_completion_tokens: int = 20000,
        **kwargs: Any,
    ):
        # Get API key from environment if not provided
        if api_key is None:
            api_key = os.environ.get("CEREBRAS_API_KEY")
        
        if not api_key:
            raise ValueError("Cerebras API key is required")
        
        # Create the Cerebras client
        client = Cerebras(
            api_key=api_key,
            **kwargs
        )
        
        # Initialize with Pydantic fields
        super().__init__(
            model_name=model,
            temperature=temperature,
            top_p=top_p,
            max_completion_tokens=max_completion_tokens,
            client=client
        )
    
    @property
    def _llm_type(self) -> str:
        return "cerebras"
    
    @property
    def model(self) -> str:
        """Get the model name."""
        return self.model_name
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate a response from the Cerebras API."""
        try:
            # Convert LangChain messages to Cerebras format
            formatted_messages = self._format_messages(messages)
            
            # Optimize parameters for efficiency
            optimized_kwargs = {
                "messages": formatted_messages,
                "model": self.model_name,
                "max_completion_tokens": min(self.max_completion_tokens, 4000),  # Limit tokens for efficiency
                "temperature": self.temperature,
                "top_p": self.top_p,
                "stream": False,  # Disable streaming for better performance
                **kwargs
            }
            
            # Add stop sequences if provided
            if stop:
                optimized_kwargs["stop"] = stop
            
            completion = self.client.chat.completions.create(**optimized_kwargs)
            
            response_text = completion.choices[0].message.content
            
            # Create generation object
            generation = Generation(text=response_text)
            return LLMResult(generations=[[generation]])
            
        except Exception as e:
            raise Exception(f"Cerebras API error: {str(e)}")
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Call the Cerebras API with a text prompt."""
        try:
            # Convert text to message format
            messages = [HumanMessage(content=prompt)]
            result = self._generate(messages, stop, run_manager, **kwargs)
            return result.generations[0][0].text
            
        except Exception as e:
            raise Exception(f"Cerebras API call failed: {str(e)}")
    
    def invoke(self, input_data, config=None, **kwargs) -> str:
        """Invoke the model with messages (for compatibility)."""
        try:
            # Handle different input types
            if isinstance(input_data, list):
                messages = input_data
            elif isinstance(input_data, str):
                messages = [HumanMessage(content=input_data)]
            else:
                messages = [HumanMessage(content=str(input_data))]
            
            # Convert to BaseMessage objects if needed
            if isinstance(messages, list) and len(messages) > 0:
                if isinstance(messages[0], dict):
                    # Convert dict messages to BaseMessage objects
                    base_messages = []
                    for msg in messages:
                        role = msg.get("role", "user")
                        content = msg.get("content", "")
                        if role == "user":
                            base_messages.append(HumanMessage(content=content))
                        elif role == "assistant":
                            base_messages.append(AIMessage(content=content))
                        elif role == "system":
                            base_messages.append(SystemMessage(content=content))
                    messages = base_messages
            
            result = self._generate(messages, **kwargs)
            return result.generations[0][0].text
            
        except Exception as e:
            raise Exception(f"Cerebras API invoke failed: {str(e)}")
    
    def _format_messages(self, messages):
        """Convert LangChain BaseMessage objects to Cerebras API format with enhanced processing."""
        formatted = []

        for message in messages:
            if isinstance(message, HumanMessage):
                # Enhance user messages with better formatting
                content = self._enhance_user_content(message.content)
                formatted.append({"role": "user", "content": content})
            elif isinstance(message, AIMessage):
                formatted.append({"role": "assistant", "content": message.content})
            elif isinstance(message, SystemMessage):
                # Enhance system messages for better instruction following
                content = self._enhance_system_content(message.content)
                formatted.append({"role": "system", "content": content})
            elif hasattr(message, 'type') and hasattr(message, 'content'):
                # Fallback for other message types
                role_map = {
                    'human': 'user',
                    'ai': 'assistant',
                    'system': 'system'
                }
                role = role_map.get(message.type, 'user')
                content = message.content
                if role == 'user':
                    content = self._enhance_user_content(content)
                elif role == 'system':
                    content = self._enhance_system_content(content)
                formatted.append({"role": role, "content": content})
            elif isinstance(message, dict):
                # Already a dictionary
                formatted.append(message)
            else:
                # Convert string to user message
                content = self._enhance_user_content(str(message))
                formatted.append({"role": "user", "content": content})

        return formatted

    def _enhance_user_content(self, content: str) -> str:
        """Enhance user content for better processing."""
        # Add context markers for document-based questions
        if any(keyword in content.lower() for keyword in ['document', 'file', 'text', 'content', 'information']):
            content = f"[DOCUMENT_QUERY] {content}"
        
        # Add clarity markers for complex questions
        if len(content.split()) > 10:
            content = f"[COMPLEX_QUERY] {content}"
        
        return content

    def _enhance_system_content(self, content: str) -> str:
        """Enhance system content for better instruction following."""
        # Add Cerebras-specific instructions for focused responses
        enhanced_content = f"""You are powered by Cerebras technology, known for exceptional performance in document analysis and reasoning.

{content}

CRITICAL INSTRUCTIONS:
- Read the documents carefully and extract ONLY the information that directly answers the user's question
- Provide a comprehensive yet brief answer that directly addresses what the user asked
- Include nothing more or less than what the question requires
- Base your answer entirely on the provided document content
- Give a clear, straightforward response without unnecessary elaboration
- Do not add information not found in the documents
- Do not make assumptions beyond what's stated in the documents"""
        
        return enhanced_content
    
    def __call__(self, input_data, **kwargs) -> str:
        """Make the class callable."""
        return self.invoke(input_data, **kwargs)
    
    # Required abstract methods for BaseLanguageModel
    def predict(self, text: str, **kwargs: Any) -> str:
        """Predict the next token."""
        return self._call(text, **kwargs)
    
    def predict_messages(self, messages: List[BaseMessage], **kwargs: Any) -> BaseMessage:
        """Predict the next message."""
        result = self._generate(messages, **kwargs)
        return AIMessage(content=result.generations[0][0].text)
    
    def generate_prompt(self, prompts: List[str], **kwargs: Any) -> LLMResult:
        """Generate from prompts."""
        generations = []
        for prompt in prompts:
            result = self._call(prompt, **kwargs)
            generations.append([Generation(text=result)])
        return LLMResult(generations=generations)
    
    # Async methods (not implemented, but required)
    async def agenerate_prompt(self, prompts: List[str], **kwargs: Any) -> LLMResult:
        """Async generate from prompts."""
        raise NotImplementedError("Async generation not implemented")
    
    async def apredict(self, text: str, **kwargs: Any) -> str:
        """Async predict the next token."""
        raise NotImplementedError("Async prediction not implemented")
    
    async def apredict_messages(self, messages: List[BaseMessage], **kwargs: Any) -> BaseMessage:
        """Async predict the next message."""
        raise NotImplementedError("Async message prediction not implemented")


# Available Cerebras models with their specifications
CEREBRAS_MODELS = {
    "llama-3.3-70b": {
        "max_context_length": 65536,
        "type": "Cerebras Cloud SDK",
        "description": "Meta Llama 3.3 70B Instruct model via Cerebras"
    },
    "llama-3.1-8b": {
        "max_context_length": 8192,
        "type": "Cerebras Cloud SDK",
        "description": "Meta Llama 3.1 8B Instruct model via Cerebras"
    },
    "llama-3.1-70b": {
        "max_context_length": 65536,
        "type": "Cerebras Cloud SDK",
        "description": "Meta Llama 3.1 70B Instruct model via Cerebras"
    },
    "qwen-2.5-72b": {
        "max_context_length": 65536,
        "type": "Cerebras Cloud SDK",
        "description": "Qwen 2.5 72B Instruct model via Cerebras"
    },
    "qwen-2.5-32b": {
        "max_context_length": 65536,
        "type": "Cerebras Cloud SDK",
        "description": "Qwen 2.5 32B Instruct model via Cerebras"
    }
}
