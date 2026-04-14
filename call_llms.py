from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
import logging

# Set up basic logging to track API failures during the tournament
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define the expected JSON structure using Pydantic
class LLMDecision(BaseModel):
    """Pydantic model representing Langchain's expected structured output."""
    decision: str = Field(description="The decision to make: 'C' for Cooperate or 'D' for Defect")

def call_remote_ollama_llm(model_name: str, prompt: str, base_url: str = "http://localhost:11434") -> str:
    """
    Calls a remote Ollama server using Langchain's structured output.
    
    Args:
        model_name: The name/tag of the model in Ollama (e.g., 'llama3.2:1b').
        prompt: The formatted game history prompt.
        base_url: The URL of the remote Ollama server.
        
    Returns:
        A string, strictly 'C' or 'D'.
    """
    try:
        # 1. Initialize the ChatOllama model pointing to the remote server
        # Setting temperature to 0.0 minimizes hallucination in the JSON formatting
        llm = ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=0.0,
            # Adjust timeout depending on your remote hardware and the size of the model
            timeout=60 
        )
        
        # 2. Bind the Pydantic schema to force JSON output matching our model
        structured_llm = llm.with_structured_output(LLMDecision)
        
        # 3. Invoke the chain
        result = structured_llm.invoke(prompt)
        
        # 4. Clean and return the output
        decision = result.decision.strip().upper()
        
        # Failsafe in case the model outputs something weird despite structured output
        if decision not in ['C', 'D']:
            logger.warning(f"[{model_name}] Invalid output '{decision}'. Defaulting to 'C'.")
            return 'C'
            
        return decision

    except Exception as e:
        # Failsafe for network timeouts, server crashes, or severe parsing errors
        logger.error(f"[{model_name}] API call failed: {e}. Defaulting to 'C'.")
        return 'C'