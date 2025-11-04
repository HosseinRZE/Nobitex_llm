# --- config/llm.py (Corrected) ---
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from typing import Any # Need to import Any for the type hint

# ----------------------------------------------------
# 1. Load the base HuggingFace LLM or Fallback Mock
# ----------------------------------------------------
try:
    model_id = "microsoft/Phi-3-mini-4k-instruct"
    # ... [your model and pipeline loading code] ...
    
    # Placeholder for the actual pipeline creation details
    pipe = pipeline("text-generation", model=model_id) # Simplified for example
    
    llm = HuggingFacePipeline(pipeline=pipe)

except Exception as e:
    print(f"⚠️ Warning: Model loading failed ({type(e).__name__}). Using a mock LLM for structural check.")
    
    # Define your MockReactLLM class here - NOW WITH THE REQUIRED INVOKE METHOD
    class MockReactLLM(Runnable):
        
        # Runnable requires the invoke method to be implemented!
        # It must accept input (Dict) and return a message (AIMessage)
        def invoke(self, input: Any, **kwargs: Any) -> AIMessage: 
            # Cast the input to a dictionary for safe access, even though it's generic
            input_dict = input if isinstance(input, dict) else {"input": str(input)}
            
            # Simple mock logic from your original code
            if "sell 5.5 SOL" in str(input_dict.get('input', '')): 
                react_output = (
                    "Thought: The user wants to sell SOL, so I must use the place_binance_order tool.\n"
                    "Action: place_binance_order\n"
                    "Action Input: {\"symbol\": \"SOLUSDT\", \"quantity\": 5.5, \"side\": \"SELL\"}"
                )
            else:
                react_output = "Final Answer: The capital of Canada is Ottawa." # Simple general answer
                
            # The LLM's raw output is returned as a message
            return AIMessage(content=react_output)

    llm = MockReactLLM()

# ----------------------------------------------------
# 2. Apply the Chat Wrapper (THE FINAL EXPORT)
# ----------------------------------------------------
# The agent requires a ChatModel, so we wrap the LLM here.
CHAT_MODEL = ChatHuggingFace(llm=llm)