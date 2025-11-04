import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_huggingface import ChatHuggingFace
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from typing import Dict, Any
# Note: create_react_agent handles the state, the nodes, and the executor for you!

# --- 1. Define Your Tools ---
# ==========================================================
@tool
def place_binance_order(symbol: str, quantity: float, side: str):
    """Places a market order on Binance. Use this to buy or sell a cryptocurrency.
    
    Args:
        symbol (str): The trading pair, e.g., 'SOLUSDT', 'BTCUSDT'.
        quantity (float): The amount of the base asset to buy or sell.
        side (str): Must be 'BUY' or 'SELL'.
    """
    print(f"\n--- API CALL: {side} {quantity} of {symbol} ---")
    # Crucial for ReAct: The output MUST be a simple string observation
    return f"Order executed successfully: {side} {quantity} of {symbol}. Fake ID: FAKE_ORDER_123"

tools = [place_binance_order]

# --- 2. Load Your LLM (With a ReAct-compatible wrapper) ---
# ==========================================================
# Placeholder for your actual Phi-3 loading
try:
    model_id = "microsoft/Phi-3-mini-4k-instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True
    )

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
    )
    
    # We must use HuggingFacePipeline here, but we CANNOT use bind_tools.
    llm = HuggingFacePipeline(pipeline=pipe)

except Exception as e:
    print(f"⚠️ Warning: Model loading failed ({e}). Using a mock LLM for structural check.")
    # Fallback Mock LLM that speaks ReAct (simulates the model's output)
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import Runnable
    
    class MockReactLLM(Runnable):
        def invoke(self, input, **kwargs):
            # Mock ReAct output for the specific query
            if "sell 5.5 SOL" in input['input']:
                # The model's raw text output must follow the ReAct format
                react_output = (
                    "Thought: The user wants to sell SOL, so I must use the place_binance_order tool.\n"
                    "Action: place_binance_order\n"
                    "Action Input: {\"symbol\": \"SOLUSDT\", \"quantity\": 5.5, \"side\": \"SELL\"}"
                )
            else:
                react_output = "I cannot fulfill that request."
            
            # The LLM's raw output is returned as a string in the message
            return AIMessage(content=react_output)

    llm = MockReactLLM()


# --- 3. Define the Prompt (The ReAct Template) ---
# ==========================================================
# This prompt instructs the LLM to output the special ReAct format (Thought/Action/Action Input).
# It uses 'agent_scratchpad' to hold the history of actions and observations.
react_prompt_template = """
You are a helpful trading assistant. You must use the provided tools to perform actions.
Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the tool to take. Must be one of [{tool_names}]
Action Input: the input to the action in JSON format, e.g. {{"arg1": "value", "arg2": 1.0}}
Observation: the result of the action
... (this Thought/Action/Action Input/Observation cycle can repeat)
Thought: I have the final answer
Final Answer: the final answer to the original input question

Begin!

{input}
{agent_scratchpad}
"""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", react_prompt_template),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
).partial(tool_names=", ".join([t.name for t in tools])) # Inject tool names into the system prompt


# --- 4. Create the ReAct Agent Executor ---
# ==========================================================
# This function handles the parsing of the ReAct output, the ToolNode logic, and the loop.
# It is the replacement for the old AgentExecutor.
# 
# Query -> LLM (Thought, Action) -> ToolNode (executes tool) -> LLM (Observation, Thought, Final Answer) -> END
chat_model = ChatHuggingFace(llm=llm)

agent_executor = create_agent(
    model=chat_model,  # <-- Pass the wrapped ChatModel here
    tools=tools,
    system_prompt="You are a helpful assistant.", 
    checkpointer=None, 
    debug=True 
)


# --- 5. Run the Agent ---
# ==========================================================
# Assuming user_query is defined
user_query = "What is the capital of Canada?"

# Apply the generic dictionary type to satisfy Pylance
input_state: Dict[str, Any] = {
    # The agent expects a list of messages under the 'messages' key
    "messages": [HumanMessage(content=user_query)]
}

# --- Invocation ---
# This runs the agent. We use '# type: ignore' because Pylance can't infer 
# the internal LangGraph state type.
result = agent_executor.invoke(input_state)  # type: ignore

# The result is the final state dictionary. 
# The last message in the 'messages' list is the final answer (an AIMessage).
final_message: AIMessage = result["messages"][-1] # type: ignore [Note: May need this second ignore or just remove the ': AIMessage']
print(final_message.content)