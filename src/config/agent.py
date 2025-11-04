# --- core/agent.py ---
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from core.tools import TOOLS 
from core.llm import CHAT_MODEL 

REACT_SYSTEM_PROMPT = """
You are a helpful trading assistant. You must use the provided tools to perform actions.
Use the following format for your thought process:

Thought: you should always think about what to do
Action: the tool to take. Must be one of [{tool_names}]
Action Input: the input to the action in JSON format, e.g. {{"arg1": "value", "arg2": 1.0}}
Observation: the result of the action
...
Thought: I have the final answer
Final Answer: the final answer to the original input question

Begin!
"""

# ----------------------------------------------------
# 2. Create the Final Agent Executor (Use system_prompt)
# ----------------------------------------------------
# Note: We use .partial here to insert the tool names into the system prompt string.
final_system_prompt = REACT_SYSTEM_PROMPT.format(
    tool_names=", ".join([t.name for t in TOOLS])
)

AGENT_EXECUTOR = create_agent(
    model=CHAT_MODEL,
    tools=TOOLS,
    system_prompt=final_system_prompt, # <-- CHANGED: Pass as system_prompt string
    checkpointer=None, 
    debug=True 
)