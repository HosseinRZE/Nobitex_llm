# --- core/agent.py ---
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from core.tools import TOOLS 
from core.llm import CHAT_MODEL 

# ----------------------------------------------------
# 1. Define the Prompt
# ----------------------------------------------------
REACT_PROMPT_TEMPLATE = """...""" # Copy your react_prompt_template here

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", REACT_PROMPT_TEMPLATE),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
).partial(tool_names=", ".join([t.name for t in TOOLS]))

# ----------------------------------------------------
# 2. Create the Final Agent Executor (THE FINAL EXPORT)
# ----------------------------------------------------
AGENT_EXECUTOR = create_agent(
    model = CHAT_MODEL,
    tools=TOOLS,      
    prompt=prompt,     
    checkpointer=None, 
    debug=True 
)