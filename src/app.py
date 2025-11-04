import streamlit as st
from config.agent import AGENT_EXECUTOR # Import our agent from the other file
from langchain_core.messages import HumanMessage
from typing import Dict, Any # Used to silence Pylance, as discussed!

st.title("💸 Binance Trading Agent")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("What do you want to do?"):
    # 1. Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 2. Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # 3. Prepare the agent input in the new "messages" format
    input_state: Dict[str, Any] = {"messages": [HumanMessage(content=prompt)]}

    # 4. Display assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Call the agent (using type: ignore to keep Pylance happy)
                response = AGENT_EXECUTOR.invoke(input_state) # type: ignore 
                
                # Extract the FINAL answer text from the agent's message list
                final_message = response["messages"][-1]
                response_text = final_message.content
                
            except Exception as e:
                # If something went horribly wrong (e.g., API key, LLM timeout)
                response_text = f"An error occurred: **{type(e).__name__}**: {e}"
        
        st.markdown(response_text)
    
    # 5. Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response_text})