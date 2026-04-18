import streamlit as st
import requests

st.set_page_config(page_title="University RAG Bot", page_icon="🎓")

st.title("🎓 University RAG Chatbot")

# Backend URL
API_URL = "http://127.0.0.1:8000/chat"

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
user_input = st.chat_input("Ask me anything about the university...")

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Send request to FastAPI
    try:
        response = requests.post(API_URL, json={"question": user_input})
        answer = response.json()["answer"]
    except Exception as e:
        answer = f"Error connecting to backend: {e}"

    # Show assistant message
    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)