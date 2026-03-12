import streamlit as st
import time
import requests
import os

st.set_page_config(page_title="RAG Chatbot", layout="wide")

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000/api")

def api_get_sessions():
    try:
        response = requests.get(f"{BACKEND_URL}/chat/sessions/", timeout=5)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict) and "results" in data:
            return data["results"]
        return data
    except Exception as e:
        st.sidebar.error(f"Error loading sessions: {e}")
        return []

def api_get_session(session_id):
    try:
        response = requests.get(f"{BACKEND_URL}/chat/sessions/{session_id}/", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Error loading session: {e}")
        return None

def api_delete_session(session_id):
    try:
        response = requests.delete(f"{BACKEND_URL}/chat/sessions/{session_id}/", timeout=5)
        response.raise_for_status()
        return True
    except Exception as e:
        st.sidebar.error(f"Error deleting session: {e}")
        return False

def api_chat(message, session_id=None):
    payload = {"message": message}
    if session_id:
        payload["session_id"] = session_id
    try:
        res = requests.post(f"{BACKEND_URL}/chat/", json=payload, timeout=300)
        res.raise_for_status()
        return res.json()
    except Exception as e:
        st.error(f"Error communicating with backend: {e}")
        return None

# State initialization
if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

def load_session(session_id):
    st.session_state.current_session_id = session_id
    session_data = api_get_session(session_id)
    if session_data:
        st.session_state.messages = session_data.get("messages", [])
    else:
        st.session_state.messages = []

# Sidebar for session management
with st.sidebar:
    st.title("Conversations")
    if st.button("+ New Chat", use_container_width=True):
        st.session_state.current_session_id = None
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    
    sessions = api_get_sessions()
    if not isinstance(sessions, list):
        sessions = []
    
    for session in sessions:
        cols = st.columns([4, 1])
        with cols[0]:
            if st.button(session["title"], key=f"btn_{session['id']}", use_container_width=True):
                load_session(session["id"])
                st.rerun()
        with cols[1]:
            if st.button("🗑️", key=f"del_{session['id']}"):
                if api_delete_session(session["id"]):
                    if st.session_state.current_session_id == session["id"]:
                        st.session_state.current_session_id = None
                        st.session_state.messages = []
                    st.rerun()

# Main chat UI
st.title("🤖 Agentic RAG Chatbot")

# Display chat messages from history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Display citations if available
        if "citations" in msg and msg["citations"]:
            with st.expander("📚 Sources"):
                for idx, cite in enumerate(msg["citations"]):
                    st.markdown(f"**[{idx+1}] {cite.get('source', 'Unknown')} (Page {cite.get('page', '?')})**")
                    st.caption(cite.get("chunk_text", ""))

# React to user input
if prompt := st.chat_input("Ask a question about the documents..."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Add user message to session state
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response_data = api_chat(prompt, st.session_state.current_session_id)
            
        if response_data:
            st.session_state.current_session_id = response_data.get("session_id")
            
            st.markdown(response_data.get("message", ""))
            
            citations = response_data.get("citations", [])
            if citations:
                with st.expander("📚 Sources"):
                    for idx, cite in enumerate(citations):
                        st.markdown(f"**[{idx+1}] {cite.get('source', 'Unknown')} (Page {cite.get('page', '?')})**")
                        st.caption(cite.get("chunk_text", ""))
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": response_data.get("message", ""),
                "citations": citations
            })
            
            # Since a new message was added (or a new session was created), rerun to update UI
            st.rerun()
