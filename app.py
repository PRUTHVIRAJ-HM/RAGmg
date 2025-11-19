import streamlit as st
import chromadb
import requests
from dotenv import load_dotenv

load_dotenv()

# Setting the environment
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name="ai_developments")

st.title("AI Developments Chatbot (November 2025)")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept user input
if prompt := st.chat_input("Ask about AI developments as of November 2025"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Query ChromaDB
    results = collection.query(
        query_texts=[prompt],
        n_results=4
    )

    system_prompt = f"""
You are a helpful assistant. You answer questions about AI developments as of November 2025. 
But you only answer based on knowledge I'm providing you. You don't use your internal 
knowledge and you don't make things up.
If you don't know the answer, just say: I don't know
--------------------
The data:
{str(results['documents'])}
"""

    # Use Ollama API for chat completion
    ollama_url = "http://localhost:11434/api/chat"
    payload = {
        "model": "llama3.2:3b",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        "stream": False
    }

    try:
        response = requests.post(ollama_url, json=payload)
        response.raise_for_status()
        data = response.json()

        if 'message' in data and 'content' in data['message']:
            assistant_response = data['message']['content']
        else:
            assistant_response = "Sorry, I couldn't generate a response."
    except Exception as e:
        assistant_response = f"Error: {str(e)}"

    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": assistant_response})
    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        st.markdown(assistant_response)