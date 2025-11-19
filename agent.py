import chromadb
import requests
from dotenv import load_dotenv

load_dotenv()

# setting the environment
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name="ai_developments")

user_query = input("What do you want to know about AI developments as of November 2025?\n\n")

results = collection.query(
    query_texts=[user_query],
    n_results=4
)

print(results['documents'])
# print(results['metadatas'])

system_prompt = """
You are a helpful assistant. You answer questions about AI developments as of November 2025. 
But you only answer based on knowledge I'm providing you. You don't use your internal 
knowledge and you don't make things up.
If you don't know the answer, just say: I don't know
--------------------
The data:
""" + str(results['documents']) + """
"""

# Use Ollama API for chat completion
ollama_url = "http://localhost:11434/api/chat"
payload = {
    "model": "llama3.2:3b",
    "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query}
    ],
    "stream": False  # Disable streaming for simplicity
}

response = requests.post(ollama_url, json=payload)
response.raise_for_status()
data = response.json()

print("\n\n---------------------\n\n")
if 'message' in data and 'content' in data['message']:
    print(data['message']['content'])
else:
    print(data)