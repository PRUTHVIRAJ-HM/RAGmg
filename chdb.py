from langchain_community.document_loaders import DirectoryLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from tqdm import tqdm

# setting the environment
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name="medicines")

# loading the documents (CSV files)
print("Loading CSV documents...")
loader = DirectoryLoader(DATA_PATH, glob="*.csv", loader_cls=CSVLoader)
raw_documents = loader.load()
print(f"Loaded {len(raw_documents)} documents.")

# splitting the documents
print("Splitting documents...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=100,
    length_function=len,
    is_separator_regex=False,
)

chunks = text_splitter.split_documents(raw_documents)
print(f"Split into {len(chunks)} chunks.")

# preparing to be added in chromadb
documents = []
metadata = []
ids = []

print("Preparing data for ChromaDB...")
for i, chunk in tqdm(enumerate(chunks), total=len(chunks), desc="Processing chunks"):
    documents.append(chunk.page_content)
    ids.append("ID" + str(i))
    metadata.append(chunk.metadata)

# adding to chromadb
print("Upserting to ChromaDB...")
batch_size = 100  # Adjust batch size as needed
total_batches = (len(documents) + batch_size - 1) // batch_size
with tqdm(total=total_batches, desc="Upserting batches") as pbar:
    for i in range(0, len(documents), batch_size):
        batch_docs = documents[i:i + batch_size]
        batch_metas = metadata[i:i + batch_size]
        batch_ids = ids[i:i + batch_size]
        collection.upsert(
            documents=batch_docs,
            metadatas=batch_metas,
            ids=batch_ids
        )
        pbar.update(1)
print("Ingestion complete!")