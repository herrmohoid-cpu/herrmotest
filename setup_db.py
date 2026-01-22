import json
import chromadb
from sentence_transformers import SentenceTransformer

# 1. Initialize the embedding model (runs locally on your CPU)
print("Loading model... (this happens only once)")
model = SentenceTransformer('all-MiniLM-L6-v2') 

# 2. Initialize ChromaDB (Save data to a folder called 'quran_db')
chroma_client = chromadb.PersistentClient(path="quran_db")
collection = chroma_client.get_or_create_collection(name="quran_verses")

# 3. Load the JSON data
with open('quran_data.json', 'r') as f:
    quran_data = json.load(f)

print(f"Found {len(quran_data)} verses. Processing...")

# 4. Prepare data for the database
ids = []
documents = []
metadatas = []
embeddings = []

for verse in quran_data:
    # Create a unique ID: "1:1", "2:153", etc.
    verse_id = f"{verse['surah']}:{verse['ayah']}"
    
    # The text we want to search
    text_content = verse['text']
    
    # Convert text to vector numbers
    vector = model.encode(text_content).tolist()
    
    ids.append(verse_id)
    documents.append(text_content)
    embeddings.append(vector)
    metadatas.append({"surah": verse['surah'], "ayah": verse['ayah']})

# 5. Save to ChromaDB
collection.add(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)

print("Success! Database created in the 'quran_db' folder.")