import requests
import json
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# --- CONFIGURATION ---
# Using Tanzil.net API - the gold standard for Quran data
QURAN_API_URL = "http://api.alquran.cloud/v1/quran/en.asad"  # English translation
DB_PATH = "quran_db"
# ---------------------

def ingest_quran():
    # 1. Initialize Brain
    print("Initializing AI Model (this takes a second)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    # Delete old collection to start fresh
    try:
        chroma_client.delete_collection("quran_verses")
    except:
        pass
    collection = chroma_client.create_collection(name="quran_verses")

    # 2. Download the Quran Data
    print(f"Downloading full Quran from AlQuran Cloud API...")
    response = requests.get(QURAN_API_URL)
    data = response.json()
    
    if data['code'] != 200:
        print("ERROR: Could not download Quran data")
        return
    
    surahs = data['data']['surahs']
    print(f"Downloaded {len(surahs)} Surahs successfully!")

    # 3. Prepare batches
    ids = []
    documents = []
    metadatas = []
    embeddings = []
    
    batch_size = 100
    total_verses = sum(len(surah['ayahs']) for surah in surahs)

    # 4. Loop through every Surah and Verse
    with tqdm(total=total_verses, desc="Indexing Quran") as pbar:
        for surah in surahs:
            surah_name = surah['englishName']
            surah_num = surah['number']
            
            for ayah in surah['ayahs']:
                verse_num = ayah['numberInSurah']
                english_text = ayah['text']
                
                # The ID (e.g., "2:255")
                unique_id = f"{surah_num}:{verse_num}"
                
                # Convert to Vector
                vector = model.encode(english_text).tolist()

                # Add to lists
                ids.append(unique_id)
                documents.append(f"{surah_name} ({surah_num}:{verse_num}): {english_text}")
                embeddings.append(vector)
                metadatas.append({
                    "surah": surah_num,
                    "ayah": verse_num,
                    "name": surah_name
                })
                
                # If batch is full, save to DB
                if len(ids) >= batch_size:
                    collection.add(
                        ids=ids,
                        documents=documents,
                        embeddings=embeddings,
                        metadatas=metadatas
                    )
                    ids, documents, metadatas, embeddings = [], [], [], []
                    pbar.update(batch_size)

        # Save remaining verses
        if ids:
            collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )
            pbar.update(len(ids))

    print(f"\n✅ SUCCESS! The entire Quran ({total_verses} verses) is now in your database.")
    print("You can now run: python3 chatbot.py")

if __name__ == "__main__":
    ingest_quran()