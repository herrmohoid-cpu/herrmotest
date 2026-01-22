import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
import os

# --- CONFIGURATION ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
DB_PATH = "quran_db"
# ---------------------

# Setup
print("🚀 Loading Quran AI (English + Arabic)...")
chroma_client = chromadb.PersistentClient(path=DB_PATH)
collection = chroma_client.get_collection(name="quran_verses")
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
groq_client = Groq(api_key=GROQ_API_KEY)

def ask_quran_pro(question):
    print(f"\n🔍 Searching for: '{question}'...")
    
    # 1. Search Database
    question_vector = model.encode(question).tolist()
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=15  # Get top 15 verses
    )
    
    if not results['ids'][0]:
        return "❌ I couldn't find any relevant verses."

    # 2. Extract Data
    verses_data = []
    ids = results['ids'][0]
    metas = results['metadatas'][0]
    
    print(f"✅ Found verses: {ids}")

    # 3. Build Context for the AI
    # We feed the AI the Verse + The Scholarly Tafsir so it understands the meaning
    context_text = ""
    for i in range(len(ids)):
        meta = metas[i]
        context_text += f"""
        [Verse {ids[i]}]
        Arabic: {meta['arabic']}
        Translation: {meta['english']}
        Tafsir (Context/Explanation): {meta.get('tafsir_en', 'N/A')}
        \n"""

    # 4. System Prompt (The Brain)
    system_prompt = f"""
    You are a knowledgeable Islamic scholar assistant.
    
    Your Task:
    1. Answer the user's question directly.
    2. Support your answer by quoting the specific verses provided in the context.
    3. Use the provided 'Tafsir' to explain the *context* or *reason* for the verse (Asbab al-Nuzul) if applicable.
    
    Constraints:
    - ONLY use the verses provided below. Do not quote verses from memory.
    - If the answer isn't in the context, say "This specific topic isn't covered in the verses I found."
    
    CONTEXT DATA:
    {context_text}
    """

    # 5. Generate Answer
    chat_completion = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ],
        model="llama-3.3-70b-versatile",
        temperature=0.3, # Low temperature = more factual/strict
        max_tokens=800
    )
    
    ai_response = chat_completion.choices[0].message.content

    # 6. Format Output for Display
    print("\n" + "="*60)
    print("🤖 AI ANSWER & EXPLANATION")
    print("="*60)
    print(ai_response)
    
    print("\n" + "="*60)
    print("📖 REFERENCE VERSES (Arabic & English)")
    print("="*60)
    
    for i in range(len(ids)):
        meta = metas[i]
        print(f"\n📍 Surah {meta['surah_name_en']} ({meta['surah']}:{meta['ayah']})")
        print(f"🇸🇦 {meta['arabic']}")
        print(f"🇬🇧 {meta['english']}")
        print("-" * 30)

# --- LOOP ---
if __name__ == "__main__":
    while True:
        user_input = input("\n💬 Question (or 'exit'): ")
        if user_input.lower() in ['exit', 'quit']:
            break
        try:
            ask_quran_pro(user_input)
        except Exception as e:
            print(f"Error: {e}")