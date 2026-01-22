import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
import os

# --- CONFIGURATION ---
# PASTE YOUR KEY HERE INSIDE THE QUOTES
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
# ---------------------

# 1. Load the Database and Model
print("Loading Brain...")
chroma_client = chromadb.PersistentClient(path="quran_db")
collection = chroma_client.get_collection(name="quran_verses")
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
client = Groq(api_key=GROQ_API_KEY)

def ask_quran_bot(question):
    print(f"\nSearching for answers to: '{question}'...")
    
    # 2. Convert user question to vector
    question_vector = embed_model.encode(question).tolist()
    
    # 3. Search the DB for the 2 most relevant verses
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=2
    )
    
    # 4. Extract the verses found
    retrieved_verses = results['documents'][0]
    retrieved_ids = results['ids'][0]
    
    # Combine them into a text block for the AI
    context_text = ""
    for i in range(len(retrieved_verses)):
        context_text += f"Verse {retrieved_ids[i]}: {retrieved_verses[i]}\n"
    
    print(f"Found verses: {retrieved_ids}")

    # 5. Send to the AI (RAG)
    system_prompt = f"""
    You are a helpful Quran assistant. 
    Answer the user's question using ONLY the verses provided below.
    If the answer is not in the verses, say "I don't have that information in my database."
    
    CONTEXT VERSES:
    {context_text}
    """

    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ],
        model="llama-3.3-70b-versatile", # Free, fast model
    )

    return chat_completion.choices[0].message.content

# --- THE CHAT LOOP ---
if __name__ == "__main__":
    print("\n--- QURAN AI READY (Type 'exit' to quit) ---")
    while True:
        user_input = input("\nYour Question: ")
        if user_input.lower() == "exit":
            break
        
        answer = ask_quran_bot(user_input)
        print("\nAI ANSWER:")
        print(answer)