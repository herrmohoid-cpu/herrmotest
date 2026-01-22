from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
import uvicorn
import os

# --- CONFIGURATION ---
# PASTE YOUR KEY HERE
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
DB_PATH = "quran_db"
# ---------------------

# 1. INITIALIZE APP
app = FastAPI()

# 2. ADD SECURITY CLEARANCE (CORS)
# This allows your iOS app or Website to talk to this server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all connections
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. INITIALIZE AI BRAIN
print("🚀 Loading Quran AI Server...")
chroma_client = chromadb.PersistentClient(path=DB_PATH)
collection = chroma_client.get_collection(name="quran_verses")

# Use the multilingual model so it understands English and Russian queries
embed_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
groq_client = Groq(api_key=GROQ_API_KEY)

# --- DATA MODELS (For iOS/Web JSON) ---
class QueryRequest(BaseModel):
    question: str

class VerseReference(BaseModel):
    surah_name: str
    surah_num: int
    ayah_num: int
    arabic: str
    translation: str
    tafsir: str
    deep_link: str

class APIResponse(BaseModel):
    answer: str
    sources: list[VerseReference]

# --- THE LOGIC ---
@app.post("/ask", response_model=APIResponse)
async def ask_quran(request: QueryRequest):
    question = request.question
    print(f"📥 Received Question: {question}")

    # 1. RETRIEVE BROAD CONTEXT
    # We fetch 30 verses to simulate "Whole Quran Analysis" for a specific topic
    try:
        question_vector = embed_model.encode(question).tolist()
        results = collection.query(
            query_embeddings=[question_vector],
            n_results=30  # High number to capture full stories/laws
        )
    except Exception as e:
        print(f"Error querying DB: {e}")
        raise HTTPException(status_code=500, detail="Database Error")

    if not results['ids'] or not results['ids'][0]:
        return APIResponse(answer="I could not find relevant verses in the database.", sources=[])

    # 2. PROCESS DATA
    sources_list = []
    context_text = ""

    ids = results['ids'][0]
    metas = results['metadatas'][0]

    for i in range(len(ids)):
        meta = metas[i]
        
        # Build context for the AI (It reads this to generate the answer)
        # We try to use 'english', if missing fall back to 'translation'
        translation_text = meta.get('english', meta.get('translation', 'N/A'))
        
        context_text += f"""
        [Verse {meta['surah']}:{meta['ayah']}]
        Text: {translation_text}
        Tafsir: {meta.get('tafsir_en', meta.get('tafsir', ''))}
        \n"""

        # Build data for the App (The clickable links)
        sources_list.append(VerseReference(
            surah_name=meta.get('surah_name_en', meta.get('name', 'Surah')),
            surah_num=meta['surah'],
            ayah_num=meta['ayah'],
            arabic=meta.get('arabic', ''),
            translation=translation_text,
            tafsir=meta.get('tafsir_en', meta.get('tafsir', 'No Tafsir available')),
            deep_link=f"https://quran.com/{meta['surah']}/{meta['ayah']}"
        ))

    # 3. GENERATE ANSWER
    system_prompt = f"""
    You are a Quran Tutor. 
    1. Answer the user's question simply, clearly, and completely.
    2. Summarize the information found in the provided verses.
    3. If the user asks for a STORY (like Yusuf, Moses), tell the FULL story using the context.
    4. Do NOT cite verse numbers inside your text (the app will show them below). 
    5. Just write a smooth, flowing explanation.

    CONTEXT DATA:
    {context_text}
    """

    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.3,
            max_tokens=1000
        )
        ai_answer = chat_completion.choices[0].message.content
    except Exception as e:
        print(f"Error generating answer: {e}")
        ai_answer = "I'm having trouble connecting to the AI brain right now."

    # 4. RETURN CLEAN JSON
    return APIResponse(
        answer=ai_answer,
        sources=sources_list
    )

# Run logic
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)