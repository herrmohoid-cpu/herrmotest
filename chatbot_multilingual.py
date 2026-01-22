import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
import re
import sys

# --- CONFIGURATION ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")  # <--- CHECK THIS IS CORRECT
DB_PATH = "quran_db"
# ---------------------

print("🚀 Loading Smart Multilingual Quran AI...")
chroma_client = chromadb.PersistentClient(path=DB_PATH)
collection = chroma_client.get_collection(name="quran_verses")
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
groq_client = Groq(api_key=GROQ_API_KEY)

def detect_language(text):
    """Check for Russian characters"""
    if re.search('[а-яА-ЯёЁ]', text):
        return 'russian'
    return 'english'

def get_search_keywords(user_question):
    """Use AI to find the BEST search terms in English (Search Optimizer)"""
    system_prompt = """
    You are a Quran Search Optimizer. 
    Analyze the user's question and extract the main Islamic TOPIC in English.
    Return ONLY 2-3 specific English keywords. Do not write sentences.
    
    Example 1:
    Input: "Что сказано о посте?"
    Output: Fasting Sawm Ramadan

    Example 2:
    Input: "Tell me about mother"
    Output: Mother Parents Kindness

    Example 3:
    Input: "inheritance laws"
    Output: Inheritance Nisa Shares
    """
    
    completion = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question}
        ],
        model="llama-3.3-70b-versatile",
        temperature=0
    )
    return completion.choices[0].message.content

def ask_quran(question):
    # 1. Detect language
    language = detect_language(question)
    lang_emoji = "🇷🇺" if language == 'russian' else "🇬🇧"
    print(f"\n{lang_emoji} Detected language: {language.upper()}")
    
    # 2. OPTIMIZE SEARCH (The Fix)
    print("🧠 Optimizing search query...")
    search_keywords = get_search_keywords(question)
    print(f"🔍 Searching database for: [{search_keywords}]")
    
    # We search using the English keywords + Original Question for maximum accuracy
    combined_query = f"{search_keywords} {question}"
    question_vector = model.encode(combined_query).tolist()
    
    # 3. Search DB
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=3 
    )
    
    # 4. Extract results
    verses_data = []
    if not results['ids'][0]:
        return "❌ No verses found."

    for i in range(len(results['ids'][0])):
        verses_data.append({
            'id': results['ids'][0][i],
            'metadata': results['metadatas'][0][i]
        })
    
    print(f"✅ Found {len(verses_data)} relevant verses: {results['ids'][0]}")
    
    # 5. Build Context
    context_parts = []
    display_parts = []
    
    for verse in verses_data:
        meta = verse['metadata']
        # Context for AI to read
        context_parts.append(f"""
Verse {meta['surah']}:{meta['ayah']} - {meta['surah_name_en']}
Arabic: {meta['arabic']}
English: {meta['english']}
Russian: {meta['russian']}
Tafsir: {meta.get('tafsir_en', 'No explanation')}
""")
        
        # Data to show user
        if language == 'russian':
            display_parts.append({
                'ref': f"{meta['surah_name_en']} ({meta['surah']}:{meta['ayah']})",
                'arabic': meta['arabic'],
                'translation': meta['russian'],
                'label': '🇷🇺 Перевод'
            })
        else:
            display_parts.append({
                'ref': f"{meta['surah_name_en']} ({meta['surah']}:{meta['ayah']})",
                'arabic': meta['arabic'],
                'translation': meta['english'],
                'label': '🇬🇧 Translation'
            })
            
    context = "\n".join(context_parts)
    
    # 6. Generate Answer
    if language == 'russian':
        sys_prompt = f"""
        Ты эксперт по Корану. 
        1. Ответь на вопрос: "{question}"
        2. Используй ТОЛЬКО эти аяты:
        {context}
        3. Объясни значение аятов (Tafsir) на РУССКОМ языке.
        """
    else:
        sys_prompt = f"""
        You are a Quran expert.
        1. Answer this question: "{question}"
        2. Use ONLY these verses:
        {context}
        3. Explain the Tafsir in ENGLISH.
        """

    print("🤖 Generating explanation...")
    completion = groq_client.chat.completions.create(
        messages=[{"role": "system", "content": sys_prompt}],
        model="llama-3.3-70b-versatile",
        max_tokens=800
    )
    
    ai_answer = completion.choices[0].message.content
    
    # 7. Final Output
    separator = "=" * 60
    final_output = f"\n{separator}\n🤖 AI ANSWER:\n{separator}\n{ai_answer}\n\n{separator}\n📚 VERSES:\n{separator}\n"
    
    for part in display_parts:
        final_output += f"\n📖 {part['ref']}\n"
        final_output += f"🇸🇦 {part['arabic']}\n"
        final_output += f"{part['label']}: {part['translation']}\n"
        final_output += "-"*60 + "\n"
        
    return final_output

if __name__ == "__main__":
    print("\n✅ Smart Quran AI Ready. Type 'exit' to quit.")
    while True:
        q = input("\n💬 Question: ")
        if q.lower() in ['exit', 'quit']: break
        try:
            print(ask_quran(q))
        except Exception as e:
            print(f"Error: {e}")