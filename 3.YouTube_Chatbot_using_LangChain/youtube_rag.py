import os
import re
import glob
import subprocess
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaLLM

load_dotenv()  




# =============================
# CONFIG
# =============================
VIDEO_URL = "https://youtu.be/Gfr50f6ZBvo"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 6

OLLAMA_MODEL = "mistral-small3.2:latest"  
# =============================
# STEP 1: DOWNLOAD TRANSCRIPT
# =============================
print("📥 Downloading YouTube transcript...")

subprocess.run([
    "yt-dlp",
    "--skip-download",
    "--write-auto-sub",
    "--sub-lang", "en",
    "--sub-format", "vtt",
    VIDEO_URL
], check=True)

vtt_file = glob.glob("*.vtt")[0]

with open(vtt_file, "r", encoding="utf-8") as f:
    content = f.read()

# Clean VTT
content = re.sub(r"WEBVTT.*?\n", "", content, flags=re.S)
content = re.sub(r"\d+:\d+:\d+\.\d+ --> .*", "", content)
content = re.sub(r"<[^>]+>", "", content)

lines = [line.strip() for line in content.splitlines() if line.strip()]
os.remove(vtt_file)

print("✅ Transcript downloaded & cleaned")

# =============================
# STEP 2: CLEAN TRANSCRIPT
# =============================
def clean_transcript(lines):
    cleaned = []
    prev = None

    for text in lines:
        low = text.lower()

        if low in ["[music]", "[applause]", "[laughter]"]:
            continue
        if len(text) < 4:
            continue
        if low == prev:
            continue

        cleaned.append(text)
        prev = low

    return cleaned

clean_lines = clean_transcript(lines)
print(f"🧹 Cleaned transcript lines: {len(clean_lines)}")

# =============================
# STEP 3: CHUNKING (SEMANTIC)
# =============================


splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

# 🔑 Join first → then chunk (important)
full_text = " ".join(clean_lines)
documents = splitter.create_documents([full_text])

print(f"✂️ Total chunks created: {len(documents)}")

# =============================
# STEP 4: EMBEDDINGS + FAISS
# =============================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = FAISS.from_documents(documents, embeddings)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": TOP_K}
)

print("📦 Vector store ready")

# =============================
# STEP 5: OLLAMA LLM
# =============================



llm = OllamaLLM(
    model=os.getenv("OLLAMA_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL"),
    temperature=0.2
)


# =============================
# STEP 6: ASK FUNCTION (NO HARD CODING)
# =============================
def ask(question: str):
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return "I don’t know based on the video."

    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

    prompt = f"""
You are a helpful AI assistant.

Answer the question using ONLY the context below.
If the answer is not clearly present, say:
"I don’t know based on the video."

Context:
{context_text}

Question:
{question}

Answer:
"""

    return llm.invoke(prompt)

# =============================
# STEP 7: RUN CHATBOT
# =============================
if __name__ == "__main__":
    print("\n🎯 RAG SYSTEM READY (OLLAMA)\n")

    while True:
        q = input("❓ Ask a question (or type 'exit'): ").strip()
        if q.lower() in ["exit", "quit", "q"]:
            break

        answer = ask(q)
        print("\n🤖 Answer:")
        print(answer)
        print("-" * 60)
