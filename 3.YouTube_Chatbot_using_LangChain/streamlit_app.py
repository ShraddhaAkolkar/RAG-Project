import os
import re
import glob
import subprocess
import streamlit as st

from dotenv import load_dotenv
load_dotenv()

# =============================
# CONFIG
# =============================
VIDEO_URL = "https://youtu.be/Gfr50f6ZBvo"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 6

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")

# =============================
# STREAMLIT PAGE SETUP
# =============================
st.set_page_config(
    page_title="YouTube RAG Chatbot",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 YouTube RAG Chatbot")
st.caption("Ask questions about a YouTube video using Retrieval-Augmented Generation")

# =============================
# STEP 1: LOAD & PREPROCESS (CACHE)
# =============================
@st.cache_resource(show_spinner=True)
def build_rag_pipeline():

    st.info("📥 Downloading YouTube transcript...")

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

    # Clean transcript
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

    # Chunking
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    full_text = " ".join(cleaned)
    documents = splitter.create_documents([full_text])

    # Embeddings + FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(documents, embeddings)
    retriever = vector_store.as_retriever(
        search_kwargs={"k": TOP_K}
    )

    # Ollama LLM
    from langchain_ollama import OllamaLLM

    llm = OllamaLLM(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2
    )

    return retriever, llm


retriever, llm = build_rag_pipeline()

# =============================
# CHAT UI
# =============================
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_question = st.chat_input("Ask a question about the video...")

if user_question:
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            docs = retriever.invoke(user_question)

            if not docs:
                answer = "I don’t know based on the video."
            else:
                context = "\n\n".join(d.page_content for d in docs)

                prompt = f"""
You are a helpful AI assistant.

Use ONLY the context below to answer the question.
If the answer is not clearly present, say:
"I don’t know based on the video."

Context:
{context}

Question:
{user_question}

Answer:
"""

                answer = llm.invoke(prompt)

            st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
