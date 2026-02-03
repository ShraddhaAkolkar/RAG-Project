from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_openai import OpenAIEmbeddings, OpenAI

from config import (
    DOCUMENTS_DIR,
    VECTOR_DB_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    NUM_RETRIEVED_DOCS,
    TEMPERATURE,
    MODEL_NAME,
    OPENAI_API_KEY
)

def load_documents(directory):
    """Load all PDF documents from the specified directory."""
    documents = []
    if not os.path.exists(directory):
        print(f"Error: Directory '{directory}' does not exist!")
        return documents
    
    pdf_files = [f for f in os.listdir(directory) if f.endswith('.pdf')]
    if not pdf_files:
        print(f"No PDF files found in '{directory}'")
        return documents
    
    print(f"Found {len(pdf_files)} PDF file(s)")
    for filename in pdf_files:
        file_path = os.path.join(directory, filename)
        print(f"Loading: {filename}")
        try:
            loader = PyPDFLoader(file_path)
            loaded_docs = loader.load()
            documents.extend(loaded_docs)
            print(f"  ✓ Loaded {len(loaded_docs)} pages")
        except Exception as e:
            print(f"  ✗ Error loading {filename}: {str(e)}")
    
    print(f"\nTotal documents loaded: {len(documents)} pages")
    return documents

def split_documents(documents):
    """Split documents into smaller chunks for better retrieval."""
    print("\nSplitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")
    return chunks

def create_vector_store(chunks):
    """Create a vector database from document chunks."""
    print("\nCreating vector database...")
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not found in .env file!")
    
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_DIR
    )
    print(f"✓ Vector database created in '{VECTOR_DB_DIR}'")
    return vectorstore

def load_vector_store():
    """Load existing vector database if it exists."""
    if os.path.exists(VECTOR_DB_DIR) and os.listdir(VECTOR_DB_DIR):
        print(f"Loading existing vector database from '{VECTOR_DB_DIR}'...")
        embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
        vectorstore = Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        print("✓ Vector database loaded")
        return vectorstore
    return None

def create_qa_chain(vectorstore):
    """Create a question-answering chain."""
    print("\nSetting up Q&A chain...")
    llm = OpenAI(
        openai_api_key=OPENAI_API_KEY,
        temperature=TEMPERATURE,
        model_name=MODEL_NAME
    )
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": NUM_RETRIEVED_DOCS}
        ),
        return_source_documents=True
    )
    print("✓ Q&A chain ready")
    return qa_chain

def ask_question(qa_chain, question):
    """Ask a question and get an answer."""
    print(f"\nQuestion: {question}")
    print("Searching documents...")
    try:
        result = qa_chain({"query": question})
        return {
            "answer": result["result"],
            "sources": result.get("source_documents", [])
        }
    except Exception as e:
        return {
            "answer": f"Error: {str(e)}",
            "sources": []
        }

def main():
    """Main function to initialize and run the Q&A system."""
    print("=" * 60)
    print("🌾 Agri Crop Management Q&A System")
    print("=" * 60)
    
    vectorstore = load_vector_store()
    if vectorstore is None:
        print("\nNo existing database found. Creating new one...")
        documents = load_documents(DOCUMENTS_DIR)
        if not documents:
            print("No documents found! Please add PDF files to the 'documents' folder.")
            return
        chunks = split_documents(documents)
        vectorstore = create_vector_store(chunks)
    
    qa_chain = create_qa_chain(vectorstore)
    
    print("\n" + "=" * 60)
    print("System ready! Ask your questions (type 'quit' to exit)")
    print("=" * 60)
    
    while True:
        question = input("\n👤 Your question: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        if not question:
            print("Please enter a question.")
            continue
        
        result = ask_question(qa_chain, question)
        print("\n" + "-" * 60)
        print("🤖 Answer:")
        print("-" * 60)
        print(result["answer"])
        
        if result["sources"]:
            print("\n" + "-" * 60)
            print("📚 Sources:")
            print("-" * 60)
            for i, source in enumerate(result["sources"][:3], 1):
                page = source.metadata.get('page', 'N/A')
                source_name = source.metadata.get('source', 'Unknown')
                print(f"{i}. Page {page} from {os.path.basename(source_name)}")
        print("\n" + "=" * 60)

if __name__ == "__main__":
    main()