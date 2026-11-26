import os
import time
import warnings
import traceback
from dotenv import load_dotenv

# Mute LangChain deprecation warnings for a clean console output
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

DATA_DIR = os.getenv("DATA_DIR", "./data")
DB_DIR = os.getenv("DB_DIR", "./faiss_db")  # Renamed directory for clarity

def run_ingestion():
    print("--- Starting Universal Document Ingestion Pipeline ---")

    # NOTE: ingestion only uses local HuggingFace embeddings - it never calls
    # Gemini/OpenRouter/Groq/any LLM API, so no LLM API key is required here.

    if not os.path.exists(DATA_DIR):
        try:
            os.makedirs(DATA_DIR)
            print(f"[!] Created '{DATA_DIR}' directory. Place files there and rerun.")
        except Exception as e:
            print(f"[CRITICAL] Failed to create data directory: {e}")
        return

    raw_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    print(f"[*] Scanning '{DATA_DIR}' for knowledge assets...")
    try:
        files = os.listdir(DATA_DIR)
    except Exception as e:
        print(f"[CRITICAL] Failed to read directory '{DATA_DIR}': {e}")
        return

    for filename in files:
        file_path = os.path.join(DATA_DIR, filename)
        if os.path.isdir(file_path):
            continue

        # --- PDF PROCESSING ---
        if filename.lower().endswith('.pdf'):
            print(f"[+] Processing PDF: {filename}")
            try:
                loader = PyPDFLoader(file_path)
                docs = loader.load()
                chunks = text_splitter.split_documents(docs)
                raw_chunks.extend(chunks)
            except Exception as e:
                print(f"[FILE ERROR] Failed to process PDF '{filename}': {str(e)[:150]}. Skipping.")
                continue

        # --- CSV PROCESSING ---
        elif filename.lower().endswith('.csv'):
            print(f"[+] Processing CSV: {filename}")
            try:
                try:
                    loader = CSVLoader(file_path=file_path, source_column="question")
                    docs = loader.load()
                except Exception:
                    loader = CSVLoader(file_path=file_path)
                    docs = loader.load()
                raw_chunks.extend(docs)
            except Exception as e:
                print(f"[FILE ERROR] Failed to process CSV '{filename}': {str(e)[:150]}. Skipping.")
                continue

    if not raw_chunks:
        print(f"[!] No valid data fragments found inside '{DATA_DIR}'.")
        return

    all_chunks = [doc for doc in raw_chunks if doc.page_content and doc.page_content.strip()]
    print(f"[*] Total compiled semantic fragments to vectorize: {len(all_chunks)}")

    # 3. Safe Embeddings Engine Setup (local model - runs on your machine, no external API calls)
    print("[*] Initializing HuggingFace embedding engine...")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    print("[*] Processing embeddings in safe batches...")
    BATCH_SIZE = 25
    vector_store = None

    # 4. Safe Vectorization Queue
    for i in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[i:i + BATCH_SIZE]
        current_batch_num = (i // BATCH_SIZE) + 1
        total_batches = (len(all_chunks) + BATCH_SIZE - 1) // BATCH_SIZE

        print(f"    -> Vectorizing batch {current_batch_num}/{total_batches}... ({len(batch)} chunks)")

        max_retries = 3
        success = False

        for attempt in range(max_retries):
            try:
                # We build the vector store or extend it step by step
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embeddings)
                else:
                    vector_store.add_documents(batch)
                success = True
                break
            except Exception as e:
                print(f"    [!] Processing error on attempt {attempt + 1}: {str(e)[:100]}")
                time.sleep(5 * (attempt + 1))

        if not success:
            print(f"    [BATCH ERROR] Batch {current_batch_num} failed completely. Skipping batch.")

        # NOTE: embeddings run locally via HuggingFace, not a rate-limited external API,
        # so there's no need to sleep between batches here.

    # Save the local index safely to disk
    if vector_store:
        try:
            print(f"[*] Saving vector database locally to '{DB_DIR}'...")
            vector_store.save_local(DB_DIR)
            print(f"[==>] Complete! Database saved safely inside '{DB_DIR}'.")
        except Exception as e:
            print(f"[CRITICAL] Failed to save database index to disk: {e}")
    else:
        print("No documents were successfully vectorized.")

if __name__ == "__main__":
    try:
        run_ingestion()
    except KeyboardInterrupt:
        print("\n- Pipeline processing paused and canceled cleanly by user.")
    except Exception as fatal_error:
        print(f"\n- [CRITICAL UNCAUGHT EXCEPTION]: {fatal_error}")
        traceback.print_exc()