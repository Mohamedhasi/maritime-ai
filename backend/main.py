# main.py
import os
import time
from typing import List

# Attempt to import IPython display - handle gracefully if not available
try:
    from IPython.display import display, Image
    IPYTHON_AVAILABLE = True
except ImportError:
    IPYTHON_AVAILABLE = False
    print(" IPython not available. Images will not be displayed inline.")

# Import project functions and variables
from config import CHROMA_DIR, DOCS_DIR # Use config variables
from document_processing import load_all_documents
from indexing_retrieval import (
    prepare_documents_for_indexing, create_indexes, initialize_retriever,
    corpus_texts, # Need corpus_texts if re-initializing BM25
    CORPUS_PATH,
    BM25_PATH
)
from rag_chain import answer_with_chain

def run_chat_loop():
    """Runs the interactive chat session."""
    print("\n" + "=" * 60)
    print(" Starting interactive maritime inspection assistant.")
    print("     Type 'exit', 'quit', or press Enter on an empty line to end.")
    print("-" * 60)

    session_id = f"chat_{int(time.time())}" # Unique session ID per run
    print(f"   Session ID: {session_id}")

    while True:
        try:
            q = input("\n You: ")
            if q.strip().lower() in ("exit", "quit", ""):
                print("\n Ending session. Goodbye!")
                break

            # Call the main chain function
            ans, docs = answer_with_chain(q, session_id=session_id)

            print("\n Assistant:\n", ans)

            # --- Image Display Logic ---
            images_found_in_context = []
            if docs:
                 images_found_in_context = [
                     d.metadata.get("path") # Path stored during indexing ('kind'='image')
                     for d in docs
                     if d.metadata.get("kind") == "image" and d.metadata.get("path")
                 ]
                 images_found_in_context = [ip for ip in images_found_in_context if ip and os.path.exists(ip)] # Filter None and check existence


            if images_found_in_context:
                print("\n Referenced images in retrieved context:")
                if IPYTHON_AVAILABLE:
                    for ip in images_found_in_context:
                        try:
                            print(f"   Displaying: {ip}")
                            display(Image(filename=ip, width=400)) # Adjust width as needed
                        except Exception as e:
                            print(f"    Error displaying image {ip}: {e}")
                else:
                    for ip in images_found_in_context:
                         print(f"   - Image at: {ip}") # Print path if IPython not available
            # --- End Image Display ---

            print(f"\n Sources retrieved for context: {len(docs)} documents")
            # Optional: Print source filenames
            # if docs:
            #     sources = sorted(list(set(d.metadata.get("source", "Unknown") for d in docs)))
            #     print(f"   Sources: {', '.join(sources)}")

        except KeyboardInterrupt: # Allow Ctrl+C to exit gracefully
             print("\n Exiting due to interrupt.")
             break
        except Exception as e:
            print(f"\n An error occurred in the chat loop: {e}")
            import traceback
            traceback.print_exc() # Show full error for debugging

    print("\n" + "=" * 60)
    print("Session ended.")

# --- Main Execution Block ---
if __name__ == "__main__":
    print("--- Multi-Modal RAG Application ---")

    # --- Check if Index Exists or Needs Building ---
    chroma_persist_dir = str(CHROMA_DIR)
    # Check for a key Chroma file and the corpus data file
    index_exists = (
        os.path.exists(os.path.join(chroma_persist_dir, "chroma.sqlite3")) and
        CORPUS_PATH.exists() and
        BM25_PATH.exists()
    )

    if not index_exists:
        print("\n Index files not found. Running the full ingestion pipeline...")
        print("-" * 60)
        start_ingest_time = time.time()

        # 1. Load documents
        raw_docs = load_all_documents(docs_path=DOCS_DIR) # Use path from config

        if not raw_docs:
             print(" No documents loaded. Exiting.")
             exit()

        # 2. Prepare for indexing (split, caption)
        index_texts, index_metadatas = prepare_documents_for_indexing(raw_docs)

        if not index_texts:
             print(" No content prepared for indexing after processing documents. Exiting.")
             exit()

        # 3. Create and save indexes (Chroma + BM25 + Corpus)
        vector_db, bm25 = create_indexes(index_texts, index_metadatas, persist_dir=chroma_persist_dir)

        end_ingest_time = time.time()
        print(f"\n Ingestion pipeline completed in {end_ingest_time - start_ingest_time:.2f} seconds.")
        print("-" * 60)
        # Initialization will happen below

    # 4. Initialize retriever components (loads from disk)
    retriever_initialized = initialize_retriever(chroma_dir=chroma_persist_dir)

    if retriever_initialized:
        # Start the chat loop only if retriever is ready
        run_chat_loop()
    else:
        print("\n Failed to initialize retriever. Cannot start chat loop. Please check errors.")







#questions
#List the mandatory pre-inspection checks for a vessel.#
#Summarize the section on 'Ballast Water Management
#What is the definition of a 'Non-Conformity'
