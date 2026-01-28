import os
import time

# Attempt to import IPython display - handle gracefully if not available
try:
    from IPython.display import display, Image
    IPYTHON_AVAILABLE = True
except ImportError:
    IPYTHON_AVAILABLE = False
    print(" IPython not available. Images will not be displayed inline.")

# -------------------------------
# PROJECT IMPORTS
# -------------------------------
from config import CHROMA_DIR, DOCS_DIR
from document_processing import load_all_documents
from indexing_retrieval import (
    prepare_documents_for_indexing,
    create_indexes,
    initialize_retriever,
    CORPUS_PATH,
    BM25_PATH
)

# 🔹 Agentic RAG imports
# Ensure agentic_answer accepts 'user_approved' argument as discussed previously
from agentic_rag import agentic_answer 

# -------------------------------
# CHAT LOOP
# -------------------------------
def run_chat_loop():
    """Runs the interactive Agentic RAG chat session with HITL."""
    print("\n" + "=" * 60)
    print(" Starting AGENTIC maritime inspection assistant.")
    print(" Type 'exit', 'quit', or press Enter on empty line to stop.")
    print("-" * 60)

    session_id = f"chat_{int(time.time())}"
    print(f" Session ID: {session_id}")

    while True:
        try:
            q = input("\n You: ").strip()
            if q.lower() in ("exit", "quit", ""):
                print("\n Ending session. Goodbye!")
                break

            # =====================================================
            # 1️ CALL AGENTIC RAG (Initial Draft/Answer)
            # =====================================================
            result = agentic_answer(q, session_id, user_approved=False)
            
            answer = result["answer"]
            docs = result.get("context_docs", [])
            action_required = result.get("action_required", False)

            # =====================================================
            # 2️ HUMAN-IN-THE-LOOP (HITL) CHECK
            # =====================================================
            if action_required:
                print("\n" + "!" * 40)
                print("   APPROVAL REQUIRED FOR ACTION")
                print("!" * 40)
                print(f"\n AGENT PROPOSAL:\n{answer}\n")
                
                # --- INTERACTIVE PROMPT ---
                user_choice = input(" >>> Do you approve this action? (y/n): ").strip().lower()
                
                if user_choice in ['y', 'yes', 'approve']:
                    print("\n ... Executing action ...")
                    # 🔹 RE-CALL AGENT WITH APPROVAL FLAG
                    result = agentic_answer(q, session_id, user_approved=True)
                    answer = result["answer"]
                    print("\n  ACTION COMPLETED.")
                else:
                    answer = " Action cancelled by user."
                    print("\n  Action cancelled.")

            # =====================================================
            # 3️ DISPLAY FINAL ANSWER
            # =====================================================
            print("\n Assistant:\n")
            print(answer)

            # =====================================================
            # 4 IMAGE DISPLAY (Standard Logic)
            # =====================================================
            images_found = []
            if docs:
                images_found = [
                    d.metadata.get("path")
                    for d in docs
                    if d.metadata.get("kind") == "image" and d.metadata.get("path")
                ]
                images_found = [
                    ip for ip in images_found
                    if ip and os.path.exists(ip)
                ]

            if images_found:
                print("\n Referenced images in context:")
                if IPYTHON_AVAILABLE:
                    for ip in images_found:
                        try:
                            print(f" Displaying: {ip}")
                            display(Image(filename=ip, width=400))
                        except Exception as e:
                            print(f" Error displaying image {ip}: {e}")
                else:
                    for ip in images_found:
                        print(f" - Image at: {ip}")

            print(f"\n Sources retrieved: {len(docs)} documents")
            print(f" Confidence: {result.get('confidence', 'N/A')}")

        except KeyboardInterrupt:
            print("\n Exiting due to interrupt.")
            break
        except Exception as e:
            print(f"\n An error occurred: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print(" Session ended.")


# -------------------------------
# MAIN EXECUTION
# -------------------------------
if __name__ == "__main__":
    print("--- Agentic Multi-Modal RAG Application ---")

    chroma_persist_dir = str(CHROMA_DIR)

    # Check if index exists
    index_exists = (
        os.path.exists(os.path.join(chroma_persist_dir, "chroma.sqlite3")) and
        CORPUS_PATH.exists() and
        BM25_PATH.exists()
    )

    # -------------------------------
    # INGEST IF NEEDED
    # -------------------------------
    if not index_exists:
        print("\n Index not found. Running ingestion pipeline...")
        print("-" * 60)

        start_ingest_time = time.time()

        raw_docs = load_all_documents(docs_path=DOCS_DIR)
        if not raw_docs:
            print(" No documents loaded. Exiting.")
            exit()

        index_texts, index_metadatas = prepare_documents_for_indexing(raw_docs)
        if not index_texts:
            print(" No content prepared. Exiting.")
            exit()

        create_indexes(
            index_texts,
            index_metadatas,
            persist_dir=chroma_persist_dir
        )

        end_ingest_time = time.time()
        print(
            f"\n Ingestion completed in "
            f"{end_ingest_time - start_ingest_time:.2f} seconds."
        )
        print("-" * 60)

    # -------------------------------
    # INITIALIZE RETRIEVER
    # -------------------------------
    retriever_initialized = initialize_retriever(
        chroma_dir=chroma_persist_dir
    )

    if retriever_initialized:
        run_chat_loop()
    else:
        print(
            "\n Failed to initialize retriever. "
            "Check index files and configuration."
        )