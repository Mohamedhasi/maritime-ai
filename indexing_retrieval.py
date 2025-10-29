# indexing_retrieval.py
import os
import time
from typing import List, Dict, Any, Tuple
from pathlib import Path
import pickle # For saving/loading BM25

# LangChain & SentenceTransformers
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Sparse & Reranking
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

# Imports from other project files
from config import (
    llm, CHROMA_DIR, DB_DIR, EMBEDDING_MODEL_NAME, RERANKER_MODEL_NAME,
    CHUNK_SIZE, CHUNK_OVERLAP
)

# --- Define path for saving/loading BM25 index ---
BM25_PATH = DB_DIR / "bm25_index.pkl"
CORPUS_PATH = DB_DIR / "corpus_data.pkl" # To save texts/metadatas

# --- Image Captioning ---
def caption_image_with_gemini(image_path: str, max_tokens=256) -> str:
    """Captions an image using the pre-initialized LLM (from config)."""
    if not os.path.exists(image_path):
        print(f"  ⚠️ Image not found for captioning: {image_path}")
        return "Image not found"

    # print(f"  > Captioning image: {Path(image_path).name}") # Verbose logging
    # This function now expects the multi-modal message format
    import base64
    from langchain_core.messages import HumanMessage
    try:
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        message = HumanMessage(
            content=[
                {"type": "text", "text": "Describe this maritime inspection image in detail (1-2 sentences). List key visible objects, equipment, or potential defects."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}}, # Assume PNG or let model figure out
            ]
        )
        response = llm.invoke([message]) # llm is imported from config
        text = response.content if hasattr(response, "content") else str(response)
        return text.strip()

    except Exception as e:
        print(f"  ❌ Captioning failed for {image_path}: {e}")
        # Log the exception details if needed
        # import traceback
        # traceback.print_exc()
        return "Captioning failed"


# --- Content Preparation ---
def prepare_documents_for_indexing(all_docs: List[Document]) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Splits text, captions images, and prepares lists for indexing."""
    print("\n✨ Preparing documents for indexing...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    # Separate based on 'type' metadata added during loading
    text_docs = [d for d in all_docs if d.metadata.get("type") == "text"]
    image_docs = [d for d in all_docs if d.metadata.get("type") == "image"]
    print(f"  > Found {len(text_docs)} text sections and {len(image_docs)} image references.")

    # 1. Split text documents
    chunks = []
    if text_docs:
        chunks = splitter.split_documents(text_docs)
        print(f"  > Split text into {len(chunks)} chunks.")
    else:
        print("  > No text documents found to split.")

    # 2. Caption images
    captions_data = []
    if image_docs:
        print(f"  > Generating captions for {len(image_docs)} images...")
        start_caption_time = time.time()
        for i, img_doc in enumerate(image_docs):
            img_path = img_doc.metadata.get("path")
            if img_path and os.path.exists(img_path):
                 print(f"    - Captioning image {i+1}/{len(image_docs)}: {Path(img_path).name}")
                 caption = caption_image_with_gemini(img_path)
                 captions_data.append({
                     "image_path": img_path,
                     "caption": caption if caption else "[Captioning Error]", # Ensure caption is not None
                     "source_doc": img_doc.metadata.get("source", "Unknown Source")
                 })
                 time.sleep(1.1) # Increased delay for safety with API limits
            else:
                 print(f"  ⚠️ Skipping image doc with missing or invalid path: {img_path}")
        end_caption_time = time.time()
        print(f"  > Finished generating {len(captions_data)} captions in {end_caption_time - start_caption_time:.2f} seconds.")
    else:
        print("  > No image documents found to caption.")

    # 3. Combine chunks and captions for indexing
    index_texts = []
    index_metadatas = []

    # Add text chunks
    for chunk in chunks:
        meta = chunk.metadata.copy()
        meta["kind"] = "text" # Consistent identifier
        index_texts.append(chunk.page_content)
        index_metadatas.append(meta)

    # Add image captions
    for cap_data in captions_data:
        # Text to be embedded for images IS the caption
        text = f"[IMAGE CAPTION] {cap_data['caption']}"
        meta = {
            "kind": "image", # Consistent identifier
            "source": cap_data["source_doc"],
            "path": cap_data["image_path"] # Store original image path
        }
        index_texts.append(text)
        index_metadatas.append(meta)

    print(f"✅ Prepared {len(index_texts)} total items (texts + captions) for indexing.")
    return index_texts, index_metadatas

# --- Indexing ---
def create_indexes(texts: List[str], metadatas: List[Dict[str, Any]], persist_dir: str = str(CHROMA_DIR)):
    """Creates and persists ChromaDB and BM25 index."""
    print("\n💾 Creating and saving indexes...")
    vector_db = None
    bm25 = None

    # 1. ChromaDB (Dense Index)
    print(f"  > Creating ChromaDB vector store at {persist_dir}...")
    try:
        # Ensure directory exists just before creation
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        embedder = SentenceTransformerEmbeddings(model_name=f"sentence-transformers/{EMBEDDING_MODEL_NAME}")
        vector_db = Chroma.from_texts(
            texts=texts,
            embedding=embedder,
            metadatas=metadatas,
            persist_directory=persist_dir
        )
        print(f"    ✅ ChromaDB created and persisted successfully ({vector_db._collection.count()} items).")
    except Exception as e:
        print(f"  ❌ Failed to create ChromaDB: {e}")
        # Consider re-raising the exception if this is critical
        # raise

    # 2. BM25 (Sparse Index) & Saving Corpus Data
    print("  > Preparing BM25 index and saving corpus...")
    try:
        # Lowercase for potentially better BM25 matching
        tokenized_corpus = [doc.lower().split() for doc in texts]
        bm25 = BM25Okapi(tokenized_corpus)
        # Save BM25 object and the corpus data (needed for re-initialization and lookups)
        with open(BM25_PATH, "wb") as f_bm25, open(CORPUS_PATH, "wb") as f_corpus:
             pickle.dump(bm25, f_bm25)
             pickle.dump({"texts": texts, "metadatas": metadatas}, f_corpus)
        print(f"    ✅ BM25 index prepared and saved to {BM25_PATH}")
        print(f"    ✅ Corpus data saved to {CORPUS_PATH}")
    except Exception as e:
        print(f"  ❌ Failed to prepare/save BM25 or corpus: {e}")
        # Consider re-raising
        # raise

    print("✅ Index creation finished.")
    return vector_db, bm25

# --- Retrieval ---
# Global variables for retriever components (lazy loaded)
vector_db_client: Chroma = None
bm25_index: BM25Okapi = None
cross_encoder_model: CrossEncoder = None
corpus_texts: List[str] = []
corpus_metadatas: List[Dict[str, Any]] = []

def initialize_retriever(chroma_dir: str = str(CHROMA_DIR)):
    """Loads indexes and initializes retriever components from disk."""
    global vector_db_client, bm25_index, cross_encoder_model, corpus_texts, corpus_metadatas
    print("\n🔍 Initializing retriever components from disk...")
    success = True

    # Load Corpus Data first (needed for BM25 and lookups)
    try:
         if CORPUS_PATH.exists():
              print(f"  > Loading corpus data from {CORPUS_PATH}...")
              with open(CORPUS_PATH, "rb") as f:
                   corpus_data = pickle.load(f)
                   corpus_texts = corpus_data["texts"]
                   corpus_metadatas = corpus_data["metadatas"]
                   print(f"    ✅ Corpus data loaded ({len(corpus_texts)} items).")
         else:
              print(f"  ❌ Corpus data file not found at {CORPUS_PATH}. Cannot initialize BM25 or perform lookups.")
              corpus_texts = []
              corpus_metadatas = []
              success = False # BM25 depends on this
    except Exception as e:
         print(f"  ❌ Failed to load corpus data: {e}")
         success = False

    # Load ChromaDB
    try:
        if Path(chroma_dir).exists() and (Path(chroma_dir) / "chroma.sqlite3").exists():
            print(f"  > Loading ChromaDB from {chroma_dir}...")
            embedder = SentenceTransformerEmbeddings(model_name=f"sentence-transformers/{EMBEDDING_MODEL_NAME}")
            vector_db_client = Chroma(persist_directory=chroma_dir, embedding_function=embedder)
            # Verify collection count matches loaded corpus
            chroma_count = vector_db_client._collection.count()
            if chroma_count == len(corpus_texts):
                 print(f"    ✅ ChromaDB loaded ({chroma_count} items).")
            else:
                 print(f"    ⚠️ Warning: ChromaDB count ({chroma_count}) differs from loaded corpus ({len(corpus_texts)}). Index might be inconsistent.")
                 # Decide how to handle inconsistency - perhaps rebuild? For now, continue.
        else:
             print(f"  ❌ ChromaDB persistence directory not found or invalid at {chroma_dir}.")
             success = False
    except Exception as e:
        print(f"  ❌ Failed to load ChromaDB: {e}")
        success = False

    # Load BM25 Index
    if bm25_index is None: # Only load if not already in memory
         if BM25_PATH.exists():
              try:
                   print(f"  > Loading BM25 index from {BM25_PATH}...")
                   with open(BM25_PATH, "rb") as f:
                        bm25_index = pickle.load(f)
                   print("    ✅ BM25 index loaded.")
              except Exception as e:
                   print(f"  ❌ Failed to load BM25 index: {e}")
                   success = False
         elif corpus_texts: # If corpus loaded but no saved index, try re-initializing
             print("  ⚠️ BM25 index file not found, re-initializing from loaded corpus...")
             try:
                 tokenized_corpus = [doc.lower().split() for doc in corpus_texts]
                 bm25_index = BM25Okapi(tokenized_corpus)
                 print("    ✅ BM25 index re-initialized.")
             except Exception as e:
                 print(f"    ❌ Failed to re-initialize BM25: {e}")
                 success = False
         else:
             print("  ❌ Cannot load or initialize BM25 index: BM25 file and corpus data missing.")
             success = False


    # Load CrossEncoder
    if cross_encoder_model is None: # Only load if not already in memory
        try:
            print(f"  > Loading CrossEncoder model ({RERANKER_MODEL_NAME})...")
            # Ensure transformers library is installed (`pip install transformers`)
            # SentenceTransformers library usually handles this dependency.
            cross_encoder_model = CrossEncoder(RERANKER_MODEL_NAME)
            print("    ✅ CrossEncoder loaded.")
        except Exception as e:
            print(f"  ❌ Failed to load CrossEncoder: {e}")
            print("     Make sure 'sentence-transformers' and its dependencies are installed correctly.")
            success = False

    if success:
        print("✅ Retriever initialization finished successfully.")
    else:
        print("❌ Retriever initialization failed. Check previous errors.")

    return success # Return status


def hybrid_retrieve(query: str, top_k: int = 8) -> List[Dict[str, Any]]:
    """Performs hybrid search (BM25 + Chroma) and reranks with CrossEncoder."""
    if not vector_db_client or not bm25_index or not cross_encoder_model or not corpus_texts:
        print("  ⚠️ Retriever components not fully initialized. Attempting initialization...")
        initialized = initialize_retriever()
        if not initialized:
             print("  ❌ Retrieval failed due to initialization errors.")
             return []

    print(f"\n🔍 Retrieving documents for query: '{query}'")
    start_time = time.time()

    # 1. Sparse Retrieval (BM25)
    query_tokens = query.lower().split()
    try:
        bm25_scores = bm25_index.get_scores(query_tokens)
        # Get indices sorted by score, highest first
        top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k]
        print(f"  > BM25 retrieved {len(top_bm25_indices)} candidates.")
    except Exception as e:
        print(f"  ❌ Error during BM25 retrieval: {e}")
        top_bm25_indices = []

    # 2. Dense Retrieval (Chroma)
    try:
        # Retrieve Documents with scores
        dense_results_docs = vector_db_client.similarity_search_with_score(query, k=top_k)
        # Map Chroma Documents back to indices in our corpus_texts/corpus_metadatas lists
        dense_indices_map = {i: score for doc, score in dense_results_docs for i, (text, meta) in enumerate(zip(corpus_texts, corpus_metadatas)) if text == doc.page_content and meta == doc.metadata}
        top_dense_indices = list(dense_indices_map.keys())
        print(f"  > Chroma retrieved {len(top_dense_indices)} candidates.")
    except Exception as e:
        print(f"  ❌ Error during Chroma retrieval: {e}")
        top_dense_indices = []

    # 3. Combine and Deduplicate Candidate Indices
    candidate_indices = list(dict.fromkeys(top_bm25_indices + top_dense_indices))
    print(f"  > Combined unique candidates: {len(candidate_indices)}")

    # 4. Rerank with CrossEncoder
    if not candidate_indices:
        print("  > No candidates found from either retriever.")
        return []

    candidate_texts_for_rerank = [corpus_texts[i] for i in candidate_indices]
    rerank_pairs = [(query, text) for text in candidate_texts_for_rerank]

    try:
        print(f"  > Reranking {len(rerank_pairs)} candidates with CrossEncoder...")
        rerank_scores = cross_encoder_model.predict(rerank_pairs, show_progress_bar=False) # Disable progress bar for cleaner logs
        # Create a list of tuples: (original_corpus_index, rerank_score)
        scored_indices = list(zip(candidate_indices, rerank_scores))
        # Sort by score descending
        reranked_scored_indices = sorted(scored_indices, key=lambda item: item[1], reverse=True)
        # Get the top_k indices after reranking
        final_indices = [idx for idx, score in reranked_scored_indices[:top_k]]
        print(f"    > Reranking complete. Top {len(final_indices)} selected.")
    except Exception as e:
        print(f"  ❌ Error during reranking: {e}")
        # Fallback: return combined results without reranking? Or just BM25?
        # For simplicity, return empty on rerank error. Could be more robust.
        return []


    # 5. Format final results
    final_results = []
    for corpus_idx in final_indices:
         # Find the score associated with this index from the reranked list
         score = 0.0
         for idx, s in reranked_scored_indices:
              if idx == corpus_idx:
                   score = float(s)
                   break
         final_results.append({
             "text": corpus_texts[corpus_idx],
             "metadata": corpus_metadatas[corpus_idx],
             "score": score
         })

    end_time = time.time()
    print(f"✅ Retrieval finished in {end_time - start_time:.2f} seconds. Returning {len(final_results)} documents.")
    return final_results