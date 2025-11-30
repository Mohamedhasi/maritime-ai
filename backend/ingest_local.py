# backend/ingest_local.py
import os
import fitz  # PyMuPDF
from pathlib import Path
from unstructured.partition.pdf import partition_pdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import pickle
import time
import base64
import json
from dotenv import load_dotenv

# --- LOAD ENV & CONFIG ---
load_dotenv() # Load GEMINI_API_KEY from .env
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ Error: GEMINI_API_KEY not found in .env")
    exit()

# --- PATHS (Relative to this script) ---
BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / 'docs'
IMAGES_DIR = BASE_DIR / 'docs' / 'images'
DB_DIR = BASE_DIR / 'db'
CHROMA_DIR = DB_DIR / "chroma_multimodal"
BM25_PATH = DB_DIR / "bm25_index.pkl"
CORPUS_PATH = DB_DIR / "corpus_data.pkl"
CHECKPOINT_FILE = BASE_DIR / "captions_checkpoint.json"

# Ensure directories
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
DB_DIR.mkdir(parents=True, exist_ok=True)

# --- LOAD CHECKPOINT ---
if CHECKPOINT_FILE.exists():
    with open(CHECKPOINT_FILE, "r") as f:
        cached_captions = json.load(f)
    print(f"🔄 Resuming... Loaded {len(cached_captions)} captions from checkpoint.")
else:
    cached_captions = {}

# --- HELPER: Image Captioning ---
def caption_image(image_path):
    if image_path.name in cached_captions:
        return cached_captions[image_path.name]

    retries = 3
    for attempt in range(retries):
        try:
            # Use Flash-Lite or Flash 1.5
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", google_api_key=api_key)
            
            with open(image_path, "rb") as f:
                img_data = base64.b64encode(f.read()).decode("utf-8")
            
            msg = HumanMessage(content=[
                {"type": "text", "text": "Describe this maritime technical image in detail. Mention machinery, parts, or data."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_data}"}}
            ])
            response = llm.invoke([msg])
            
            # Save & Cache
            cached_captions[image_path.name] = response.content
            with open(CHECKPOINT_FILE, "w") as f:
                json.dump(cached_captions, f)
                
            return response.content

        except Exception as e:
            if "429" in str(e):
                print(f"   ⏳ Rate Limit. Waiting 20s...")
                time.sleep(20)
            else:
                print(f"   ⚠️ Error captioning {image_path.name}: {e}")
                return "Caption failed"
    return "Caption failed"

# --- MAIN PROCESS ---
def run_ingestion():
    all_docs = []
    files = [f for f in DOCS_DIR.iterdir() if f.suffix.lower() == '.pdf']

    print(f"🚀 Starting Local Hybrid Ingestion on {len(files)} files...")

    for p in files:
        print(f"\n📄 Processing: {p.name}...")
        
        # 1. Extract Images (PyMuPDF)
        try:
            doc = fitz.open(p)
            for i, page in enumerate(doc):
                for img in page.get_images(full=True):
                    xref = img[0]
                    base = doc.extract_image(xref)
                    img_name = f"{p.stem}_p{i+1}_{xref}.{base['ext']}"
                    img_path = IMAGES_DIR / img_name
                    
                    with open(img_path, "wb") as f:
                        f.write(base["image"])
                    
                    meta = {"source": p.name, "path": str(img_path), "type": "image", "page": i+1}
                    all_docs.append(Document(page_content="", metadata=meta))
        except Exception as e:
            print(f"   ❌ Image extraction error: {e}")

        # 2. Extract Text (Unstructured Fast)
        try:
            elements = partition_pdf(filename=str(p), strategy="fast")
            text = "\n".join([str(el) for el in elements if "Text" in str(type(el))])
            if text.strip():
                all_docs.append(Document(page_content=text, metadata={"source": p.name, "path": str(p), "type": "text"}))
        except Exception as e:
            print(f"   ❌ Text extraction error: {e}")

    # --- INDEXING ---
    print(f"\n👁️ Processing & Captioning {len([d for d in all_docs if d.metadata['type'] == 'image'])} images...")
    
    final_texts = []
    final_metadatas = []
    
    # Split Text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    text_docs = [d for d in all_docs if d.metadata['type'] == 'text']
    text_chunks = text_splitter.split_documents(text_docs)
    
    for chunk in text_chunks:
        final_texts.append(chunk.page_content)
        final_metadatas.append(chunk.metadata)

    # Caption Images
    image_docs = [d for d in all_docs if d.metadata['type'] == 'image']
    for i, img in enumerate(image_docs):
        path = Path(img.metadata['path'])
        if path.name not in cached_captions:
            print(f"   [{i+1}/{len(image_docs)}] Captioning: {path.name}")
            time.sleep(4) # Safety delay
        
        caption = caption_image(path)
        final_texts.append(f"[IMAGE CAPTION] {caption}")
        final_metadatas.append(img.metadata)

    # Save to Chroma & BM25
    print("\n💾 Saving Indexes locally...")
    embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    Chroma.from_texts(texts=final_texts, embedding=embedder, metadatas=final_metadatas, persist_directory=str(CHROMA_DIR))

    tokenized = [d.lower().split() for d in final_texts]
    with open(BM25_PATH, "wb") as f: pickle.dump(BM25Okapi(tokenized), f)
    with open(CORPUS_PATH, "wb") as f: pickle.dump({"texts": final_texts, "metadatas": final_metadatas}, f)

    print("✅ Ingestion Complete! You can now run 'python main.py'")

if __name__ == "__main__":
    run_ingestion()