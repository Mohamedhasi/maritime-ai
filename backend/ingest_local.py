# backend/ingest_local.py
import os
import fitz  # PyMuPDF
import pandas as pd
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
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ Error: GEMINI_API_KEY not found in .env.")
    exit()

# --- PATHS ---
BASE_DIR = Path(os.getcwd())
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

# --- SETTINGS ---
MIN_IMAGE_WIDTH = 250  # Ignore images narrower than this (removes icons/logos)
MIN_IMAGE_HEIGHT = 250 # Ignore images shorter than this
MIN_IMAGE_SIZE_KB = 15 # Ignore images smaller than 15KB

# --- LOAD CHECKPOINT ---
if CHECKPOINT_FILE.exists():
    with open(CHECKPOINT_FILE, "r") as f:
        cached_captions = json.load(f)
    print(f"🔄 Resuming... Loaded {len(cached_captions)} captions.")
else:
    cached_captions = {}

# --- HELPER: Image Captioning ---
def caption_image(image_path):
    if image_path.name in cached_captions:
        return cached_captions[image_path.name]

    retries = 3
    for attempt in range(retries):
        try:
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=api_key)
            
            with open(image_path, "rb") as f:
                img_data = base64.b64encode(f.read()).decode("utf-8")
            
            msg = HumanMessage(content=[
                {"type": "text", "text": "Analyze this technical image. Describe the machinery, component, or data shown in detail. Ignore generic logos."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_data}"}}
            ])
            response = llm.invoke([msg])
            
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

# --- HELPER: Excel Processing ---
def process_excel(file_path):
    """Reads Excel and converts it to a readable Markdown string."""
    text_content = ""
    try:
        xls = pd.ExcelFile(file_path)
        for sheet in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet)
            # Convert to Markdown for better LLM understanding
            markdown_table = df.to_markdown(index=False)
            text_content += f"\n\n### Sheet: {sheet}\n{markdown_table}"
        return text_content
    except Exception as e:
        print(f"   ❌ Excel error {file_path.name}: {e}")
        return ""

# --- MAIN PROCESS ---
def run_ingestion():
    all_docs = []
    # Updated Filter: Look for PDF AND XLSX
    files = [f for f in DOCS_DIR.iterdir() if f.suffix.lower() in ['.pdf', '.xlsx']]

    print(f"🚀 Starting Smart Ingestion on {len(files)} files...")

    for p in files:
        print(f"\n📄 Processing: {p.name}...")
        
        # --- CASE 1: PDF Files ---
        if p.suffix.lower() == '.pdf':
            # 1. Extract Images (With Filters)
            try:
                doc = fitz.open(p)
                saved_count = 0
                for i, page in enumerate(doc):
                    for img in page.get_images(full=True):
                        xref = img[0]
                        base = doc.extract_image(xref)
                        img_bytes = base["image"]
                        ext = base["ext"]
                        
                        # FILTER: Skip small images (Icons/Logos)
                        if len(img_bytes) < (MIN_IMAGE_SIZE_KB * 1024):
                            continue # Skip file size check
                        
                        # Optional: Check dimensions (requires PIL, skipping for raw speed/simplicity)
                        # but file size is usually a good enough proxy for "content" vs "icon"

                        img_name = f"{p.stem}_p{i+1}_{xref}.{ext}"
                        img_path = IMAGES_DIR / img_name
                        
                        with open(img_path, "wb") as f:
                            f.write(img_bytes)
                        
                        meta = {"source": p.name, "path": str(img_path), "type": "image", "page": i+1}
                        all_docs.append(Document(page_content="", metadata=meta))
                        saved_count += 1
                print(f"   ⚡ Extracted {saved_count} meaningful images (Filtered noise)")
            except Exception as e:
                print(f"   ❌ Image extraction error: {e}")

            # 2. Extract Text
            try:
                elements = partition_pdf(filename=str(p), strategy="fast")
                text = "\n".join([str(el) for el in elements if "Text" in str(type(el))])
                if text.strip():
                    all_docs.append(Document(page_content=text, metadata={"source": p.name, "path": str(p), "type": "text"}))
            except Exception as e:
                print(f"   ❌ Text extraction error: {e}")

        # --- CASE 2: Excel Files (New!) ---
        elif p.suffix.lower() == '.xlsx':
            excel_text = process_excel(p)
            if excel_text:
                all_docs.append(Document(page_content=excel_text, metadata={"source": p.name, "path": str(p), "type": "text"}))
                print(f"   📊 Processed Excel file.")

    # --- INDEXING ---
    print(f"\n👁️ Processing & Captioning {len([d for d in all_docs if d.metadata.get('type') == 'image'])} images...")
    
    final_texts = []
    final_metadatas = []
    
    # Split Text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    text_docs = [d for d in all_docs if d.metadata.get('type') == 'text']
    text_chunks = text_splitter.split_documents(text_docs)
    
    for chunk in text_chunks:
        final_texts.append(chunk.page_content)
        final_metadatas.append(chunk.metadata)

    # Caption Images
    image_docs = [d for d in all_docs if d.metadata.get('type') == 'image']
    for i, img in enumerate(image_docs):
        path = Path(img.metadata['path'])
        if path.name not in cached_captions:
            print(f"   [{i+1}/{len(image_docs)}] Captioning: {path.name}")
            time.sleep(4) 
        
        caption = caption_image(path)
        final_texts.append(f"[IMAGE CAPTION] {caption}")
        final_metadatas.append(img.metadata)

    # Save to Chroma & BM25
    print("\n💾 Saving Indexes locally...")
    embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Delete old DB to prevent duplicates
    if os.path.exists(CHROMA_DIR):
        import shutil
        shutil.rmtree(CHROMA_DIR)
        
    Chroma.from_texts(texts=final_texts, embedding=embedder, metadatas=final_metadatas, persist_directory=str(CHROMA_DIR))

    tokenized = [d.lower().split() for d in final_texts]
    with open(BM25_PATH, "wb") as f: pickle.dump(BM25Okapi(tokenized), f)
    with open(CORPUS_PATH, "wb") as f: pickle.dump({"texts": final_texts, "metadatas": final_metadatas}, f)

    print("✅ Ingestion Complete! Excel files included & Icons filtered.")

if __name__ == "__main__":
    run_ingestion()