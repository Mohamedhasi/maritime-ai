# config.py
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

print("Loading configuration...")

# Load environment variables from .env file
load_dotenv()

# --- API Keys & Paths ---
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError(" Set GEMINI_API_KEY in .env before running")
print(" Google API Key loaded.")

# Paths to external tools (provide defaults or load from .env)
POPPLER_PATH = os.getenv("POPPLER_PATH") # Let pdf2image find it if None
TESSERACT_PATH = os.getenv("TESSERACT_PATH") # Let pytesseract find it if None

# Set TESSERACT_CMD environment variable if path is provided
if TESSERACT_PATH and os.path.exists(TESSERACT_PATH):
    # This is often needed for pytesseract on Windows
    # If using pytesseract directly, might need: pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
    print(f" Tesseract path set: {TESSERACT_PATH}")
else:
    print(" Tesseract path not set in .env or invalid, relying on system PATH.")

# Note: POPPLER_PATH is passed directly to convert_from_path, no env var needed usually.
if POPPLER_PATH and os.path.exists(POPPLER_PATH):
     print(f" Poppler path set: {POPPLER_PATH}")
else:
     print(" Poppler path not set in .env or invalid, relying on system PATH.")


# --- Project Directories ---
PROJECT_ROOT = Path(__file__).resolve().parent # Assumes config.py is in the root
DOCS_DIR = PROJECT_ROOT / "docs"
IMAGES_DIR = DOCS_DIR / "images" # Changed from DOCS_DIR / "images" to avoid nesting conflict
DB_DIR = PROJECT_ROOT / "db"
CHROMA_DIR = DB_DIR / "chroma_multimodal" # Specific directory for this DB

# Ensure directories exist
DOCS_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
DB_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
print(f" Project directories ensured: Docs={DOCS_DIR}, Images={IMAGES_DIR}, DB={CHROMA_DIR}")

# --- LLM Initialization ---
# Use the model name confirmed to work (vision capable)
LLM_MODEL_NAME = "gemini-2.0-flash" # Needs to be a vision model
try:
    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL_NAME,
        temperature=0.2,
        google_api_key=GOOGLE_API_KEY,
        max_output_tokens=256
    )
    print(f" LLM initialized with model: {LLM_MODEL_NAME}")
except Exception as e:
    print(f" Failed to initialize LLM: {e}")
    raise

# --- Embedding Model ---
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
print(f" Using embedding model: {EMBEDDING_MODEL_NAME}")

# --- Reranker Model ---
RERANKER_MODEL_NAME = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
print(f" Using reranker model: {RERANKER_MODEL_NAME}")

# --- Other Constants ---
SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".xlsx", ".txt"]
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
# Timeout for OCR processing in seconds
OCR_TIMEOUT = 120 # Increased timeout

print(" Configuration loaded successfully.")
