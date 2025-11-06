# Multi-Modal RAG with Gemini and LangChain

This project implements a Retrieval-Augmented Generation (RAG) system capable of processing documents containing text, tables, and images. It uses Google's Gemini Pro model (via LangChain) for multi-modal understanding and response generation, ChromaDB for vector storage, BM25 for sparse retrieval, and a CrossEncoder for reranking.

##  Features

* **Multi-Modal Ingestion:** Processes PDFs, DOCX, XLSX, and TXT files.
* **Smart PDF Handling:** Uses standard text extraction for digital PDFs and falls back to OCR (Tesseract) for scanned PDFs, preventing unnecessary OCR.
* **Image Extraction & Captioning:** Extracts images from OCR'd PDFs and generates descriptive captions using Gemini.
* **Hybrid Retrieval:** Combines dense vector search (ChromaDB with SentenceTransformers) and sparse keyword search (BM25).
* **Reranking:** Improves retrieval relevance using a CrossEncoder model.
* **Multi-Modal Context:** Includes text chunks and image data (as base64) in the final prompt to the Gemini vision model.
* **Conversational Memory:** Maintains chat history for multi-turn interactions.
* **Interactive Chat:** Provides a command-line interface for asking questions.

##  Setup

1.  **Clone Repository:**
    ```bash
    git clone https://github.com/Mohamedhasi/multi-modal-rag-gemini.git
    cd multi-modal-rag-gemini 
    ```

2.  **Install System Dependencies:**
    * **Poppler:** Needed for PDF processing (`pdf2image`). Follow installation instructions for your OS (Windows users can download binaries).
    * **Tesseract:** Needed for OCR (`pytesseract`). Install Tesseract OCR for your OS and ensure the executable is in your system's PATH or set the path in the `.env` file.

3.  **Create Virtual Environment:**
    ```bash
    python -m venv venv
    # Activate (Windows PowerShell)
    .\venv\Scripts\Activate.ps1
    # Activate (Linux/macOS/Git Bash)
    # source venv/bin/activate
    ```

4.  **Install Python Packages:**

    ```bash
    pip install -r requirements.lock
    ```
    Note: This project uses a requirements.lock file for reproducible installations. If you are a developer and need to modify the main dependencies in requirements.txt, you must regenerate the lock file. You can do this by installing pip-tools (pip install pip-tools) and running:
    
    ```bash
    pip-compile requirements.txt -o requirements.lock
    ```

6.  **Create `.env` File:**
    * Create a file named `.env` in the project root.
    * Add your Google Gemini API key:
        ```env
        GEMINI_API_KEY="YOUR_API_KEY_HERE"
        ```
    * *(Optional)* Add paths to Tesseract and Poppler if they are not in your system PATH:
        ```env
        # Example for Windows:
        TESSERACT_PATH="C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
        POPPLER_PATH="D:\\path\\to\\poppler\\bin"
        ```

7.  **Add Documents:**
    * Place your source documents (.pdf, .docx, .xlsx, .txt) into the `docs/` folder.

##  Running the Application

1.  **Activate Virtual Environment:** (See step 3 above if not already active).
2.  **Run the Main Script:**
    ```bash
    python main.py
    ```
    * The first time you run it, it will process the documents in the `docs/` folder, generate captions, create the indexes in the `db/` folder, and then start the chat.
    * Subsequent runs will load the existing index and start the chat faster.

3.  **Interact:** Ask questions related to your documents in the terminal. Type `exit`, `quit`, or press Enter on an empty line to end the session.

##  Project Structure

```
multi-modal-rag/
├── .env                  # Stores API keys and optional paths (!!! DO NOT COMMIT !!!)
├── .gitignore            # Specifies intentionally untracked files Git should ignore
├── config.py             # Configuration, paths, LLM initialization
├── document_processing.py # Functions for loading/parsing documents, OCR, image extraction
├── indexing_retrieval.py # Functions for splitting, captioning, indexing, hybrid retrieval
├── main.py               # Main application script, runs ingestion check & chat loop
├── rag_chain.py          # Defines the LCEL RAG chain and history management
├── requirements.txt      # Python package dependencies
├── requirements.lock     # Auto-generated lock file with all dependencies (for installation)
├── docs/                 # Place your source documents here
├── db/                   # Stores ChromaDB, BM25 index, corpus data (!!! Ignored by git !!!)
└── images/               # Stores images extracted from PDFs (!!! Ignored by git !!!)
```
