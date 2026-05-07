# Maritime AI: Agentic Multi-Modal RAG for Inspection Workflows

This project is a maritime inspection assistant built on top of a multi-modal Retrieval-Augmented Generation (RAG) pipeline. It ingests inspection manuals and supporting documents, indexes both text and extracted images, retrieves relevant evidence with hybrid search, and uses Gemini to answer questions, draft emails, and create checklists with human approval before sensitive actions are executed.

The repository currently contains:

- A Python backend for ingestion, retrieval, agent orchestration, and API serving
- A React frontend for chat, session history, image previews, and approval prompts
- A document corpus under `backend/docs/` used to build the retrieval indexes

## What The Project Does

The system is designed for document-heavy maritime operations where users need grounded answers from PDFs and spreadsheets rather than generic model responses.

Main capabilities:

- Ingests `.pdf`, `.docx`, `.xlsx`, and `.txt` files from `backend/docs/`
- Extracts text, tables, and images using `unstructured`
- Captions extracted images with Gemini so visuals become searchable
- Builds a hybrid retriever with:
  - ChromaDB for dense vector search
  - BM25 for sparse keyword search
  - CrossEncoder reranking for better final relevance
- Supports multi-turn conversations using MongoDB-backed session history
- Provides an agentic workflow that can:
  - Answer grounded questions
  - Draft emails
  - Create checklists
  - Ask for user approval before sending email or saving content
- Returns image evidence to the frontend when visual context is relevant

## High-Level Architecture

### 1. Ingestion Layer

The ingestion pipeline lives mainly in:

- `backend/document_processing.py`
- `backend/indexing_retrieval.py`
- `backend/config.py`

Flow:

1. Files are scanned from `backend/docs/`
2. `unstructured.partition(...)` extracts text blocks, tables, and image elements
3. Images are saved under `backend/docs/images/`
4. Text is chunked with `RecursiveCharacterTextSplitter`
5. Each extracted image is captioned with Gemini
6. Text chunks and image captions are stored in:
   - ChromaDB for vector retrieval
   - BM25 pickles for sparse retrieval
   - local corpus metadata pickles for lookup and reranking

Generated local data is stored under `backend/db/`.

### 2. Retrieval Layer

Retrieval is implemented in `backend/indexing_retrieval.py`.

For every query:

1. BM25 retrieves keyword-based candidates
2. Chroma retrieves semantic candidates
3. The candidate lists are merged
4. A CrossEncoder reranks the combined set
5. The top results are returned as grounded evidence

This gives the system better behavior on both exact terminology and more semantic questions.

### 3. Agent Layer

The core agent loop is in `backend/agentic_rag.py`.

It does five main things:

1. Loads recent session history from MongoDB
2. Rewrites follow-up questions into standalone search queries when needed
3. Plans the response mode with `backend/agent_planner.py`
4. Retrieves evidence and optionally injects image context
5. Generates an answer or draft, then checks whether human approval is required

The planner currently supports these output modes:

- `qa`
- `email_draft`
- `checklist`
- `risk_brief`

### 4. Safety / Human-In-The-Loop

Approval logic is handled by `backend/agent_gatekeeper.py`.

Actions requiring approval:

- Sending email
- Saving checklist content to the local notepad file

Execution helpers are in `backend/agent_tools.py`:

- `send_email_mock(...)` sends a real email through Gmail SMTP
- `save_to_notepad(...)` appends content to `backend/mission_notepad.txt`

### 5. Interfaces

There are two ways to use the backend:

- CLI mode via `backend/main.py`
- Web API mode via `backend/app.py`

The React UI in `frontend/` talks to the FastAPI backend on `http://localhost:8000`.

## Repository Structure

```text
multi model rag/
|-- README.md
|-- backend/
|   |-- app.py                    # FastAPI server for the React frontend
|   |-- main.py                   # CLI runner; also bootstraps indexes if missing
|   |-- config.py                 # Env loading, model setup, directories
|   |-- document_processing.py    # File parsing and image extraction
|   |-- indexing_retrieval.py     # Chunking, captioning, indexing, retrieval
|   |-- rag_chain.py              # Query rewriting + multimodal message prep
|   |-- agentic_rag.py            # Main agent controller
|   |-- agent_planner.py          # Intent routing for answer/email/checklist
|   |-- agent_gatekeeper.py       # Approval rules
|   |-- agent_tools.py            # Email + note saving tools
|   |-- agent_verifier.py         # Basic context sufficiency check
|   |-- docs/                     # Source documents for indexing
|   |-- db/                       # ChromaDB + BM25 + corpus artifacts
|   |-- requirements.txt
|   `-- requirements.lock
`-- frontend/
    |-- package.json
    |-- src/App.js                # Main chat UI
    `-- public/
```

## Prerequisites

### System Dependencies

Install these before running the backend:

- Python 3.11+ recommended
- Node.js 18+ recommended
- Tesseract OCR
- Poppler

Why they are needed:

- `Tesseract` is used for OCR-related PDF workflows
- `Poppler` is required by `pdf2image`

On Windows, install both tools and either:

- add them to `PATH`, or
- set `TESSERACT_PATH` and `POPPLER_PATH` in `backend/.env`

### Cloud / External Services

You also need:

- A Google Gemini API key
- A MongoDB connection string
- A Gmail account plus app password if you want email sending to work

## Environment Variables

Create `backend/.env` and define the variables your workflow needs.

Minimum required:

```env
GEMINI_API_KEY=your_gemini_key
MONGO_URI=your_mongodb_uri
```

Optional but recommended on Windows:

```env
TESSERACT_PATH=C:\Program Files\Tesseract-OCR\tesseract.exe
POPPLER_PATH=C:\path\to\poppler\Library\bin
```

Needed only for email actions:

```env
MAIL_SENDER_EMAIL=your_email@gmail.com
MAIL_APP_PASSWORD=your_gmail_app_password
```

Notes:

- Keep `.env` out of version control
- `MAIL_APP_PASSWORD` should be an app password, not your normal Gmail password
- The backend currently expects to be run from the `backend/` directory for the simplest `.env` and path behavior

## Backend Setup

From the repository root:

```bash
cd backend
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux/macOS
source .venv/bin/activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

If you want to keep `requirements.lock` in sync after changing `requirements.txt`:

```bash
pip install pip-tools
pip-compile requirements.txt -o requirements.lock
```

## Frontend Setup

From the repository root:

```bash
cd frontend
npm install
```

## How To Run The Project

### Option A: CLI Mode

This mode is useful for local testing and also bootstraps the index if it does not exist.

```bash
cd backend
python main.py
```

What happens:

- If no index exists, the backend ingests files from `backend/docs/`
- It creates the ChromaDB and BM25 artifacts under `backend/db/`
- It starts an interactive terminal chat session
- If the agent wants to send email or save checklist content, it asks for approval first

### Option B: Web App Mode

This mode uses FastAPI plus React.

Step 1: Build the index at least once

```bash
cd backend
python main.py
```

After ingestion completes, you can stop the CLI chat with `exit`.

Step 2: Start the backend API

```bash
cd backend
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Step 3: Start the frontend

```bash
cd frontend
npm start
```

Then open:

```text
http://localhost:3000
```

The frontend is hard-coded to call the backend at:

```text
http://localhost:8000
```

## API Endpoints

Defined in `backend/app.py`:

- `GET /sessions`
  - returns saved chat sessions
- `GET /history/{session_id}`
  - returns message history for one session
- `POST /chat`
  - accepts:
    - `query`
    - `session_id`
    - `approved`
  - returns:
    - answer text
    - evidence
    - approval requirement flag
    - confidence
    - base64 images for the frontend
- `DELETE /sessions/{session_id}`
  - removes a saved chat session and its messages

## How A Query Flows Through The System

When a user asks a question:

1. The frontend sends the message to `POST /chat`
2. The backend loads recent session history from MongoDB
3. The question may be rewritten into a standalone query if it depends on previous context
4. The planner classifies the request:
   - normal question
   - email draft
   - checklist
   - risk brief
5. The retriever runs BM25 + Chroma + CrossEncoder reranking
6. If needed, image evidence is added to the context
7. Gemini generates the final answer or draft
8. The gatekeeper decides whether approval is required
9. If approved, the backend can:
   - send the email
   - save the checklist to the notepad file
10. The backend stores the conversation in MongoDB and returns the response to the UI

## Current Limitations And Important Notes

- The API server does not automatically build the retrieval index if it is missing
- The simplest workflow is: ingest once with `python main.py`, then run the API
- The project contains two history approaches:
  - direct MongoDB reads in `agentic_rag.py`
  - LangChain MongoDB history utilities in `rag_chain.py`
- `ingest_local.py` exists as an older or alternate ingestion script, but `main.py` + `document_processing.py` + `indexing_retrieval.py` represent the clearest current path
- Email sending is real, not simulated, if valid Gmail credentials are present
- CORS is currently open to all origins in development

## Troubleshooting

### Backend fails on startup

Check:

- `backend/.env` exists
- `GEMINI_API_KEY` is set
- `MONGO_URI` is reachable
- Python dependencies installed successfully

### Frontend loads but chat fails

Check:

- the backend is running on port `8000`
- indexes were built at least once
- MongoDB is reachable from the backend

### OCR or PDF image extraction fails

Check:

- Tesseract installation
- Poppler installation
- `TESSERACT_PATH` and `POPPLER_PATH` values if not on `PATH`

### Email approval succeeds but email is not sent

Check:

- `MAIL_SENDER_EMAIL`
- `MAIL_APP_PASSWORD`
- Gmail app-password configuration

## Suggested Next Improvements

If you continue evolving this project, the highest-value improvements are:

- add automatic index bootstrap for API mode
- move backend/frontend URLs into config or environment variables
- unify MongoDB history handling into one approach
- add deployment files for Docker or cloud hosting
- add tests for retrieval, planner behavior, and API endpoints
- rotate any exposed secrets and remove them from git history if they were ever committed
