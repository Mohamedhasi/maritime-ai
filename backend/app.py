from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_chain import answer_with_chain

app = FastAPI()

# Allow React Frontend to communicate with this Backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], # Default React port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    session_id: str

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        # 1. Get answer and docs from the chain
        answer_text, source_docs = answer_with_chain(request.message, request.session_id)
        
        # 2. Extract unique source filenames
        # We look at the 'source' metadata field we saved during ingestion
        sources_list = [doc.metadata.get("source", "Unknown Doc") for doc in source_docs]
        
        # Remove duplicates (e.g., if 3 chunks came from the same PDF, just list the PDF once)
        unique_sources = list(set(sources_list))

        # 3. Return both to the frontend
        return {
            "response": answer_text,
            "sources": unique_sources 
        }
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Run with: uvicorn app:app --reload