import os
import base64
import uuid
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from pymongo import MongoClient
from dotenv import load_dotenv

# 🔹 Load Environment Variables
load_dotenv()

# 🔹 Agentic RAG imports
from agentic_rag import agentic_answer

app = FastAPI(title="Maritime AI - Atlas Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all for dev, restrict in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================
#  MONGODB ATLAS CONNECTION
# =====================================================
MONGO_URI = os.getenv("MONGO_URI")

if not MONGO_URI:
    # Fallback for local testing if no Atlas URI is present
    print(" WARNING: MONGO_URI not found. Using local MongoDB.")
    MONGO_URI = "mongodb://localhost:27017"

try:
    client = MongoClient(MONGO_URI)
    # Send a ping to confirm a successful connection
    try:
        client.admin.command('ping')
        print(" Successfully connected to MongoDB!")
    except:
        print("  MongoDB Ping failed. Check connection string.")
    
    db = client["maritime_rag"]
except Exception as e:
    print(f" MongoDB Connection Error: {e}")
    raise e

# Collections
sessions_col = db["sessions"]
messages_col = db["messages"]

# =====================================================
# REQUEST MODELS
# =====================================================
# Updated to match the React Frontend's payload
class ChatRequest(BaseModel):
    query: str
    session_id: str
    approved: bool = False

# =====================================================
#  HISTORY ENDPOINTS
# =====================================================
@app.get("/sessions")
def get_sessions():
    """Returns list of past chat sessions sorted by date."""
    cursor = sessions_col.find({}, {"_id": 0}).sort("created_at", -1)
    return list(cursor)

@app.get("/history/{session_id}")
def get_history(session_id: str):
    """Returns full message history for a specific session."""
    cursor = messages_col.find({"session_id": session_id}, {"_id": 0}).sort("timestamp", 1)
    return list(cursor)

# =====================================================
# HELPER: IMAGE PROCESSING
# =====================================================
def _process_images(docs):
    """Converts local image paths from metadata into Base64 for frontend."""
    images = []
    for doc in docs:
        # Handle both object and dict formats (LangChain compat)
        if isinstance(doc, dict):
            metadata = doc.get("metadata", {})
        else:
            metadata = doc.metadata

        kind = metadata.get("type") or metadata.get("kind")
        path = metadata.get("path")

        if kind == "image":
            # Path Correction strategies
            if path and not os.path.exists(path):
                filename = os.path.basename(path)
                possible_paths = [
                    os.path.join("docs", "images", filename),
                    os.path.join("backend", "docs", "images", filename),
                    os.path.join("..", "docs", "images", filename),
                    path # Try original
                ]
                for p in possible_paths:
                    if os.path.exists(p): 
                        path = p
                        break

            if path and os.path.exists(path):
                try:
                    with open(path, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode()
                    
                    # Add to list
                    images.append({
                        "data": f"data:image/jpeg;base64,{b64}",
                        "caption": metadata.get("caption", "Figure"),
                        "source": metadata.get("source", "Unknown")
                    })
                except Exception as e:
                    print(f"Error loading image {path}: {e}")
    return images

# =====================================================
# 🔹 CHAT ENDPOINT (The Core)
# =====================================================
@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    session_id = request.session_id

    # 1. Upsert Session if new
    if not sessions_col.find_one({"session_id": session_id}):
        sessions_col.insert_one({
            "session_id": session_id,
            "title": (request.query[:30] + "...") if len(request.query) > 30 else request.query,
            "created_at": datetime.utcnow()
        })

    # 2. Save User Message (Only if it's a new query, not just an approval click)
    # If approved=True, it means the user clicked "Approve", effectively saying "Proceed"
    if not request.approved:
        user_msg = {
            "session_id": session_id,
            "sender": "user",
            "text": request.query,
            "timestamp": datetime.utcnow()
        }
        messages_col.insert_one(user_msg)

    try:
        # 3. CALL THE AGENT
        # We pass 'approved' directly. The agent logic handles:
        # - False: Generate Draft -> Return action_required=True
        # - True: Execute Tool -> Return action_required=False + Success Message
        print(f" Agent processing: {request.query} (Approved: {request.approved})")
        
        agent_result = agentic_answer(
            question=request.query, 
            session_id=session_id, 
            user_approved=request.approved
        )

        # 4. Process Images
        context_docs = agent_result.get("context_docs", [])
        images = _process_images(context_docs)

        # 5. Construct Response for Frontend
        response_payload = {
            "answer": agent_result["answer"],
            "evidence": agent_result.get("evidence", []),
            "action_required": agent_result.get("action_required", False),
            "suggested_tool": agent_result.get("suggested_tool"),
            "confidence": agent_result.get("confidence", 0.0),
            "images": images
        }

        # 6. Save Bot Message to History
        # We save it to DB so if you reload the page, history is there.
        bot_db_entry = {
            "session_id": session_id,
            "sender": "bot",
            "text": agent_result["answer"],
            "action_required": agent_result.get("action_required", False),
            "timestamp": datetime.utcnow(),
            "sources": [e['source'] for e in agent_result.get("evidence", [])],
            "images": images
        }
        messages_col.insert_one(bot_db_entry)

        return response_payload

    except Exception as e:
        print(f" API Error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    
@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    try:
        # 1. Delete all messages belonging to this session
        msg_result = messages_col.delete_many({"session_id": session_id})

        # 2. Delete session metadata
        sess_result = sessions_col.delete_one({"session_id": session_id})

        # If nothing was deleted → session doesn't exist
        if msg_result.deleted_count == 0 and sess_result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Session not found")

        return {"status": "success", "message": "Session deleted"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)