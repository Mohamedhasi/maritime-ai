import os
import base64
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_chain import answer_with_chain

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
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
        # 1. Get Answer and Docs
        answer_text, source_docs = answer_with_chain(request.message, request.session_id)
        
        # 2. Extract Sources with Page Numbers
        unique_sources = []
        seen_sources = set()
        
        for doc in source_docs:
            filename = doc.metadata.get("source", "Unknown Doc")
            page = doc.metadata.get("page_number")
            
            # Create a label like "manual.pdf (Page 5)" or just "manual.pdf"
            if page:
                label = f"{filename} (Page {page})"
            else:
                label = filename
            
            # Deduplicate
            if label not in seen_sources:
                unique_sources.append(label)
                seen_sources.add(label)

        # 3. Extract Images & Captions
        retrieved_images = []
        for doc in source_docs:
            # Check for 'type' or 'kind'
            doc_type = doc.metadata.get("type") or doc.metadata.get("kind")
            
            if doc_type == "image":
                img_path = doc.metadata.get("path")
                # Extract the clean caption text (remove the [IMAGE CAPTION] tag)
                caption_text = doc.page_content.replace("[IMAGE CAPTION]", "").strip()
                
                if img_path and os.path.exists(img_path):
                    try:
                        with open(img_path, "rb") as img_file:
                            b64_data = base64.b64encode(img_file.read()).decode('utf-8')
                            
                            # Send an Object instead of just a string
                            retrieved_images.append({
                                "data": f"data:image/jpeg;base64,{b64_data}",
                                "caption": caption_text,
                                "source": doc.metadata.get("source")
                            })
                    except Exception as e:
                        print(f"Error reading image {img_path}: {e}")

        # 4. Return to Frontend
        return {
            "response": answer_text,
            "sources": unique_sources,
            "images": retrieved_images 
        }
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))