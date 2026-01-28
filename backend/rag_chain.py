# backend/rag_chain.py
import base64
import io
import os
from typing import List, Dict, Any, Tuple
from PIL import Image
import time

# LangChain Core
from langchain_core.documents import Document as LCDocument
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableConfig
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

# MongoDB History
from langchain_mongodb.chat_message_histories import MongoDBChatMessageHistory

# Imports from other project files
from config import llm, GOOGLE_API_KEY # Ensure config has these
from indexing_retrieval import hybrid_retrieve 

# --- 1. MongoDB History Setup (Task 2) ---
# Ensure you have MONGO_URI in your .env file
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/") 

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Gets the chat history from MongoDB."""
    return MongoDBChatMessageHistory(
        connection_string=MONGO_URI,
        session_id=session_id,
        database_name="rag_app_db",
        collection_name="chat_history",
    )

# --- 2. Retriever Wrapper ---
def retriever_lc_wrapper(query: str, k: int = 10) -> List[LCDocument]:
    """Retrieves using hybrid_retrieve and converts results to LCDocuments."""
    print(f"  > Retrieving for query: '{query}'") # Debug print to see rephrased query
    hits = hybrid_retrieve(query, top_k=k)
    docs = []
    for h in hits:
        docs.append(LCDocument(page_content=h["text"], metadata=h["metadata"]))
    return docs

# backend/rag_chain.py

# ... (keep existing imports) ...

# --- 3. Contextualization Chain (STRICTER PROMPT) ---
context_system_prompt = """
You are a query rewriting assistant. Your job is to interpret the user's latest question based on the chat history.

RULES:
1. If the user's question contains pronouns like "it", "they", "that", "this", "these", "those" referring to a previous topic, REWRITE the question to be standalone.
2. If the user's question is INCOMPLETE (e.g., "What about the second one?"), REWRITE it to include the missing context.
3. CRITICAL: If the user's question is a NEW TOPIC or fully STANDALONE (e.g., "Show me the hull diagram", "Draft an email"), RETURN IT EXACTLY AS IS. DO NOT CHANGE IT.
4. Do NOT answer the question. Just rewrite it or return it raw.
"""

context_prompt = ChatPromptTemplate.from_messages([
    ("system", context_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# ... (rest of the file remains the same) ...

# This mini-chain takes input+history and outputs a String (the new query)
context_chain = context_prompt | llm | StrOutputParser()

def contextualize_question(inputs: Dict[str, Any]) -> str:
    """
    Decides whether to rephrase the question or use it raw.
    If history is empty, use raw input (saves LLM cost/time).
    If history exists, rephrase it to handle context switching.
    """
    history = inputs.get("chat_history", [])
    user_input = inputs.get("input", "")
    
    if not history:
        # No history? No context to switch. Use raw input.
        return user_input
    
    # Has history? Rephrase the question to be standalone.
    # e.g., "What about the second one?" -> "What are the details of the second inspection item?"
    print("  > Contextualizing question based on history...")
    new_query = context_chain.invoke(inputs)
    print(f"  > Rephrased Query: {new_query}")
    return new_query

# --- 4. Multi-Modal Message Preparation (Your Existing Logic) ---
def prepare_multimodal_messages(inputs: Dict[str, Any]) -> List[BaseMessage]:
    """Prepares the list of messages for the LLM, including text, history, and images."""
    docs = inputs.get("context", [])
    user_input = inputs.get("input", "") # We use the ORIGINAL input for the final answer
    chat_history = inputs.get("chat_history", [])

    system_prompt = (
        "You are a maritime inspection assistant using SIRE 2.0 documents. "
        "Answer the user's question based *only* on the provided context (text passages and images). "
        "If the context doesn't contain the answer, say so explicitly. "
        "Cite the source filename (e.g., 'source.pdf') for text passages. "
        "If referring to an image, cite its filename and path. "
        "Be concise and factual.\n\n"
        "--- CONTEXT START ---"
    )
    messages: List[BaseMessage] = [SystemMessage(content=system_prompt)]

    # --- Image & Text Processing (Preserved from your code) ---
    context_content_parts = []
    if docs:
        for i, d in enumerate(docs):
            kind = d.metadata.get("kind", "text")
            source = d.metadata.get('source', 'unknown source')
            path = d.metadata.get('path', 'unknown path')

            if kind == "image" and path != 'unknown path' and os.path.exists(path):
                caption = d.page_content.replace('[IMAGE CAPTION]', '').strip()
                context_content_parts.append({
                    "type": "text",
                    "text": f"\n\n--- Context Doc {i+1}: IMAGE ---\nSource: {source}\nPath: {path}\nCaption: {caption}\n"
                })
                try:
                    with Image.open(path) as img:
                        max_size = (1024, 1024)
                        img.thumbnail(max_size, Image.Resampling.LANCZOS)
                        
                        # Handle formats
                        img_format = img.format if img.format else 'JPEG'
                        mime_type = Image.MIME.get(img_format.upper(), 'image/jpeg')
                        
                        # Handle transparency
                        if img.mode in ('RGBA', 'LA') and mime_type == 'image/jpeg':
                             background = Image.new("RGB", img.size, (255, 255, 255))
                             background.paste(img, mask=img.split()[-1])
                             img = background

                        buffer = io.BytesIO()
                        img.save(buffer, format=img_format, quality=85)
                        img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

                        context_content_parts.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{img_base64}"}
                        })
                except Exception as e:
                    context_content_parts.append({"type": "text", "text": f"[Error loading image: {path}]"})
            else:
                 context_content_parts.append({
                    "type": "text",
                    "text": f"\n\n--- Context Doc {i+1}: TEXT ---\nSource: {source}\nContent: {d.page_content}\n"
                 })
    else:
        context_content_parts.append({"type": "text", "text": "\n\n[No documents found.]\n"})

    context_content_parts.append({"type": "text", "text": "\n--- CONTEXT END ---"})

    messages.extend(chat_history)
    
    if context_content_parts:
        messages.append(HumanMessage(content=context_content_parts))
    
    messages.append(HumanMessage(content=user_input))
    
    return messages

# --- 5. The Main Chain ---
rag_chain = (
    # Step A: Contextualize (Resolve "it", "that", etc.) [Cite: 3.4, 3.5]
    RunnablePassthrough.assign(
        search_query=RunnableLambda(contextualize_question) 
    )
    # Step B: Retrieve using the REPHRASED query (search_query)
    .assign(
        context=RunnableLambda(lambda x: retriever_lc_wrapper(x["search_query"])).with_config(run_name="RetrieveDocs")
    )
    # Step C: Prepare final prompt (using Original Input + Retrieved Context)
    | RunnableLambda(prepare_multimodal_messages).with_config(run_name="PrepareMultimodalInput")
    # Step D: Generate Answer
    | llm.with_config(run_name="CallLLM")
    # Step E: Format Output
    | RunnableLambda(lambda msg: {"answer": msg.content}).with_config(run_name="FormatOutputDict")
)

# --- 6. Wrap with History ---
chain_with_history = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)

def answer_with_chain(question: str, session_id: str = "main_session") -> Tuple[str, List[LCDocument]]:
    """Runs the chain."""
    print(f"\n Invoking RAG chain for session '{session_id}'...")
    
    # 1. Get Answer
    response_dict = chain_with_history.invoke(
        {"input": question},
        config=RunnableConfig(configurable={"session_id": session_id})
    )
    answer = response_dict.get("answer", "Error.")

    # 2. Get Sources for UI display
    # Note: We re-retrieve using the *original* question for simple UI display, 
    # though the LLM used the *rephrased* query internally.
    context_docs = retriever_lc_wrapper(question)

    return answer, context_docs