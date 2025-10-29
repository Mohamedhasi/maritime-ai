# rag_chain.py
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
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

# Pydantic for History Store
from pydantic import BaseModel, Field

# Imports from other project files
from config import llm # Use the pre-initialized LLM from config
from indexing_retrieval import hybrid_retrieve # Use the retrieval function

# --- Custom Chat History Store ---
class InMemoryHistory(BaseChatMessageHistory, BaseModel):
    """Simple in-memory chat history storage."""
    messages: List[BaseMessage] = Field(default_factory=list)
    def add_messages(self, messages: List[BaseMessage]) -> None: self.messages.extend(messages)
    def clear(self) -> None: self.messages = []

# Global store for session histories
store: Dict[str, InMemoryHistory] = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Gets the chat history for a session, creating it if it doesn't exist."""
    if session_id not in store:
        print(f"  > Creating new in-memory history for session: {session_id}")
        store[session_id] = InMemoryHistory()
    return store[session_id]

# --- Retriever Function Wrapper for LCEL ---
def retriever_lc_wrapper(query: str, k: int = 5) -> List[LCDocument]:
    """Retrieves using hybrid_retrieve and converts results to LCDocuments."""
    hits = hybrid_retrieve(query, top_k=k) # hybrid_retrieve is imported
    docs = []
    for h in hits:
        # Ensure metadata is serializable if needed later, but should be fine here
        docs.append(LCDocument(page_content=h["text"], metadata=h["metadata"]))
    return docs

# --- Multi-Modal Message Preparation ---
def prepare_multimodal_messages(inputs: Dict[str, Any]) -> List[BaseMessage]:
    """Prepares the list of messages for the LLM, including text, history, and images."""
    # Extract data from the input dictionary, passed by LCEL
    docs = inputs.get("context", [])
    user_input = inputs.get("input", "")
    chat_history = inputs.get("chat_history", []) # Provided by RunnableWithMessageHistory

    print("  > Preparing multi-modal message list for LLM...")
    # print(f"    - History messages received: {len(chat_history)}")
    # print(f"    - Context documents received: {len(docs)}")

    system_prompt = (
        "You are a maritime inspection assistant using SIRE 2.0 documents. "
        "Answer the user's question based *only* on the provided context (text passages and images). "
        "If the context doesn't contain the answer, say so explicitly. "
        "Cite the source filename (e.g., 'source.pdf') for text passages. "
        "If referring to an image, cite its filename and path (e.g., 'image.png at docs/images/image.png'). "
        "Be concise and factual.\n\n"
        "--- CONTEXT START ---"
    )
    messages: List[BaseMessage] = [SystemMessage(content=system_prompt)]

    # Add context (text chunks and images)
    # Group text and images together for clarity in the prompt
    context_content_parts = []
    image_count = 0
    if docs:
        for i, d in enumerate(docs):
            kind = d.metadata.get("kind", "text") # Use 'kind' added during indexing
            source = d.metadata.get('source', 'unknown source')
            path = d.metadata.get('path', 'unknown path')

            if kind == "image" and path != 'unknown path' and os.path.exists(path):
                # Add text marker for the image
                caption = d.page_content.replace('[IMAGE CAPTION]', '').strip() # Match indexing
                context_content_parts.append({
                    "type": "text",
                    "text": f"\n\n--- Context Document {i+1}: IMAGE ---\nSource: {source}\nPath: {path}\nCaption: {caption}\n"
                })
                # Load image, encode, add image data part
                try:
                    print(f"    - Loading image for context: {path}")
                    with Image.open(path) as img:
                        # Resize large images to reduce token count/cost, maintaining aspect ratio
                        max_size = (1024, 1024) # Example max size
                        img.thumbnail(max_size, Image.Resampling.LANCZOS)

                        img_format = img.format if img.format and img.format.upper() in ['JPEG', 'PNG', 'WEBP', 'GIF'] else 'JPEG'
                        mime_type = Image.MIME.get(img_format.upper(), 'image/jpeg') # Fallback to JPEG

                        # Handle transparency for PNGs when saving as JPEG
                        if img.mode in ('RGBA', 'LA') and mime_type == 'image/jpeg':
                             print(f"    - Converting transparent {img_format} to RGB for JPEG encoding.")
                             # Create a white background image
                             background = Image.new("RGB", img.size, (255, 255, 255))
                             background.paste(img, mask=img.split()[-1]) # Paste using alpha channel as mask
                             img = background

                        buffer = io.BytesIO()
                        img.save(buffer, format=img_format, quality=85) # Add quality setting
                        img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

                        context_content_parts.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{img_base64}"}
                        })
                        image_count += 1
                except Exception as e:
                    print(f"    ⚠️ Warning: Could not load/process image {path}: {e}")
                    # Add error placeholder text instead of image data
                    context_content_parts.append({"type": "text", "text": f"[Error loading image: {path}]"})
            else: # Text chunk
                 context_content_parts.append({
                    "type": "text",
                    "text": f"\n\n--- Context Document {i+1}: TEXT ---\nSource: {source}\nContent: {d.page_content}\n"
                 })
    else: # No docs retrieved
        context_content_parts.append({"type": "text", "text": "\n\n[No relevant documents found in the knowledge base for this query.]\n"})

    context_content_parts.append({"type": "text", "text": "\n--- CONTEXT END ---"})

    # Add history messages *after* system prompt, *before* context
    messages.extend(chat_history)

    # Add context parts as a single Human message content list
    # This structure is often required by multimodal models
    if context_content_parts:
        messages.append(HumanMessage(content=context_content_parts))
    print(f"    - Prepared context with {len(docs)} documents ({image_count} images).")


    # Add the actual user query as the *final* message
    messages.append(HumanMessage(content=user_input))
    print("    - Added final user query.")

    # Optional: Log the final message structure for debugging
    # print("    - Final message structure to LLM:")
    # for msg in messages:
    #     print(f"      - Type: {type(msg).__name__}, Content Preview: {str(msg.content)[:100]}...")

    return messages


# --- Define the RAG Chain ---
# Input dict: {"input": "user question", "chat_history": [BaseMessage]}
rag_chain = (
    # Step 1: Assign context by retrieving docs based on user input
    RunnablePassthrough.assign(
        context=RunnableLambda(lambda x: retriever_lc_wrapper(x["input"])).with_config(run_name="RetrieveDocs")
    )
    # Step 2: Prepare the multimodal message list using context, input, and history
    | RunnableLambda(prepare_multimodal_messages).with_config(run_name="PrepareMultimodalInput")
    # Step 3: Call the LLM
    | llm.with_config(run_name="CallLLM")
    # Step 4: Format the output as {"answer": "..."} for history and final output
    | RunnableLambda(lambda msg: {"answer": msg.content}).with_config(run_name="FormatOutputDict")
)

# --- Wrap with Message History ---
chain_with_history = RunnableWithMessageHistory(
    rag_chain,          # The core RAG chain defined above
    get_session_history,# Function to get session history store
    input_messages_key="input", # Key for user query in input dict
    history_messages_key="chat_history", # Key for history messages list
    output_messages_key="answer",     # Key in the output dict containing the AI response text
    # The history wrapper will automatically add 'chat_history' to the input dict
    # passed to the `rag_chain` based on the session_id.
)

# --- Function to Run the Chain ---
def answer_with_chain(question: str, session_id: str = "main_session") -> Tuple[str, List[LCDocument]]:
    """Runs the conversational RAG chain and returns answer string + retrieved context docs."""
    print(f"\n🧠 Invoking RAG chain for session '{session_id}'...")
    start_time = time.time()

    # Invoke the chain. It expects {"input": question} and handles history internally.
    # The output 'response_dict' will be {"answer": "..."} based on our chain structure.
    response_dict = chain_with_history.invoke(
        {"input": question},
        config=RunnableConfig(configurable={"session_id": session_id})
    )
    answer = response_dict.get("answer", "Error: No answer found in LLM response.")

    end_time = time.time()
    print(f"  > Chain invocation finished in {end_time - start_time:.2f} seconds.")

    # Re-retrieve context *just for display* in the main loop (less efficient but simple)
    # Note: If history-aware rephrasing was used, this retrieval might differ slightly
    # from the context actually used by the LLM.
    print("  > Re-retrieving context for display...")
    context_docs = retriever_lc_wrapper(question)

    return answer, context_docs

print("✅ RAG Chain module loaded and ready.")