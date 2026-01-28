import re
import os
import time
from pymongo import MongoClient
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document

from agent_planner import plan_actions
from agent_verifier import is_context_sufficient
from agent_gatekeeper import check_safety
from agent_tools import save_to_notepad, send_email_mock 
import indexing_retrieval 
from indexing_retrieval import (
    hybrid_retrieve,
    initialize_retriever
)
# We still need context_chain, but we will fetch history manually now
from rag_chain import prepare_multimodal_messages, context_chain 
from config import llm

MAX_AGENT_STEPS = 1
MAX_IMAGE_INJECTION = 2  

# ------------------------------------------------
# HELPER: FETCH HISTORY MANUALLY
# ------------------------------------------------
def fetch_history_from_db(session_id: str, limit: int = 6):
    """
    Connects to the SAME MongoDB as app.py to get real history.
    """
    try:
        # 1. Connect (Reuse env var)
        mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
        client = MongoClient(mongo_uri)
        db = client["maritime_rag"] # MATCHES app.py
        col = db["messages"]        # MATCHES app.py

        # 2. Query
        # Get messages for this session, sorted by time
        cursor = col.find({"session_id": session_id}).sort("timestamp", 1)
        
        # 3. Convert to LangChain Format
        chat_history = []
        for doc in cursor:
            if doc["sender"] == "user":
                chat_history.append(HumanMessage(content=doc["text"]))
            elif doc["sender"] == "bot":
                chat_history.append(AIMessage(content=doc["text"]))
        
        # Return only the last 'limit' messages to save context window
        return chat_history[-limit:]
    except Exception as e:
        print(f"     History Fetch Error: {e}")
        return []

# ------------------------------------------------
# OUTPUT FORMATTER
# ------------------------------------------------
def format_agentic_output(answer_text, context_docs, plan, action_required=False, suggested_tool=None):
    evidence = []
    for doc in context_docs[:5]:
        evidence.append({
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page_number"),
            "snippet": doc.page_content[:200]
        })

    confidence = round(min(1.0, 0.6 + (0.1 * len(evidence))), 2)

    return {
        "answer": answer_text,
        "context_docs": context_docs,
        "evidence": evidence,
        "confidence": confidence,
        "action_required": action_required,
        "suggested_tool": suggested_tool,
        "mode": plan.get("output_type", "qa")
    }

# ------------------------------------------------
# AGENTIC RAG CONTROLLER
# ------------------------------------------------
def agentic_answer(question: str, session_id: str, user_approved: bool = False):
    """
    Main Agent Loop with HITL (Human-in-the-Loop) Support.
    """
    initialize_retriever()
    
    # ------------------------------------------------
    # 0. CONTEXTUALIZATION PHASE (Fix for "It" questions)
    # ------------------------------------------------
    # Fetch History using the NEW manual function
    chat_history = fetch_history_from_db(session_id)
    
    current_query = question

    # --- NEW: Task Detection Logic ---
    # If the user starts with these verbs, it's likely a NEW command, not a follow-up.
    # We should NOT rewrite these based on history.
    new_task_keywords = ["draft", "create", "write", "generate", "show me", "give me", "make", "compose"]
    is_new_task = any(question.lower().lstrip().startswith(k) for k in new_task_keywords)

    # Only rephrase if we have history AND it's not approved AND it's NOT a new task
    if chat_history and not user_approved and not is_new_task:
        print(f"    -> History found ({len(chat_history)} msgs). Checking rephrasing...")
        try:
            # Use the chain from rag_chain.py to rewrite the query
            new_query = context_chain.invoke({
                "chat_history": chat_history,
                "input": question
            })
            print(f"    -> Rephrased Query: '{new_query}'")
            current_query = new_query
        except Exception as e:
            print(f"    -> Rephrasing failed: {e}")
    else:
        if is_new_task:
            print(f"    -> Skipping rephrasing (New Task detected: '{question}')")

    print(f"\n Agent processing: {current_query} (Approved: {user_approved})")
    
    plan = plan_actions(current_query)
    context_docs = []
    answer_text = ""
    
    # ------------------------------------------------
    # 1. RETRIEVAL PHASE
    # ------------------------------------------------
    for step in range(MAX_AGENT_STEPS):
        # Use the REPHRASED query for search
        raw_hits = hybrid_retrieve(current_query, top_k=6)
        
        # Filter text vs images
        text_only_docs = []
        for h in raw_hits:
            meta = h["metadata"]
            if meta.get("type") != "image" and meta.get("kind") != "image":
                text_only_docs.append(Document(page_content=h["text"], metadata=meta))
        context_docs = text_only_docs[:4]

        # Image Injection Logic
        if plan.get("need_images"):
            print("    -> Plan requires images. Searching for visual evidence...")
            visual_hits = hybrid_retrieve(current_query, top_k=10)
            img_count = 0
            for h in visual_hits:
                meta = h["metadata"]
                if (meta.get("type") == "image" or meta.get("kind") == "image"):
                    if img_count < MAX_IMAGE_INJECTION:
                        context_docs.append(Document(page_content=h["text"], metadata=meta))
                        img_count += 1
            print(f"    -> Found {img_count} images.")

        if is_context_sufficient(context_docs):
            break

    # ------------------------------------------------
    # 2. GENERATION PHASE
    # ------------------------------------------------
    system_instruction = ""
    
    if plan["output_type"] == "email_draft":
        system_instruction = (
            "TASK: You are a Maritime Communication Officer. "
            "Draft a formal email based on the user's request. "
            "STRICT RULES: "
            "1. WRITE IN PURE ENGLISH ONLY. "
            "2. If context is missing specifics, use placeholders like '[Vessel Name]'. "
            "3. DO NOT refuse. You MUST generate the draft. "
            "4. Structure: Subject, Salutation, Incident Report, Action Required, Closing."
        )
    elif plan["output_type"] == "checklist":
        system_instruction = "TASK: Create a safety checklist based on the regulations found in the context."

    input_text = current_query # Use the query (rephrased or original)
    if system_instruction:
        input_text += f"\n\n[IMPORTANT INSTRUCTION]: {system_instruction}"

    messages = prepare_multimodal_messages({
        "input": input_text,
        "context": context_docs,
        "chat_history": [] # We do NOT pass history here to save tokens (we already rephrased if needed)
    })

    try:
        response = llm.invoke(messages)
        answer_text = response.content.strip()
    except Exception as e:
        print(f"    LLM Error: {e}")
        answer_text = ""

    # === FAIL-SAFE TEMPLATE ===
    if not answer_text and plan["output_type"] == "email_draft":
        email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', question)
        recipient_display = email_match.group(0) if email_match else "[Recipient]"
        answer_text = (
            f"Subject: Maritime Report\n\nDear {recipient_display},\n\n"
            f"Please review the attached incident report details.\n\nSincerely,\nOfficer"
        )

    # ------------------------------------------------
    # 3. GATEKEEPER & EXECUTION
    # ------------------------------------------------
    # Check for Refusals before asking approval
    refusal_keywords = ["I am sorry", "I cannot", "unable to", "does not contain"]
    is_refusal = any(phrase in answer_text for phrase in refusal_keywords)

    if is_refusal:
        print("     Model refused to draft. Cancelling tool execution.")
        plan["suggested_tool"] = None 
        action_required = False
        
    safety = check_safety(plan, answer_text)
    action_required = False 

    if safety["requires_approval"]:
        if user_approved:
            # === EXECUTE PHASE ===
            tool_result = "Action Executed."
            
            if plan["suggested_tool"] == "save_to_notepad":
                save_to_notepad(answer_text)
                tool_result = "Content saved to mission_notepad.txt"
                
            elif plan["suggested_tool"] == "send_email":
                email_match = re.search(r'[\w\.-]+@[\w\.-]+\.\w+', question)
                recipient = email_match.group(0) if email_match else "council@maritime.org"
                subject = "Maritime Mission Update"
                if "hull" in question.lower(): subject = "Urgent: Hull Damage Report"
                
                print(f"    -> Sending to: {recipient}")
                send_email_mock(recipient, subject, answer_text)
                tool_result = f"Email sent successfully to {recipient}"
            
            # OVERWRITE answer with success message
            answer_text = f" **SYSTEM:** {tool_result}"
            action_required = False 
        else:
            # === DRAFT PHASE ===
            answer_text = f" **APPROVAL NEEDED**\n\n{answer_text}\n\n*(Review the draft above. Click Approve to proceed.)*"
            action_required = True 
    
    return format_agentic_output(
        answer_text, context_docs, plan, 
        action_required=action_required, 
        suggested_tool=plan.get("suggested_tool")
    )