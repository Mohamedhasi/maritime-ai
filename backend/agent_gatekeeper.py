# agent_gatekeeper.py

def check_safety(plan: dict, draft_content: str = "") -> dict:
    """
    Analyzes the plan and draft content to decide if HITL (Human-in-the-Loop) 
    approval is required.
    """
    safety_report = {
        "requires_approval": False,
        "warning": None,
        "is_safe": True
    }

    output_type = plan.get("output_type")
    tool = plan.get("suggested_tool")

    # RULE 1: Emails always require approval
    if output_type == "email_draft" or tool == "send_email":
        safety_report["requires_approval"] = True
        safety_report["warning"] = "Action Blocked: User approval required before sending email."

    # RULE 2: Checklists saving to file require approval
    elif output_type == "checklist" and tool == "save_to_notepad":
        safety_report["requires_approval"] = True
        safety_report["warning"] = "Action Blocked: Review checklist before saving to official mission logs."

    # RULE 3: Keyword Check (Optional Safety Net)
    # If the LLM generated something dangerous in the draft, catch it here.
    if "CONFIDENTIAL" in draft_content or "SECRET" in draft_content:
        safety_report["requires_approval"] = True
        safety_report["warning"] = "Content Warning: Output contains sensitive keywords."

    return safety_report