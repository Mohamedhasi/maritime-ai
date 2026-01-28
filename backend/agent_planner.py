# agent_planner.py

def plan_actions(query: str) -> dict:
    q = query.lower()

    # 1. Image Detection (Existing Logic)
    need_images = any(
        kw in q for kw in [
            "show", "image", "photo", "picture",
            "diagram", "figure", "visual",
            "compare", "comparison", "bow", "stern"
        ]
    )

    # 2. Rule Detection (Existing Logic)
    need_rules = any(
        kw in q for kw in [
            "rule", "regulation", "requirement",
            "procedure", "compliance"
        ]
    )

    # 3. Output Type & Tool Selection (Updated)
    suggested_tool = None
    output_type = "qa"  # Default

    # A. Detect Email Intent
    if any(kw in q for kw in ["draft mail", "draft email", "send email", "write a letter", "mail to"]):
        output_type = "email_draft"
        suggested_tool = "send_email"
        # Usually, if drafting an email, we prioritize text over images
        need_images = False 

    # B. Detect Checklist Intent
    elif any(kw in q for kw in ["checklist", "inspection checklist", "to-do list", "list of items"]):
        output_type = "checklist"
        suggested_tool = "save_to_notepad"
        # Checklists are text-heavy
        need_images = False

    # C. Detect Risk Briefing
    elif any(kw in q for kw in ["risk", "hazard", "briefing"]):
        output_type = "risk_brief"
        # Risk briefs often benefit from not having distracting images, or strictly relevant ones
    
    # D. Default QA
    else:
        output_type = "qa"

    return {
        "retrieve": True,
        "need_images": need_images,
        "need_rules": need_rules,
        "output_type": output_type,
        "suggested_tool": suggested_tool
    }