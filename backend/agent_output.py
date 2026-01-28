def format_agentic_output(answer_text, docs, plan):
    evidence = []

    for d in docs[:5]:
        evidence.append({
            "source": d.metadata.get("source"),
            "page": d.metadata.get("page_number"),
            "snippet": d.page_content[:200]
        })

    confidence = round(min(1.0, 0.6 + (0.1 * len(evidence))), 2)

    return {
        "answer": answer_text,
        "mode": plan["output_type"],
        "confidence": confidence,
        "evidence": evidence,
        "action_required": plan["output_type"] in ["risk_brief", "checklist"]
    }
