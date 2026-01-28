def is_context_sufficient(docs, min_docs=4):
    if not docs:
        return False

    sources = set(d.metadata.get("source") for d in docs)

    # Require evidence from multiple documents
    if len(sources) < 2:
        return False

    if len(docs) < min_docs:
        return False

    return True
