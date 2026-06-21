from __future__ import annotations

import re
from typing import Any

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "get",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "me",
    "my",
    "need",
    "of",
    "on",
    "or",
    "our",
    "should",
    "so",
    "the",
    "their",
    "to",
    "use",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
    "you",
    "your",
}


def tokenize(text: str) -> set[str]:
    """Convert text into searchable tokens."""

    text = text.lower()

    words = re.findall(r"\b[\w']+\b", text)

    tokens = set()

    for word in words:
        word = word.strip("'")

        if len(word) <= 1:
            continue

        if word in STOPWORDS:
            continue

        tokens.add(word)

    return tokens


def document_search_text(document: dict[str, Any]) -> str:
    """Combine title, category, tags and body text."""

    return (
        document["title"]
        + " "
        + document["category"]
        + " "
        + " ".join(document["tags"])
        + " "
        + document["text"]
    )


def score_document(query: str, document: dict[str, Any]) -> dict[str, Any]:
    """Score document based on keyword overlap."""

    query_tokens = tokenize(query)

    document_tokens = tokenize(document_search_text(document))

    title_tokens = tokenize(document["title"])

    matched_terms = query_tokens.intersection(document_tokens)

    score = len(matched_terms)

    for token in query_tokens:
        if token in title_tokens:
            score += 0.5

    return {
        "document": document,
        "score": score,
        "matched_terms": list(matched_terms),
    }


def retrieve_context(
    query: str,
    documents: list[dict[str, Any]],
    limit: int = 2,
    minimum_score: float = 1.0,
) -> list[dict[str, Any]]:
    """Return the most relevant documents."""

    matches = []

    for document in documents:
        result = score_document(query, document)

        if result["score"] >= minimum_score:
            matches.append(result)

    matches.sort(key=lambda x: x["score"], reverse=True)

    return matches[:limit]


def format_context(context_matches: list[dict[str, Any]]) -> str:
    """Format retrieved documents into prompt context."""

    if not context_matches:
        return "No relevant context found."

    sections = []

    for match in context_matches:
        document = match["document"]

        section = (
            f"Source ID: {document['id']}\n"
            f"Title: {document['title']}\n"
            f"Category: {document['category']}\n"
            f"Content: {document['text']}"
        )

        sections.append(section)

    return "\n\n".join(sections)


def build_prompt(query: str, context_matches: list[dict[str, Any]]) -> str:
    """Build prompt for model."""

    context = format_context(context_matches)

    prompt = f"""
Instructions:
Use only the provided context to answer the question.
Do not invent information that is not present in the context.

Context:
{context}

Question:
{query}

Response requirements:
Provide a clear answer using only the context above.
"""

    return prompt


def source_metadata(match: dict[str, Any]) -> dict[str, str]:
    """Return safe source metadata."""

    document = match["document"]

    return {
        "id": document["id"],
        "title": document["title"],
    }