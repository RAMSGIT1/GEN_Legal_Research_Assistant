"""Retrieval and evidence-grounded generation."""

import re

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.messages import SystemMessage, HumanMessage


ABSTAIN = (
    "I cannot answer this from the available documents. "
    "Please provide relevant legislation or guidance."
)

DISCLAIMER = (
    "Research assistance only; not legal advice. "
    "Verify the source, jurisdiction and current law."
)


SYSTEM = """
You are a legal document research assistant.

Answer the user's question using ONLY the provided
document passages.

Instructions:

1. Read all supplied passages carefully.
2. Find the relevant section that answers the question.
3. Provide a clear and direct answer.
4. Cite supporting evidence using [S1], [S2], etc.
5. Use previous conversation to understand follow-up questions.
6. Previous conversation is not legal evidence.
7. Do not invent facts, deadlines or citations.
8. If the answer is genuinely absent from all passages,
   respond exactly: INSUFFICIENT_EVIDENCE

Example:

Question: What is the response deadline?

Answer: The response deadline is 20 calendar days. [S1]

The example is only a formatting example.
Always use the actual supplied document.
"""


def build_index(chunks, embeddings):

    if not chunks:
        raise ValueError("No extractable document text found.")

    return FAISS.from_documents(
        chunks,
        embeddings,
        normalize_L2=True,
        distance_strategy=DistanceStrategy.EUCLIDEAN_DISTANCE
    )


def retrieve(index, question, k=8, min_similarity=0.15):

    total_chunks = index.index.ntotal

    print("\n========== RETRIEVAL DEBUG ==========")
    print("Total indexed chunks:", total_chunks)

    if total_chunks == 0:
        return []

    # For small documents, retrieve every chunk.
    if total_chunks <= 10:
        search_k = total_chunks
    else:
        search_k = min(k, total_chunks)

    hits = index.similarity_search_with_score(
        question,
        k=search_k
    )

    results = []

    for doc, distance in hits:

        similarity = max(
            -1.0,
            min(1.0, 1.0 - float(distance) / 2.0)
        )

        print(
            "Source:",
            doc.metadata.get("source"),
            "| Page:",
            doc.metadata.get("page"),
            "| Similarity:",
            round(similarity, 3)
        )

        # Do not filter small documents during testing.
        if total_chunks <= 10 or similarity >= min_similarity:
            results.append((doc, similarity))

    print("Retrieved chunks:", len(results))
    print("=====================================\n")

    return results


def answer_question(
    index,
    llm,
    question,
    k=8,
    min_similarity=0.15,
    history=None,
    retrieval_query=None
):

    history = history or []

    # Retrieve document evidence
    hits = retrieve(
        index,
        retrieval_query or question,
        k,
        min_similarity
    )

    if not hits:
        print("DEBUG: No chunks retrieved.")

        return {
            "answer": ABSTAIN,
            "sources": []
        }

    sources = []
    passages = []

    for i, (doc, score) in enumerate(hits, 1):

        label = f"S{i}"

        source_name = doc.metadata.get(
            "source", "Unknown"
        )

        page = doc.metadata.get("page")

        sources.append({
            "label": label,
            "source": source_name,
            "page": page,
            "chunk_id": doc.metadata.get("chunk_id"),
            "similarity": round(score, 3),
            "text": doc.page_content
        })

        passages.append(
            f"[{label}]\n"
            f"Source: {source_name}\n"
            f"Page: {page or 'N/A'}\n"
            f"Content:\n{doc.page_content}"
        )

    # Prepare conversation history
    history_lines = []

    for message in history[-6:]:

        role = message.get("role", "assistant")

        content = (
            message.get("content")
            or message.get("answer")
            or ""
        )

        if content:
            history_lines.append(
                f"{role}: {content}"
            )

    history_text = "\n".join(history_lines)

    passage_text = "\n\n".join(passages)

    prompt = f"""
PREVIOUS CONVERSATION:
{history_text}

CURRENT QUESTION:
{question}

DOCUMENT PASSAGES:
{passage_text}

Read the document passages and answer the current question.

Use citations such as [S1] or [S2] for supporting evidence.

If the document contains the answer, provide it directly.
"""

    print("\n========== LLM DEBUG ==========")
    print("Question:", question)
    print("Passages sent:", len(passages))

    response = llm.invoke([
        SystemMessage(content=SYSTEM),
        HumanMessage(content=prompt)
    ])

    content = response.content

    # Handle different provider response formats
    if isinstance(content, list):

        parts = []

        for block in content:

            if isinstance(block, dict):
                parts.append(block.get("text", ""))

            elif isinstance(block, str):
                parts.append(block)

        content = "".join(parts)

    if not isinstance(content, str):
        content = str(content)

    content = content.strip()

    print("LLM RESPONSE:")
    print(content)
    print("===============================\n")

    # Check whether evidence is insufficient
    if "INSUFFICIENT_EVIDENCE" in content:

        print("DEBUG: LLM reported insufficient evidence.")

        return {
            "answer": ABSTAIN,
            "sources": []
        }

    # Extract citations
    labels = set(
        re.findall(r"\[(S\d+)\]", content)
    )

    valid_labels = {
        source["label"]
        for source in sources
    }

    print("Generated citations:", labels)
    print("Available citations:", valid_labels)

    # Do not silently reject missing citations
    if not labels:

        print("DEBUG: LLM generated no citations.")

        return {
            "answer": (
                "The model returned an answer without valid "
                "source citations. Please retry."
            ),
            "sources": []
        }

    if not labels.issubset(valid_labels):

        print("DEBUG: Invalid citation generated.")

        return {
            "answer": (
                "The model generated an invalid source citation. "
                "Please retry."
            ),
            "sources": []
        }

    cited_sources = [
        source
        for source in sources
        if source["label"] in labels
    ]

    return {
        "answer": content,
        "sources": cited_sources
    }