import hashlib
import streamlit as st

from src.documents import load_document, chunk_documents
from src.providers import (
    list_models,
    make_embeddings,
    make_chat,
    LOCAL_MODELS,
    CHAT_PROVIDERS,
    EMBED_PROVIDERS
)
from src.rag import build_index, answer_question, DISCLAIMER
from src.storage import (
    new_chat,
    list_chats,
    load_chat,
    save_chat,
    delete_chat
)
from src.pdf_export import export_chat


st.set_page_config(
    page_title="Legal Document Research Assistant",
    page_icon="⚖️",
    layout="wide"
)

s = st.session_state

defaults = {
    "chat_id": None,
    "messages": [],
    "index": None,
    "llm": None,
    "chat_models": [],
    "embedding_models": [],
    "key_hash": "",
    "processed_signature": None,
    "chunk_count": 0,
    "last_error": None
}

for key, default in defaults.items():
    if key not in s:
        s[key] = default


st.title("⚖️ Legal Document Research Assistant")
st.caption("GEN-04 · Evidence-grounded legal research")
st.info(DISCLAIMER)


with st.sidebar:
    st.header("1. Model configuration")

    provider = st.selectbox(
        "LLM provider",
        CHAT_PROVIDERS
    )

    api_key = (
        ""
        if provider == "Ollama"
        else st.text_input(
            f"{provider} API key",
            type="password",
            key="llm_key_" + provider
        )
    )

    url = (
        st.text_input(
            "Ollama server URL",
            "http://localhost:11434",
            key="llm_url"
        )
        if provider == "Ollama"
        else ""
    )

    key_hash = hashlib.sha256(
        repr((provider, api_key, url)).encode()
    ).hexdigest()

    if key_hash != s.key_hash:
        s.chat_models = []
        s.key_hash = key_hash
        s.index = None
        s.llm = None
        s.processed_signature = None

    if st.button(
        "Load LLM models",
        disabled=not (api_key or provider == "Ollama")
    ):
        s.chat_models = []

        try:
            with st.spinner("Loading models..."):
                s.chat_models, _ = list_models(
                    api_key, provider, url
                )

            if not s.chat_models:
                st.warning("No compatible models found.")

        except Exception as e:
            st.error(f"Model discovery failed: {e}")

    chat_model = st.selectbox(
        "Chat model",
        s.chat_models or ["Load models first"],
        disabled=not s.chat_models
    )

    st.subheader("Embedding configuration")

    embedding_kind = st.selectbox(
        "Embedding provider",
        EMBED_PROVIDERS
    )

    emb_key = ""
    emb_url = ""

    if embedding_kind == "Local Sentence Transformers":
        embedding_model = st.selectbox(
            "Embedding model",
            LOCAL_MODELS
        )
        emb_ready = True
        st.caption("Local model downloads on first use.")

    else:
        if embedding_kind == "Ollama":
            emb_url = st.text_input(
                "Embedding Ollama URL",
                "http://localhost:11434"
            )

        elif embedding_kind == provider:
            emb_key = api_key
            st.caption("Reusing the LLM provider key.")

        else:
            emb_key = st.text_input(
                f"{embedding_kind} embedding API key",
                type="password",
                key="emb_key_" + embedding_kind
            )

        emb_sig = hashlib.sha256(
            repr(
                (embedding_kind, emb_key, emb_url)
            ).encode()
        ).hexdigest()

        if s.get("emb_sig") != emb_sig:
            s.embedding_models = []
            s.emb_sig = emb_sig

        if st.button(
            "Load embedding models",
            disabled=not (
                emb_key or embedding_kind == "Ollama"
            )
        ):
            s.embedding_models = []

            try:
                with st.spinner("Loading embedding models..."):
                    _, s.embedding_models = list_models(
                        emb_key, embedding_kind, emb_url
                    )

                if not s.embedding_models:
                    st.warning("No embedding models found.")

            except Exception as e:
                st.error(f"Embedding discovery failed: {e}")

        embedding_model = st.selectbox(
            "Embedding model",
            s.embedding_models or ["Load models first"],
            disabled=not s.embedding_models
        )

        emb_ready = bool(s.embedding_models)

    st.header("2. Documents")

    uploads = st.file_uploader(
        "Upload PDF, TXT or HTML",
        type=["pdf", "txt", "html", "htm"],
        accept_multiple_files=True
    )

    chunk_size = 1000
    overlap = 150
    k = 8
    threshold = 0.15

    sig = (
        key_hash,
        chat_model,
        embedding_kind,
        embedding_model,
        hashlib.sha256(
            repr((emb_key, emb_url)).encode()
        ).hexdigest(),
        chunk_size,
        overlap,
        tuple(
            (
                f.name,
                hashlib.sha256(f.getvalue()).hexdigest()
            )
            for f in uploads
        )
    )

    if s.processed_signature != sig:
        s.index = None
        s.llm = None
        s.processed_signature = None

    ready = bool(
        uploads
        and (api_key or provider == "Ollama")
        and s.chat_models
        and emb_ready
    )

    if st.button(
        "Process documents",
        disabled=not ready,
        type="primary"
    ):
        try:
            with st.spinner(
                "Extracting, chunking and indexing documents..."
            ):
                docs = []

                for f in uploads:
                    docs.extend(
                        load_document(f.name, f.getvalue())
                    )

                chunks = chunk_documents(
                    docs, chunk_size, overlap
                )

                emb = make_embeddings(
                    embedding_kind,
                    embedding_model,
                    emb_key,
                    emb_url
                )

                idx = build_index(chunks, emb)

                llm = make_chat(
                    chat_model,
                    api_key,
                    provider,
                    url
                )

                s.index = idx
                s.llm = llm
                s.processed_signature = sig
                s.chunk_count = len(chunks)
                s.last_error = None

            st.success(
                f"Processed {len(chunks)} chunks. Ready to chat."
            )

        except Exception as e:
            st.error(f"Processing failed: {e}")

    st.divider()
    st.header("Chat history")

    if st.button("＋ New chat", use_container_width=True):
        s.chat_id = new_chat()
        s.messages = []
        s.last_error = None
        st.rerun()

    chats = list_chats()
    ids = [row[0] for row in chats]

    if ids:
        chosen = st.selectbox(
            "Previous chats",
            ids,
            index=(
                ids.index(s.chat_id)
                if s.chat_id in ids
                else 0
            ),
            format_func=lambda cid: next(
                row[1] for row in chats if row[0] == cid
            )
        )

        if st.button("Open chat"):
            s.chat_id = chosen
            s.messages = load_chat(chosen) or []
            s.last_error = None
            st.rerun()

        if st.button("Delete selected chat"):
            delete_chat(chosen)

            if s.chat_id == chosen:
                s.chat_id = None
                s.messages = []
                s.last_error = None

            st.rerun()

    if s.messages:
        st.download_button(
            "Download current chat as PDF",
            export_chat(s.messages),
            file_name="legal_research_chat.pdf",
            mime="application/pdf",
            use_container_width=True
        )


if s.index is None:
    st.warning(
        "Load models, upload documents and click "
        "Process documents before asking a question."
    )
else:
    st.success(
        f"Knowledge base ready · {s.chunk_count} chunks · "
        f"{chat_model}"
    )


# Display saved messages, including older chat formats.
for message in s.messages:
    role = message.get("role", "assistant")
    content = (
        message.get("content")
        or message.get("answer")
        or ""
    )

    with st.chat_message(role):
        st.markdown(content)

        for source in message.get("sources") or []:
            with st.expander(
                f"[{source.get('label', '')}] "
                f"{source.get('source', 'Unknown')} · "
                f"page {source.get('page') or 'N/A'}"
            ):
                st.text(source.get("text", ""))
                st.caption(
                    f"Chunk {source.get('chunk_id')} · "
                    f"similarity {source.get('similarity')}"
                )


if s.last_error:
    st.error(s.last_error)


question = st.chat_input(
    "Ask a question about the processed documents",
    disabled=s.index is None
)

if question:
    s.last_error = None

    if s.chat_id is None:
        s.chat_id = new_chat()

    previous = list(s.messages)

    s.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            save_chat(s.chat_id, s.messages)

            with st.spinner(
                "Retrieving evidence and generating an answer..."
            ):
                recent = [
                    m.get("content") or m.get("answer") or ""
                    for m in previous
                    if m.get("role") == "user"
                ][-2:]

                retrieval_query = question

                if recent:
                    retrieval_query += (
                        "\nPrevious questions: "
                        + " ".join(recent)
                    )

                result = answer_question(
                    s.index,
                    s.llm,
                    question,
                    k,
                    threshold,
                    previous,
                    retrieval_query=retrieval_query
                )

            answer = result.get("answer") or "No answer generated."
            sources = result.get("sources") or []

            s.messages.append({
                "role": "assistant",
                "content": answer,
                "answer": answer,
                "sources": sources
            })

            st.markdown(answer)

            for source in sources:
                with st.expander(
                    f"[{source.get('label', '')}] "
                    f"{source.get('source', 'Unknown')} · "
                    f"page {source.get('page') or 'N/A'}"
                ):
                    st.text(source.get("text", ""))
                    st.caption(
                        f"Chunk {source.get('chunk_id')} · "
                        f"similarity {source.get('similarity')}"
                    )

            save_chat(s.chat_id, s.messages)

        except Exception as e:
            s.last_error = (
                f"Answer generation or saving failed: "
                f"{type(e).__name__}: {e}"
            )
            st.error(s.last_error)
            st.exception(e)

    # Do not rerun after an error, so the error stays visible.
    if s.last_error is None:
        st.rerun()