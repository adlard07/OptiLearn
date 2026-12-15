"""Streamlit UI: upload PDFs, chat with the material, inspect citations."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore

from ..config import Settings, get_settings
from ..embeddings import EmbeddingConfigError, get_embeddings
from ..ingest.pipeline import IngestResult, ingest_pdf
from ..rag.chain import answer_question
from ..vectorstore import (
    VectorStoreError,
    clear_namespace,
    get_vector_store,
)


@st.cache_resource(show_spinner=False)
def _services() -> tuple[Settings, Embeddings, PineconeVectorStore]:
    """Connect once per session and reuse the store across reruns."""
    settings = get_settings()
    embeddings = get_embeddings(settings)
    store = get_vector_store(settings, embeddings)
    return settings, embeddings, store


def _save_upload(uploaded: object, settings: Settings) -> Path:
    destination = settings.raw_data_dir / Path(uploaded.name).name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(uploaded.getbuffer())
    return destination


def _ingest_uploads(
    uploads: list[object],
    settings: Settings,
    embeddings: Embeddings,
    store: PineconeVectorStore,
) -> None:
    results: list[IngestResult] = []
    failures: list[str] = []

    with st.status("Indexing PDFs...", expanded=True) as status:
        for upload in uploads:
            st.write(f"Processing `{upload.name}`")
            try:
                path = _save_upload(upload, settings)
                result = ingest_pdf(path, settings=settings, embeddings=embeddings, store=store)
            except Exception as exc:  # noqa: BLE001 - one bad file should not stop the rest
                failures.append(f"{upload.name}: {exc}")
                st.write(f"Failed: {upload.name}")
            else:
                results.append(result)
                detail = f"Indexed {result.chunks} chunks from {result.pages} pages"
                if result.ocr_pages:
                    detail += f" - OCR used on {result.ocr_pages} scanned page(s)"
                st.write(detail)

        status.update(
            label="Indexing finished" if not failures else "Indexing finished with errors",
            state="complete" if not failures else "error",
        )

    for result in results:
        st.session_state.ingested.append(
            {
                "source": result.source,
                "pages": result.pages,
                "chunks": result.chunks,
                "kind": result.kind,
                "ocr_pages": result.ocr_pages,
            }
        )

    if results:
        st.success(f"Added {len(results)} document(s) to the knowledge base.")
    for failure in failures:
        st.error(failure)


def _render_citation(citation: dict[str, object]) -> None:
    page = int(citation.get("page") or 0)
    suffix = f" · page {page}" if page else ""
    st.markdown(f"**[{citation['index']}] {citation['source']}**{suffix}")
    st.caption(str(citation.get("snippet", "")))


def _render_message(message: dict[str, object]) -> None:
    with st.chat_message(str(message["role"])):
        st.markdown(str(message["content"]))
        citations = message.get("citations") or []
        if citations:
            with st.expander(f"Sources ({len(citations)})"):
                for citation in citations:
                    _render_citation(citation)


def _sidebar(
    settings: Settings,
    embeddings: Embeddings,
    store: PineconeVectorStore,
) -> None:
    with st.sidebar:
        st.header("Course material")
        uploads = st.file_uploader(
            "Upload PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            help="Files are stored in data/raw and indexed into Pinecone.",
        )
        if st.button("Index uploads", type="primary", disabled=not uploads):
            _ingest_uploads(uploads or [], settings, embeddings, store)

        if st.session_state.ingested:
            st.subheader("Indexed this session")
            for item in st.session_state.ingested:
                method = "OCR" if item.get("ocr_pages") else "text"
                st.markdown(
                    f"- `{item['source']}` - {item['pages']} pages, "
                    f"{item['chunks']} chunks ({method})"
                )

        st.divider()
        st.subheader("Retrieval")
        st.session_state.top_k = st.slider(
            "Chunks to retrieve",
            min_value=1,
            max_value=10,
            value=settings.top_k,
            help="More chunks give broader context but cost more tokens.",
        )

        st.divider()
        st.subheader("Danger zone")
        confirmed = st.checkbox("I understand this deletes every indexed chunk")
        if st.button("Reset knowledge base", disabled=not confirmed):
            with st.spinner("Deleting vectors..."):
                clear_namespace(store)
            st.session_state.ingested = []
            st.session_state.messages = []
            st.success("Knowledge base cleared.")

        st.caption(
            f"Index `{settings.pinecone_index_name}` · "
            f"namespace `{settings.pinecone_namespace}`"
        )


def main() -> None:
    st.set_page_config(page_title="OptiLearn", page_icon="📚", layout="wide")
    st.title("📚 OptiLearn")
    st.caption(
        "Ask questions about your course PDFs. Answers are grounded in the "
        "material and cite the pages they came from."
    )

    settings = get_settings()

    missing = settings.missing_keys()
    if missing:
        st.warning("Add your API keys to `.env` before using the app.")
        st.code("\n".join(f"{name}=" for name in missing), language="bash")
        st.caption("Restart the app after editing `.env`.")
        st.stop()

    with st.spinner("Connecting to Pinecone..."):
        try:
            settings, embeddings, store = _services()
        except (EmbeddingConfigError, VectorStoreError) as exc:
            st.error(str(exc))
            st.stop()
        except Exception as exc:  # noqa: BLE001 - surface setup problems clearly
            st.error(f"Could not connect to Pinecone: {exc}")
            st.stop()

    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("ingested", [])
    st.session_state.setdefault("top_k", settings.top_k)

    _sidebar(settings, embeddings, store)

    if not st.session_state.messages:
        st.info("Upload a PDF from the sidebar, index it, then ask a question below.")

    for message in st.session_state.messages:
        _render_message(message)

    question = st.chat_input("Ask about your course material")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving sources and writing an answer..."):
            try:
                answer = answer_question(
                    question,
                    settings=settings,
                    store=store,
                    top_k=st.session_state.top_k,
                )
            except Exception as exc:  # noqa: BLE001 - keep the chat usable
                st.error(f"Could not answer: {exc}")
                return

        st.markdown(answer.text)
        citations = answer.citation_dicts()
        if citations:
            with st.expander(f"Sources ({len(citations)})"):
                for citation in citations:
                    _render_citation(citation)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer.text, "citations": citations}
    )
