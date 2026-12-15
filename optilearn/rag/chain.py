"""Retrieve -> prompt -> Groq chain that returns an answer plus citations."""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore

from ..config import Settings, get_settings
from ..embeddings import get_embeddings
from ..vectorstore import get_vector_store, is_missing_namespace_error
from .context import Citation, build_citations, format_context
from .prompts import QA_PROMPT

NO_CONTEXT_MESSAGE = (
    "I could not find anything about that in the uploaded material. "
    "Try uploading a relevant PDF or rephrasing the question."
)


class GenerationError(RuntimeError):
    """Raised when the chat provider is not configured or fails."""


@dataclass(slots=True)
class Answer:
    """An answer with the sources it was grounded in."""

    text: str
    citations: list[Citation] = field(default_factory=list)
    question: str = ""

    def citation_dicts(self) -> list[dict[str, object]]:
        return [
            {
                "index": citation.index,
                "source": citation.source,
                "page": citation.page,
                "snippet": citation.snippet,
            }
            for citation in self.citations
        ]


def get_llm(settings: Settings) -> ChatGroq:
    if not settings.groq_api_key.strip():
        raise GenerationError("GROQ_API_KEY is missing. Add your Groq key to .env.")
    return ChatGroq(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.groq_api_key,
    )


def build_chain(settings: Settings) -> Runnable:
    """LCEL chain: prompt -> chat model -> plain text."""
    return QA_PROMPT | get_llm(settings) | StrOutputParser()


def answer_question(
    question: str,
    settings: Settings | None = None,
    store: PineconeVectorStore | None = None,
    top_k: int | None = None,
    chain: Runnable | None = None,
) -> Answer:
    """Retrieve relevant chunks and generate a grounded answer."""
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty.")

    settings = settings or get_settings()
    if store is None:
        embeddings = get_embeddings(settings)
        store = get_vector_store(settings, embeddings)

    try:
        documents: list[Document] = store.similarity_search(
            question, k=top_k or settings.top_k
        )
    except Exception as exc:  # noqa: BLE001 - an empty namespace is not an error
        if not is_missing_namespace_error(exc):
            raise
        documents = []

    if not documents:
        return Answer(text=NO_CONTEXT_MESSAGE, citations=[], question=question)

    chain = chain or build_chain(settings)
    text = chain.invoke({"context": format_context(documents), "question": question})
    return Answer(
        text=text.strip(),
        citations=build_citations(documents),
        question=question,
    )
