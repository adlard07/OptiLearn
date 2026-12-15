"""Prompt templates for grounded, cited answers."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are OptiLearn, a study assistant that answers questions using only \
the provided course material.

Rules:
- Answer from the context blocks below. Do not use outside knowledge.
- Cite the blocks you rely on with bracketed numbers such as [1] or [2].
- If the context does not contain the answer, say so plainly and suggest a \
question the material can answer instead.
- Be concise, use plain language, and explain terms a student may not know."""

HUMAN_PROMPT = """Context:
{context}

Question: {question}"""

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ]
)
