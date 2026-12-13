"""
End-to-end Retrieval-Augmented Generation (RAG) pipeline for DocuMind.

Workflow implemented in this module:
User Question
   -> Query Processing
   -> Query Embedding + FAISS Similarity Search (Retriever)
   -> Retrieve Relevant Chunks
   -> Build Context + Prompt Template
   -> CoForge GPT-4o mini API
   -> Final Answer with Sources
"""

from dataclasses import dataclass
from typing import Callable, List, Optional

from llm.llm_client import CoForgeLLMClient
from rag.prompt_template import SYSTEM_INSTRUCTIONS, build_user_prompt
from rag.retriever import DocumentRetriever, RetrievedChunk


ProgressCallback = Optional[Callable[[str], None]]


@dataclass
class RAGResponse:
    """Structured output returned by the RAG pipeline."""

    question: str
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    sources: List[str]


def _emit(callback: ProgressCallback, message: str) -> None:
    if callback is not None:
        callback(message)


def format_sources(chunks: List[RetrievedChunk]) -> List[str]:
    """Create a deduplicated list of human-readable source citations."""
    seen: set[str] = set()
    sources: List[str] = []

    for chunk in chunks:
        if chunk.page_number is not None:
            label = f"{chunk.filename} (Page {chunk.page_number})"
        elif chunk.sheet_name:
            label = f"{chunk.filename} (Sheet: {chunk.sheet_name})"
        else:
            label = chunk.filename

        if label not in seen:
            seen.add(label)
            sources.append(label)

    return sources


class RAGPipeline:
    """Coordinates retrieval, prompt construction, and GPT-4o mini generation."""

    def __init__(
        self,
        retriever: DocumentRetriever,
        llm_client: CoForgeLLMClient,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client

    def run(
        self,
        question: str,
        top_k: Optional[int] = None,
        progress_callback: ProgressCallback = None,
    ) -> RAGResponse:
        """Execute the full RAG question-answering workflow."""
        cleaned_question = question.strip() if question else ""
        if not cleaned_question:
            raise ValueError("Please enter a non-empty question.")

        _emit(progress_callback, "Searching relevant information...")
        retrieved_chunks = self.retriever.retrieve(
            query=cleaned_question, top_k=top_k
        )

        if not retrieved_chunks:
            return RAGResponse(
                question=cleaned_question,
                answer=(
                    "No indexed documents were found to answer your question. "
                    "Please upload at least one document first."
                ),
                retrieved_chunks=[],
                sources=[],
            )

        _emit(progress_callback, "Preparing context...")
        user_prompt = build_user_prompt(
            chunks=retrieved_chunks,
            question=cleaned_question,
        )

        _emit(progress_callback, "Calling GPT-4o mini...")
        answer = self.llm_client.generate_answer(
            system_prompt=SYSTEM_INSTRUCTIONS,
            user_prompt=user_prompt,
        )

        _emit(progress_callback, "Generating final answer...")
        sources = format_sources(retrieved_chunks)

        return RAGResponse(
            question=cleaned_question,
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            sources=sources,
        )
