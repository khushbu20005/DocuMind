"""
Prompt template and context formatting for DocuMind using LangChain PromptTemplate.

Good prompt engineering ensures the LLM stays grounded in the retrieved document
chunks, avoids inventing facts, and cites its sources clearly.
"""

from typing import List

from langchain_core.prompts import PromptTemplate

from rag.retriever import RetrievedChunk


SYSTEM_INSTRUCTIONS = """You are DocuMind, an accurate and reliable AI Document Assistant.

Follow these strict rules:
1. Answer the user's question ONLY using the provided Document Context below.
2. Do NOT use outside knowledge, guess, or invent facts that are not supported by the context.
3. If the Document Context does not contain enough information to answer the question, clearly state:
   "I could not find this information in the uploaded documents."
4. Keep your answer clear, concise, and helpful.
5. Always mention the source filename (and page number or sheet name if available) when referencing facts."""


RAG_USER_PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "Document Context:\n"
        "-----------------\n"
        "{context}\n"
        "-----------------\n\n"
        "User Question:\n"
        "{question}\n\n"
        "Answer based strictly on the Document Context above, including source references:"
    ),
)


def format_context(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks into a readable context block with source headers."""
    if not chunks:
        return "No relevant document context was found."

    formatted_blocks: List[str] = []
    for index, chunk in enumerate(chunks, start=1):
        location_parts = [f"File: {chunk.filename}"]
        if chunk.page_number is not None:
            location_parts.append(f"Page: {chunk.page_number}")
        if chunk.sheet_name:
            location_parts.append(f"Sheet: {chunk.sheet_name}")

        header = f"[Source {index} | {' | '.join(location_parts)}]"
        formatted_blocks.append(f"{header}\n{chunk.text}")

    return "\n\n".join(formatted_blocks)


def build_user_prompt(chunks: List[RetrievedChunk], question: str) -> str:
    """Render the final user prompt string using LangChain's PromptTemplate."""
    context_text = format_context(chunks)
    return RAG_USER_PROMPT_TEMPLATE.format(
        context=context_text,
        question=question.strip(),
    )
