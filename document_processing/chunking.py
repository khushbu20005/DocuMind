"""
Text chunking module for DocuMind using LangChain's RecursiveCharacterTextSplitter.

CONCEPT EXPLANATIONS:
1. What is a chunk?
   A chunk is a smaller, manageable piece of text extracted from a larger document.
   Instead of embedding an entire 50-page PDF as one vector, we break it into
   focused segments (for example, ~800 characters each).

2. Why do we split documents?
   - Embedding models and LLMs have token/context limits.
   - A single vector for an entire long document blurs together many unrelated
     topics, hurting search precision.
   - Smaller chunks let the retriever pull only the exact paragraphs relevant to
     the user's question.

3. Why is overlap needed?
   Important ideas or sentences often cross chunk boundaries. If Chunk 1 ends
   mid-explanation and Chunk 2 starts the next sentence, overlap (e.g., 150
   characters repeated between adjacent chunks) preserves context continuity so
   neither chunk loses the meaning at the boundary.

4. What happens when chunk size is too large?
   - Each chunk mixes multiple topics, making its embedding less specific.
   - Retrieved chunks bring extra irrelevant text into the LLM prompt, wasting
     context window space and potentially confusing the model.

5. What happens when chunk size is too small?
   - Sentences or facts get cut off from their surrounding context.
   - A single question may require pieces from many tiny chunks, and Top-K
     retrieval might miss critical details.

6. How can chunk overlap affect retrieval?
   - Moderate overlap (10%-20% of chunk size) improves recall across boundaries.
   - Too much overlap creates near-duplicate chunks, wastes storage/API calls,
     and causes Top-K results to return redundant copies of the same text.
"""

from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def split_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    separators: Optional[List[str]] = None,
) -> List[Document]:
    """
    Split loaded LangChain Documents into overlapping text chunks.

    Preserves all existing document metadata (filename, file_type, page_number,
    document_id, source) and adds `chunk_index` to each chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    if not documents:
        return []

    active_separators = separators if separators is not None else DEFAULT_SEPARATORS

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=active_separators,
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    # Filter out any blank chunks and attach a sequential chunk_index per document_id
    per_doc_counter: dict[str, int] = {}
    cleaned_chunks: List[Document] = []

    for chunk in chunks:
        content = chunk.page_content.strip()
        if not content:
            continue

        chunk.page_content = content
        doc_id = str(chunk.metadata.get("document_id", "unknown"))
        next_index = per_doc_counter.get(doc_id, 0)
        per_doc_counter[doc_id] = next_index + 1

        # Copy metadata dict so each chunk has its own independent metadata object
        metadata = dict(chunk.metadata)
        metadata["chunk_index"] = next_index
        chunk.metadata = metadata
        cleaned_chunks.append(chunk)

    return cleaned_chunks
