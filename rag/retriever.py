"""
Similarity-based document retriever for DocuMind.

CONCEPT EXPLANATIONS:
1. What is a retriever?
   A retriever is the component responsible for finding the most relevant pieces
   of stored information for a given user question before the LLM writes an answer.

2. What is similarity search?
   Both document chunks and the user's question are converted into numeric vectors
   (embeddings). Similarity search compares the question vector against all stored
   chunk vectors in FAISS to find the closest matches by semantic meaning.

3. What is Top-K?
   Top-K is the maximum number of most-similar chunks returned by the retriever
   (default: K = 3).

4. What happens when Top-K increases?
   - More context is sent to the LLM, which can help when an answer spans
     multiple sections of a document.
   - However, larger K values also include lower-ranked, potentially noisy chunks,
     increase prompt token usage/cost, and can distract the LLM.

5. What happens when irrelevant chunks are retrieved?
   If retrieved chunks do not actually answer the question, the LLM may either
   give an incomplete answer, get confused by unrelated details, or—if not
   instructed carefully—hallucinate. Good chunking and strict prompts mitigate this.
"""

from dataclasses import dataclass
from typing import List, Optional

from vector_store.faiss_manager import FAISSManager


@dataclass
class RetrievedChunk:
    """Represents a single retrieved chunk with its metadata and similarity score."""

    text: str
    filename: str
    file_type: str
    page_number: Optional[int]
    sheet_name: Optional[str]
    document_id: str
    chunk_index: Optional[int]
    similarity_score: float


class DocumentRetriever:
    """Retrieves the Top-K most relevant document chunks from FAISS."""

    def __init__(self, faiss_manager: FAISSManager, top_k: int = 3) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        self.faiss_manager = faiss_manager
        self.top_k = top_k

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> List[RetrievedChunk]:
        """Convert query to vector via FAISSManager and return Top-K chunks."""
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        k = top_k if top_k is not None else self.top_k
        results = self.faiss_manager.similarity_search(query=query.strip(), top_k=k)

        retrieved: List[RetrievedChunk] = []
        for doc, score in results:
            meta = doc.metadata or {}
            retrieved.append(
                RetrievedChunk(
                    text=doc.page_content,
                    filename=str(meta.get("filename", "Unknown")),
                    file_type=str(meta.get("file_type", "unknown")),
                    page_number=meta.get("page_number"),
                    sheet_name=meta.get("sheet_name"),
                    document_id=str(meta.get("document_id", "unknown")),
                    chunk_index=meta.get("chunk_index"),
                    similarity_score=float(score),
                )
            )
        return retrieved
