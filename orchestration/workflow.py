"""
AI Orchestration Layer for DocuMind.

REAL-WORLD ANALOGY:
Think of orchestration like a head chef or project manager in a kitchen:
- The document loader reads ingredients (files).
- The chunker prepares portions (chunks).
- The embedding client translates portions into numeric coordinates.
- FAISS acts as the organized pantry/storage.
- The retriever fetches relevant portions.
- GPT-4o mini acts as the expert writer producing the final response.

Orchestration does NOT replace the LLM, RAG, or LangChain. Instead, it
coordinates these independent modules in the right order and handles
progress updates and errors cleanly.
"""

from typing import Callable, Dict, List, Optional, Tuple

from config.settings import Settings
from document_processing.chunking import split_documents
from document_processing.document_loader import load_multiple_documents
from embeddings.embedding_client import CoForgeEmbeddingClient
from llm.llm_client import CoForgeLLMClient
from rag.rag_pipeline import RAGPipeline, RAGResponse
from rag.retriever import DocumentRetriever, RetrievedChunk
from vector_store.faiss_manager import FAISSManager


ProgressCallback = Optional[Callable[[str], None]]


def _emit(callback: ProgressCallback, message: str) -> None:
    if callback is not None:
        callback(message)


class DocuMindOrchestrator:
    """Coordinates document ingestion, vector storage, retrieval, and QA."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings.from_env()
        self.embedding_client = CoForgeEmbeddingClient(self.settings)
        self.faiss_manager = FAISSManager(
            index_path=self.settings.faiss_index_path,
            embedding_client=self.embedding_client,
        )
        self.retriever = DocumentRetriever(
            faiss_manager=self.faiss_manager,
            top_k=self.settings.top_k,
        )
        self.llm_client = CoForgeLLMClient(self.settings)
        self.rag_pipeline = RAGPipeline(
            retriever=self.retriever,
            llm_client=self.llm_client,
        )
        self.last_retrieved_chunks: List[RetrievedChunk] = []
        self.last_question: str = ""

    def initialize(self) -> Tuple[bool, str]:
        """Attempt to load any previously saved FAISS index on startup."""
        try:
            loaded = self.faiss_manager.load_index()
            if loaded:
                doc_count = len(self.faiss_manager.list_documents())
                return True, f"Loaded existing FAISS index ({doc_count} document(s))."
            return False, "No existing FAISS index found. Ready for new documents."
        except Exception as exc:
            return False, f"Warning: Could not load saved FAISS index: {exc}"

    def ingest_documents(
        self,
        file_paths: List[str],
        progress_callback: ProgressCallback = None,
    ) -> Dict[str, object]:
        """
        Run the complete ingestion workflow:
        load -> clean -> chunk -> embed -> store in FAISS.
        """
        _emit(progress_callback, "Loading document...")
        _emit(progress_callback, "Extracting document content...")
        _emit(progress_callback, "Cleaning text...")
        documents, load_errors = load_multiple_documents(file_paths)

        if not documents:
            return {
                "added_documents": [],
                "skipped_duplicates": [],
                "added_chunks": 0,
                "errors": load_errors,
            }

        # Filter out exact duplicates BEFORE calling the embedding API
        docs_to_process = []
        skipped_before_embed: List[str] = []
        seen_doc_ids: set[str] = set()

        for doc in documents:
            doc_id = str(doc.metadata.get("document_id", ""))
            filename = str(doc.metadata.get("filename", "unknown"))
            if self.faiss_manager.is_duplicate_document(doc_id) or doc_id in seen_doc_ids:
                if filename not in skipped_before_embed:
                    skipped_before_embed.append(filename)
            else:
                docs_to_process.append(doc)

        if not docs_to_process:
            return {
                "added_documents": [],
                "skipped_duplicates": skipped_before_embed,
                "added_chunks": 0,
                "errors": load_errors,
            }

        _emit(progress_callback, "Splitting into chunks...")
        chunks = split_documents(
            documents=docs_to_process,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=self.settings.separators,
        )

        _emit(progress_callback, "Generating embeddings...")
        _emit(progress_callback, "Saving vectors in FAISS...")
        store_result = self.faiss_manager.add_chunks(chunks)

        all_skipped = list(
            dict.fromkeys(skipped_before_embed + list(store_result["skipped_duplicates"]))
        )

        return {
            "added_documents": store_result["added_documents"],
            "skipped_duplicates": all_skipped,
            "added_chunks": store_result["added_chunks"],
            "errors": load_errors,
        }

    def ask_question(
        self,
        question: str,
        progress_callback: ProgressCallback = None,
    ) -> RAGResponse:
        """Run the RAG question-answering pipeline and cache retrieved chunks."""
        response = self.rag_pipeline.run(
            question=question,
            top_k=self.settings.top_k,
            progress_callback=progress_callback,
        )
        self.last_question = response.question
        self.last_retrieved_chunks = response.retrieved_chunks
        return response

    def retrieve_chunks(
        self,
        query: str,
        progress_callback: ProgressCallback = None,
    ) -> List[RetrievedChunk]:
        """Run retrieval without calling the LLM, useful for debugging and demos."""
        _emit(progress_callback, "Searching relevant information...")
        chunks = self.retriever.retrieve(query=query, top_k=self.settings.top_k)
        self.last_question = query.strip()
        self.last_retrieved_chunks = chunks
        return chunks

    def get_uploaded_documents(self) -> List[dict]:
        """Return metadata for all documents currently stored in FAISS."""
        return self.faiss_manager.list_documents()

    def delete_document(self, identifier: str) -> bool:
        """Delete a document from the FAISS store by filename or document_id."""
        return self.faiss_manager.delete_document(identifier)

    def update_chunking_parameters(
        self, chunk_size: int, chunk_overlap: int
    ) -> None:
        """Validate and update chunk_size and chunk_overlap."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.settings.chunk_size = chunk_size
        self.settings.chunk_overlap = chunk_overlap

    def update_retrieval_parameters(self, top_k: int) -> None:
        """Validate and update Top-K retrieval parameter."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        self.settings.top_k = top_k
        self.retriever.top_k = top_k

    def test_api_connections(self) -> Dict[str, Tuple[bool, str]]:
        """Test both the CoForge LLM API and CoForge Embedding API connections."""
        llm_ok, llm_msg = self.llm_client.test_connection()
        emb_ok, emb_msg = self.embedding_client.test_connection()
        return {
            "llm": (llm_ok, llm_msg),
            "embedding": (emb_ok, emb_msg),
        }
