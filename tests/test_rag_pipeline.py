"""
Tests for FAISS storage, retrieval, RAG pipeline, configuration, and API error handling.

Offline tests use deterministic fake embeddings and mocked HTTP requests so they
run reliably without company API credentials. Live API tests are separated and
only run when RUN_LIVE_API_TESTS=1 is set in the environment.
"""

import os
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest
import requests
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config.settings import Settings
from embeddings.embedding_client import CoForgeEmbeddingClient, EmbeddingAPIError
from llm.llm_client import CoForgeLLMClient, LLMAPIError
from rag.rag_pipeline import RAGPipeline
from rag.retriever import DocumentRetriever
from vector_store.faiss_manager import FAISSManager


class OfflineDeterministicEmbeddings(Embeddings):
    """
    Lightweight offline embedding model for unit tests only.
    Converts text into a fixed 6-dimensional vector based on keyword presence.
    """

    KEYWORDS = ["leave", "holiday", "hybrid", "office", "security", "laptop"]

    def _embed(self, text: str) -> List[float]:
        lowered = text.lower()
        vec = [float(lowered.count(kw)) for kw in self.KEYWORDS]
        # Avoid zero vector so distances remain meaningful
        vec.append(1.0)
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def test_faiss_create_save_reload_retrieve_and_delete(tmp_path: Path) -> None:
    index_dir = tmp_path / "faiss_index"
    embeddings = OfflineDeterministicEmbeddings()
    manager = FAISSManager(index_path=str(index_dir), embedding_client=embeddings)

    # Initially no index exists
    assert manager.load_index() is False
    assert manager.similarity_search("annual leave", top_k=3) == []

    chunks = [
        Document(
            page_content="Full-time employees get 20 days of annual leave and 10 holidays.",
            metadata={
                "filename": "policy.txt",
                "file_type": "txt",
                "page_number": None,
                "document_id": "policy_001",
                "chunk_index": 0,
            },
        ),
        Document(
            page_content="All company laptops must enable full-disk encryption for security.",
            metadata={
                "filename": "security.pdf",
                "file_type": "pdf",
                "page_number": 3,
                "document_id": "security_002",
                "chunk_index": 0,
            },
        ),
    ]

    summary = manager.add_chunks(chunks)
    assert summary["added_chunks"] == 2
    assert set(summary["added_documents"]) == {"policy.txt", "security.pdf"}
    assert (index_dir / "index.faiss").exists()
    assert (index_dir / "index.pkl").exists()

    # Duplicate upload should be skipped
    dup_summary = manager.add_chunks(chunks)
    assert dup_summary["added_chunks"] == 0
    assert set(dup_summary["skipped_duplicates"]) == {"policy.txt", "security.pdf"}

    # Reload in a brand-new FAISSManager instance (simulates app restart)
    reloaded = FAISSManager(index_path=str(index_dir), embedding_client=embeddings)
    assert reloaded.load_index() is True
    assert len(reloaded.list_documents()) == 2

    retriever = DocumentRetriever(faiss_manager=reloaded, top_k=1)
    results = retriever.retrieve("How many annual leave holidays do employees get?")
    assert len(results) == 1
    assert results[0].filename == "policy.txt"

    # Delete one document and verify only the other remains
    assert reloaded.delete_document("policy.txt") is True
    assert len(reloaded.list_documents()) == 1
    assert reloaded.list_documents()[0]["filename"] == "security.pdf"

    # Delete remaining document and verify index files are cleaned up
    assert reloaded.delete_document("security_002") is True
    assert reloaded.list_documents() == []
    assert not (index_dir / "index.faiss").exists()


def test_rag_pipeline_end_to_end_offline(tmp_path: Path) -> None:
    index_dir = tmp_path / "faiss_index"
    embeddings = OfflineDeterministicEmbeddings()
    manager = FAISSManager(index_path=str(index_dir), embedding_client=embeddings)

    manager.add_chunks(
        [
            Document(
                page_content="Employees work hybrid three days in the office per week.",
                metadata={
                    "filename": "handbook.pdf",
                    "file_type": "pdf",
                    "page_number": 4,
                    "document_id": "handbook_1",
                    "chunk_index": 0,
                },
            )
        ]
    )

    retriever = DocumentRetriever(faiss_manager=manager, top_k=3)
    settings = Settings(
        coforge_llm_api_url="https://quasarmarket.coforge.com/qag/llmrouter-api/v2/chat/completion",
        coforge_llm_model="GPT-4o-mini",
        coforge_llm_api_key="test-key",
    )
    llm_client = CoForgeLLMClient(settings)

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "Employees follow a hybrid schedule with 3 office days per week (handbook.pdf, Page 4)."
                }
            }
        ]
    }

    with patch("llm.llm_client.requests.post", return_value=mock_response) as mock_post:
        pipeline = RAGPipeline(retriever=retriever, llm_client=llm_client)
        result = pipeline.run("What is the hybrid office policy?")

    mock_post.assert_called_once()
    assert "hybrid" in result.answer.lower()
    assert result.sources == ["handbook.pdf (Page 4)"]


def test_missing_configuration_raises_clear_errors() -> None:
    empty_settings = Settings(
        coforge_llm_api_url="",
        coforge_llm_model="",
        coforge_llm_api_key="",
        coforge_embedding_api_url="",
        coforge_embedding_model="",
        coforge_embedding_api_key="",
    )

    llm_client = CoForgeLLMClient(empty_settings)
    ok_llm, msg_llm = llm_client.test_connection()
    assert ok_llm is False
    assert "COFORGE_LLM_API_KEY" in msg_llm

    emb_client = CoForgeEmbeddingClient(empty_settings)
    ok_emb, msg_emb = emb_client.test_connection()
    assert ok_emb is False
    assert "COFORGE_EMBEDDING_API_URL" in msg_emb


def test_api_error_handling_http_and_timeout() -> None:
    settings = Settings(
        coforge_llm_api_url="https://example.invalid/llm",
        coforge_llm_model="GPT-4o-mini",
        coforge_llm_api_key="dummy",
        coforge_embedding_api_url="https://example.invalid/embed",
        coforge_embedding_model="text-embedding",
        coforge_embedding_api_key="dummy",
    )

    llm_client = CoForgeLLMClient(settings)
    emb_client = CoForgeEmbeddingClient(settings)

    # HTTP 401 error
    unauthorized = MagicMock(status_code=401, text="Unauthorized")
    with patch("llm.llm_client.requests.post", return_value=unauthorized):
        with pytest.raises(LLMAPIError, match="HTTP 401"):
            llm_client.generate_answer("sys", "user")

    # Timeout error on embedding API
    with patch(
        "embeddings.embedding_client.requests.post",
        side_effect=requests.Timeout("timed out"),
    ):
        with pytest.raises(EmbeddingAPIError, match="timed out"):
            emb_client.embed_query("hello")


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_API_TESTS") != "1",
    reason="Live CoForge API tests run only when RUN_LIVE_API_TESTS=1 and .env credentials are set.",
)
def test_live_coforge_connections() -> None:
    settings = Settings.from_env()
    llm_ok, llm_msg = CoForgeLLMClient(settings).test_connection()
    emb_ok, emb_msg = CoForgeEmbeddingClient(settings).test_connection()
    assert llm_ok, llm_msg
    assert emb_ok, emb_msg
