"""Offline tests for RecursiveCharacterTextSplitter chunking and metadata."""

import pytest
from langchain_core.documents import Document

from document_processing.chunking import split_documents


def test_split_documents_preserves_metadata_and_adds_chunk_index() -> None:
    long_text = " ".join(f"Sentence {i} discusses DocuMind architecture." for i in range(60))
    doc = Document(
        page_content=long_text,
        metadata={
            "filename": "architecture.pdf",
            "file_type": "pdf",
            "page_number": 2,
            "document_id": "architecture_1234567890",
            "source": "/tmp/architecture.pdf",
        },
    )

    chunks = split_documents([doc], chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert len(chunk.page_content) <= 300
        assert chunk.metadata["filename"] == "architecture.pdf"
        assert chunk.metadata["page_number"] == 2
        assert chunk.metadata["document_id"] == "architecture_1234567890"
        assert chunk.metadata["chunk_index"] == idx


def test_split_documents_respects_overlap() -> None:
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"
    doc = Document(page_content=text, metadata={"document_id": "alpha_1"})

    chunks = split_documents([doc], chunk_size=25, chunk_overlap=5, separators=[""])
    assert len(chunks) >= 2
    # The end of chunk 0 should overlap with the start of chunk 1
    tail = chunks[0].page_content[-5:]
    assert chunks[1].page_content.startswith(tail)


def test_split_documents_validates_parameters() -> None:
    doc = Document(page_content="Hello world", metadata={"document_id": "d1"})

    with pytest.raises(ValueError, match="chunk_size"):
        split_documents([doc], chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="negative"):
        split_documents([doc], chunk_size=100, chunk_overlap=-1)

    with pytest.raises(ValueError, match="smaller than chunk_size"):
        split_documents([doc], chunk_size=100, chunk_overlap=100)
