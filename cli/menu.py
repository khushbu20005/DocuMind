"""
Terminal-based User Interface (CLI) for DocuMind.

Runs strictly inside the VS Code / Windows PowerShell terminal with a clean,
menu-driven workflow and clear progress updates.
"""

from pathlib import Path
from typing import List

from embeddings.embedding_client import EmbeddingAPIError
from llm.llm_client import LLMAPIError
from orchestration.workflow import DocuMindOrchestrator
from rag.retriever import RetrievedChunk
from vector_store.faiss_manager import VectorStoreError


BANNER = """================================================
          DOCUMIND - AI DOCUMENT ASSISTANT
================================================"""

MENU_OPTIONS = """
1. Add Document
2. View Uploaded Documents
3. Ask a Question
4. View Retrieved Chunks
5. Change Chunking Parameters
6. Change Retrieval Parameters
7. Delete Document
8. Test LLM API Connection
9. Exit
"""


def print_progress(message: str) -> None:
    """Display step-by-step progress updates in the terminal."""
    print(f"  -> {message}")


def _parse_file_paths(raw_input: str) -> List[str]:
    """Parse one or more comma-separated file paths entered by the user."""
    return [part.strip().strip('"').strip("'") for part in raw_input.split(",") if part.strip()]


def _display_chunks(chunks: List[RetrievedChunk], question: str) -> None:
    """Print retrieved chunks with metadata and similarity scores."""
    if not chunks:
        print("\nNo retrieved chunks to display.")
        return

    print(f"\nRetrieved {len(chunks)} chunk(s) for query: \"{question}\"")
    print("-" * 60)
    for idx, chunk in enumerate(chunks, start=1):
        page_info = f"Page {chunk.page_number}" if chunk.page_number is not None else "N/A"
        sheet_info = f" | Sheet: {chunk.sheet_name}" if chunk.sheet_name else ""
        print(
            f"[{idx}] File: {chunk.filename} | Type: {chunk.file_type.upper()} | "
            f"Page: {page_info}{sheet_info} | L2 Distance: {chunk.similarity_score:.4f}"
        )
        print(chunk.text)
        print("-" * 60)


def handle_add_document(orchestrator: DocuMindOrchestrator) -> None:
    """Handle Option 1: Add one or more documents to DocuMind."""
    docs_dir = Path(orchestrator.settings.documents_dir)
    if docs_dir.exists():
        sample_files = [p.name for p in docs_dir.iterdir() if p.is_file()]
        if sample_files:
            print(f"\nFiles in {docs_dir}: {', '.join(sample_files)}")

    print("\nEnter one or more file paths (comma-separated) for PDF, TXT, CSV, or XLSX.")
    raw_paths = input("File path(s): ").strip()
    if not raw_paths:
        print("No file path provided.")
        return

    file_paths = _parse_file_paths(raw_paths)
    try:
        result = orchestrator.ingest_documents(
            file_paths=file_paths,
            progress_callback=print_progress,
        )
    except EmbeddingAPIError as exc:
        print(f"\n[Embedding API Error] {exc}")
        return
    except VectorStoreError as exc:
        print(f"\n[FAISS Error] {exc}")
        return
    except Exception as exc:
        print(f"\n[Error] Failed to process documents: {exc}")
        return

    print("\nIngestion Summary:")
    if result["added_documents"]:
        print(
            f"  Added ({result['added_chunks']} chunks): "
            f"{', '.join(result['added_documents'])}"
        )
    if result["skipped_duplicates"]:
        print(
            f"  Skipped duplicates: {', '.join(result['skipped_duplicates'])}"
        )
    if result["errors"]:
        print("  Errors:")
        for err in result["errors"]:
            print(f"    - {err}")


def handle_view_documents(orchestrator: DocuMindOrchestrator) -> None:
    """Handle Option 2: List all uploaded documents in the FAISS store."""
    docs = orchestrator.get_uploaded_documents()
    if not docs:
        print("\nNo documents have been indexed yet.")
        return

    print(f"\nUploaded Documents ({len(docs)}):")
    print("-" * 60)
    for idx, doc in enumerate(docs, start=1):
        print(
            f"{idx}. {doc.get('filename')} "
            f"[{str(doc.get('file_type', '')).upper()}] | "
            f"Chunks: {doc.get('chunk_count', 0)} | "
            f"ID: {doc.get('document_id')}"
        )
    print("-" * 60)


def handle_ask_question(orchestrator: DocuMindOrchestrator) -> None:
    """Handle Option 3: Ask a question using the full RAG pipeline."""
    question = input("\nEnter your question: ").strip()
    if not question:
        print("Question cannot be empty.")
        return

    try:
        response = orchestrator.ask_question(
            question=question,
            progress_callback=print_progress,
        )
    except (EmbeddingAPIError, LLMAPIError, VectorStoreError, ValueError) as exc:
        print(f"\n[Error] {exc}")
        return
    except Exception as exc:
        print(f"\n[Unexpected Error] {exc}")
        return

    print("\n" + "=" * 60)
    print("ANSWER:")
    print(response.answer)
    print("\nSOURCES:")
    if response.sources:
        for src in response.sources:
            print(f"  - {src}")
    else:
        print("  - None")
    print("=" * 60)


def handle_view_chunks(orchestrator: DocuMindOrchestrator) -> None:
    """Handle Option 4: View last retrieved chunks or search FAISS directly."""
    if orchestrator.last_retrieved_chunks:
        print(f"\nLast query: \"{orchestrator.last_question}\"")
        choice = input(
            "Press Enter to view those chunks, or type a new search query: "
        ).strip()
        if not choice:
            _display_chunks(
                orchestrator.last_retrieved_chunks, orchestrator.last_question
            )
            return
        query = choice
    else:
        query = input("\nEnter a search query to retrieve chunks: ").strip()
        if not query:
            print("Query cannot be empty.")
            return

    try:
        chunks = orchestrator.retrieve_chunks(
            query=query, progress_callback=print_progress
        )
        _display_chunks(chunks, query)
    except (EmbeddingAPIError, VectorStoreError, ValueError) as exc:
        print(f"\n[Error] {exc}")


def handle_change_chunking(orchestrator: DocuMindOrchestrator) -> None:
    """Handle Option 5: Update chunk_size and chunk_overlap."""
    print(
        f"\nCurrent Chunking Settings: "
        f"chunk_size={orchestrator.settings.chunk_size}, "
        f"chunk_overlap={orchestrator.settings.chunk_overlap}"
    )
    try:
        raw_size = input("New chunk_size (press Enter to keep current): ").strip()
        raw_overlap = input("New chunk_overlap (press Enter to keep current): ").strip()

        new_size = (
            int(raw_size) if raw_size else orchestrator.settings.chunk_size
        )
        new_overlap = (
            int(raw_overlap) if raw_overlap else orchestrator.settings.chunk_overlap
        )

        orchestrator.update_chunking_parameters(new_size, new_overlap)
        print(
            f"Updated chunking settings: chunk_size={new_size}, "
            f"chunk_overlap={new_overlap} (applies to newly added documents)."
        )
    except ValueError as exc:
        print(f"Invalid chunking parameter: {exc}")


def handle_change_retrieval(orchestrator: DocuMindOrchestrator) -> None:
    """Handle Option 6: Update Top-K retrieval parameter."""
    print(f"\nCurrent Retrieval Setting: top_k={orchestrator.settings.top_k}")
    raw_k = input("New Top-K value (press Enter to keep current): ").strip()
    if not raw_k:
        print("Top-K unchanged.")
        return

    try:
        new_k = int(raw_k)
        orchestrator.update_retrieval_parameters(new_k)
        print(f"Updated retrieval setting: top_k={new_k}.")
    except ValueError as exc:
        print(f"Invalid Top-K value: {exc}")


def handle_delete_document(orchestrator: DocuMindOrchestrator) -> None:
    """Handle Option 7: Delete an indexed document from FAISS."""
    docs = orchestrator.get_uploaded_documents()
    if not docs:
        print("\nNo documents to delete.")
        return

    handle_view_documents(orchestrator)
    identifier = input(
        "\nEnter the filename or document ID to delete: "
    ).strip()
    if not identifier:
        print("No identifier provided.")
        return

    try:
        deleted = orchestrator.delete_document(identifier)
        if deleted:
            print(f"Document '{identifier}' was deleted from the FAISS store.")
        else:
            print(f"Document '{identifier}' was not found.")
    except VectorStoreError as exc:
        print(f"[Error] {exc}")


def handle_test_connections(orchestrator: DocuMindOrchestrator) -> None:
    """Handle Option 8: Test CoForge LLM and Embedding API connections."""
    print("\nTesting CoForge API connections...")
    results = orchestrator.test_api_connections()

    llm_ok, llm_msg = results["llm"]
    emb_ok, emb_msg = results["embedding"]

    print(f"  LLM API (GPT-4o mini):  {'[PASS]' if llm_ok else '[FAIL]'} {llm_msg}")
    print(f"  Embedding API:          {'[PASS]' if emb_ok else '[FAIL]'} {emb_msg}")


def run_cli(orchestrator: DocuMindOrchestrator) -> None:
    """Start the interactive terminal menu loop."""
    print(BANNER)
    _, init_message = orchestrator.initialize()
    print(init_message)

    while True:
        print(MENU_OPTIONS)
        choice = input("Select an option: ").strip()

        if choice == "1":
            handle_add_document(orchestrator)
        elif choice == "2":
            handle_view_documents(orchestrator)
        elif choice == "3":
            handle_ask_question(orchestrator)
        elif choice == "4":
            handle_view_chunks(orchestrator)
        elif choice == "5":
            handle_change_chunking(orchestrator)
        elif choice == "6":
            handle_change_retrieval(orchestrator)
        elif choice == "7":
            handle_delete_document(orchestrator)
        elif choice == "8":
            handle_test_connections(orchestrator)
        elif choice == "9":
            print("\nExiting DocuMind. Goodbye!")
            break
        else:
            print("\nInvalid option. Please select a number between 1 and 9.")
