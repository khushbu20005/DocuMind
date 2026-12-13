"""
Multi-format document loader for DocuMind.

IMPORTANT ARCHITECTURE NOTE (Multi-format vs. Multimodal):
This first version of DocuMind is a multi-format, TEXT-BASED document processor.
It extracts text and structured tabular data from PDF, TXT, CSV, and XLSX files.
It does NOT process images, scanned image-only PDFs, audio, or video.

To keep the design extensible, file extensions are mapped to format-specific
loader functions in `TEXT_LOADERS`. Future multimodal processors (for example,
an OCR processor or image-captioning model approved by the company) can be
registered in a separate modality registry without changing the RAG pipeline.
"""

import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import pandas as pd
from langchain_core.documents import Document
from pypdf import PdfReader

from document_processing.text_cleaner import clean_text


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv", ".xlsx"}


def _generate_document_id(filename: str, content_sample: str) -> str:
    """
    Create a short, deterministic identifier for a document.

    Using both the stem and a content hash allows us to identify the document
    consistently and detect duplicate uploads.
    """
    digest = hashlib.sha256(content_sample.encode("utf-8", errors="ignore")).hexdigest()
    safe_stem = Path(filename).stem.replace(" ", "_")
    return f"{safe_stem}_{digest[:10]}"


def _load_pdf(file_path: Path) -> List[Document]:
    """Extract text page by page from a PDF file using PyPDF."""
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise ValueError(f"Could not read PDF file '{file_path.name}': {exc}") from exc

    if len(reader.pages) == 0:
        raise ValueError(f"PDF file '{file_path.name}' contains zero pages.")

    raw_pages: List[Tuple[int, str]] = []
    for page_index, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        cleaned = clean_text(extracted)
        if cleaned:
            raw_pages.append((page_index, cleaned))

    if not raw_pages:
        raise ValueError(
            f"No extractable text found in '{file_path.name}'. "
            "It may be an empty or scanned image-only PDF."
        )

    combined_text = "\n".join(text for _, text in raw_pages)
    doc_id = _generate_document_id(file_path.name, combined_text)

    documents: List[Document] = []
    for page_number, page_text in raw_pages:
        documents.append(
            Document(
                page_content=page_text,
                metadata={
                    "filename": file_path.name,
                    "file_type": "pdf",
                    "page_number": page_number,
                    "document_id": doc_id,
                    "source": str(file_path.resolve()),
                },
            )
        )
    return documents


def _load_txt(file_path: Path) -> List[Document]:
    """Load plain text files with UTF-8 and common Windows encoding fallback."""
    raw_text = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            raw_text = file_path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue

    if raw_text is None:
        raise ValueError(f"Could not decode text file '{file_path.name}'.")

    cleaned = clean_text(raw_text)
    if not cleaned:
        raise ValueError(f"Text file '{file_path.name}' is empty.")

    doc_id = _generate_document_id(file_path.name, cleaned)
    return [
        Document(
            page_content=cleaned,
            metadata={
                "filename": file_path.name,
                "file_type": "txt",
                "page_number": None,
                "document_id": doc_id,
                "source": str(file_path.resolve()),
            },
        )
    ]


def _format_dataframe_as_text(df: pd.DataFrame, title: str) -> str:
    """
    Convert a pandas DataFrame into structured, readable text.

    Preserves column headers on every row so that even when split into chunks,
    each chunk retains context about what each column value represents.
    """
    if df.empty:
        return ""

    # Drop rows where every cell is NaN
    df = df.dropna(how="all")
    if df.empty:
        return ""

    columns = [str(col).strip() for col in df.columns]
    lines: List[str] = [
        f"{title}",
        f"Columns: {', '.join(columns)}",
        "",
    ]

    for row_number, (_, row) in enumerate(df.iterrows(), start=1):
        row_parts: List[str] = []
        for col_name, value in zip(columns, row.tolist()):
            cell_value = "" if pd.isna(value) else str(value).strip()
            if cell_value:
                row_parts.append(f"{col_name}: {cell_value}")
        if row_parts:
            lines.append(f"Row {row_number} | " + " | ".join(row_parts))

    return clean_text("\n".join(lines))


def _load_csv(file_path: Path) -> List[Document]:
    """Load a CSV file using Pandas while preserving columns and row structure."""
    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file '{file_path.name}' is empty.") from exc
    except Exception as exc:
        raise ValueError(f"Could not read CSV file '{file_path.name}': {exc}") from exc

    formatted_text = _format_dataframe_as_text(
        df, title=f"CSV Document: {file_path.name}"
    )
    if not formatted_text:
        raise ValueError(f"CSV file '{file_path.name}' contains no usable data rows.")

    doc_id = _generate_document_id(file_path.name, formatted_text)
    return [
        Document(
            page_content=formatted_text,
            metadata={
                "filename": file_path.name,
                "file_type": "csv",
                "page_number": None,
                "document_id": doc_id,
                "source": str(file_path.resolve()),
            },
        )
    ]


def _load_xlsx(file_path: Path) -> List[Document]:
    """Load all non-empty worksheets from an Excel (.xlsx) file."""
    try:
        with pd.ExcelFile(file_path, engine="openpyxl") as excel_file:
            sheet_names = list(excel_file.sheet_names)
            sheet_texts: List[Tuple[str, str]] = []
            for sheet_name in sheet_names:
                df = pd.read_excel(excel_file, sheet_name=sheet_name)
                formatted = _format_dataframe_as_text(
                    df, title=f"Excel Workbook: {file_path.name} | Sheet: {sheet_name}"
                )
                if formatted:
                    sheet_texts.append((sheet_name, formatted))
    except Exception as exc:
        raise ValueError(f"Could not read Excel file '{file_path.name}': {exc}") from exc

    if not sheet_texts:
        raise ValueError(
            f"Excel file '{file_path.name}' contains no non-empty sheets."
        )

    combined_text = "\n\n".join(text for _, text in sheet_texts)
    doc_id = _generate_document_id(file_path.name, combined_text)

    documents: List[Document] = []
    for sheet_name, text in sheet_texts:
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "filename": file_path.name,
                    "file_type": "xlsx",
                    "page_number": None,
                    "sheet_name": sheet_name,
                    "document_id": doc_id,
                    "source": str(file_path.resolve()),
                },
            )
        )
    return documents


# Registry mapping supported text-based document extensions to their loader functions.
# Future modality processors (e.g., OCR for images) can be added via a separate
# multimodal registry without altering existing text loaders.
TEXT_LOADERS: Dict[str, Callable[[Path], List[Document]]] = {
    ".pdf": _load_pdf,
    ".txt": _load_txt,
    ".csv": _load_csv,
    ".xlsx": _load_xlsx,
}


def load_document(file_path: str) -> List[Document]:
    """
    Load a single document from disk, extract its text, clean it, and attach metadata.

    Raises:
        FileNotFoundError: If the path does not exist or is not a file.
        ValueError: If the format is unsupported, empty, or unreadable.
    """
    if not file_path or not file_path.strip():
        raise ValueError("Document path cannot be empty.")

    path = Path(file_path.strip().strip('"').strip("'"))

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    extension = path.suffix.lower()
    if extension not in TEXT_LOADERS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file format '{extension}' for '{path.name}'. "
            f"Supported formats: {supported}."
        )

    loader_fn = TEXT_LOADERS[extension]
    return loader_fn(path)


def load_multiple_documents(
    file_paths: List[str],
) -> Tuple[List[Document], List[str]]:
    """
    Load multiple documents and collect both loaded Documents and per-file errors.

    Returns:
        A tuple of (loaded_documents, error_messages).
    """
    all_documents: List[Document] = []
    errors: List[str] = []

    for path in file_paths:
        try:
            docs = load_document(path)
            all_documents.extend(docs)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(f"{path}: {exc}")
        except Exception as exc:
            errors.append(f"{path}: Unexpected error while loading file: {exc}")

    return all_documents, errors
