"""Offline tests for document loading and text cleaning."""

from pathlib import Path

import pandas as pd
import pytest

from document_processing.document_loader import (
    load_document,
    load_multiple_documents,
)
from document_processing.text_cleaner import clean_text


def _write_minimal_pdf(path: Path, text: str) -> None:
    """Create a valid minimal single-page PDF file containing `text`."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET"
    objects = [
        "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            "/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        f"4 0 obj << /Length {len(stream)} >> stream\n{stream}\nendstream endobj\n",
        "5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]

    header = "%PDF-1.4\n"
    offsets = []
    body = header
    for obj in objects:
        offsets.append(len(body.encode("latin-1")))
        body += obj

    xref_pos = len(body.encode("latin-1"))
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"]
    for offset in offsets:
        xref_lines.append(f"{offset:010d} 00000 n \n")

    trailer = (
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    )
    path.write_bytes((body + "".join(xref_lines) + trailer).encode("latin-1"))


def test_clean_text_removes_extra_whitespace() -> None:
    raw = "  Hello   World\t!\r\n\r\n\r\nSecond   line   "
    cleaned = clean_text(raw)
    assert cleaned == "Hello World !\n\nSecond line"


def test_load_txt_document(tmp_path: Path) -> None:
    file_path = tmp_path / "notes.txt"
    file_path.write_text("DocuMind   is   a RAG assistant.\n\nLine two.", encoding="utf-8")

    docs = load_document(str(file_path))
    assert len(docs) == 1
    assert "DocuMind is a RAG assistant." in docs[0].page_content
    assert docs[0].metadata["filename"] == "notes.txt"
    assert docs[0].metadata["file_type"] == "txt"
    assert docs[0].metadata["page_number"] is None
    assert docs[0].metadata["document_id"].startswith("notes_")


def test_load_csv_document(tmp_path: Path) -> None:
    file_path = tmp_path / "employees.csv"
    file_path.write_text("Name,Role\nAarav,Intern\nPriya,Engineer\n", encoding="utf-8")

    docs = load_document(str(file_path))
    assert len(docs) == 1
    assert "Columns: Name, Role" in docs[0].page_content
    assert "Name: Aarav | Role: Intern" in docs[0].page_content
    assert docs[0].metadata["file_type"] == "csv"


def test_load_xlsx_document(tmp_path: Path) -> None:
    file_path = tmp_path / "metrics.xlsx"
    df = pd.DataFrame({"Metric": ["Accuracy", "Latency"], "Value": ["92%", "1.2s"]})
    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Summary", index=False)

    docs = load_document(str(file_path))
    assert len(docs) == 1
    assert docs[0].metadata["file_type"] == "xlsx"
    assert docs[0].metadata["sheet_name"] == "Summary"
    assert "Metric: Accuracy | Value: 92%" in docs[0].page_content


def test_load_pdf_document(tmp_path: Path) -> None:
    file_path = tmp_path / "guide.pdf"
    _write_minimal_pdf(file_path, "DocuMind PDF test content")

    docs = load_document(str(file_path))
    assert len(docs) == 1
    assert "DocuMind PDF test content" in docs[0].page_content
    assert docs[0].metadata["file_type"] == "pdf"
    assert docs[0].metadata["page_number"] == 1


def test_invalid_and_unsupported_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_document(str(tmp_path / "does_not_exist.txt"))

    unsupported = tmp_path / "image.png"
    unsupported.write_bytes(b"fake png")
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_document(str(unsupported))

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_document(str(empty_txt))


def test_load_multiple_documents_collects_errors(tmp_path: Path) -> None:
    good = tmp_path / "valid.txt"
    good.write_text("Valid content here.", encoding="utf-8")
    bad = tmp_path / "missing.pdf"

    docs, errors = load_multiple_documents([str(good), str(bad)])
    assert len(docs) == 1
    assert len(errors) == 1
    assert "missing.pdf" in errors[0]
