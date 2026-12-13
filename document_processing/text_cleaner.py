"""
Text cleaning utilities for DocuMind.

Extracted text from PDFs, spreadsheets, and plain text files often contains
irregular spacing, trailing whitespace, repeated blank lines, or control
characters. Cleaning the text improves chunk quality and retrieval accuracy
without altering the original meaning.
"""

import re


def clean_text(text: str) -> str:
    """
    Clean extracted document text while preserving useful structure.

    Preserves paragraph breaks (`\n\n`) and row/line breaks (`\n`) so headings
    and tabular rows remain readable for both embeddings and the LLM.
    """
    if not text:
        return ""

    # Remove null bytes and non-printable control characters except newline/tab
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Normalize Windows/old-Mac line endings to Unix newlines
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    # Replace tabs with a single space
    cleaned = cleaned.replace("\t", " ")

    # Collapse multiple spaces on the same line into a single space
    cleaned = re.sub(r" {2,}", " ", cleaned)

    # Strip leading/trailing spaces on each individual line
    lines = [line.strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)

    # Collapse 3 or more consecutive newlines into 2 newlines (paragraph break)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()
