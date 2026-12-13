# DocuMind – Intelligent Document RAG Assistant

DocuMind is a terminal-based, modular Retrieval-Augmented Generation (RAG) assistant built with Python, LangChain, FAISS, and the CoForge internal GPT-4o mini and Text Embedding APIs. It allows users to upload multiple text-based documents (PDF, TXT, CSV, XLSX), index their semantic embeddings locally in FAISS, and ask grounded questions with cited document sources.

---

## Problem Statement

Organizations store policies, reports, spreadsheets, and guidelines across hundreds of documents. General-purpose LLMs do not have access to private company documents and may hallucinate answers when asked about internal information. Searching files manually with Ctrl+F misses semantic meaning when phrasing differs.

## Objectives

- Extract, clean, and chunk multi-format documents (`PDF`, `TXT`, `CSV`, `XLSX`) while preserving structure and metadata.
- Generate vector embeddings using the approved CoForge Text Embedding model.
- Persist and query vectors locally using FAISS (`data/faiss_index/`).
- Retrieve Top-K relevant chunks and answer user questions using GPT-4o mini via the CoForge LLM Router API.
- Ground every answer in retrieved context and display clear source filenames and page numbers.
- Keep the codebase simple, modular, well-documented, and testable offline and online.

---

## Technologies Used

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| LLM | GPT-4o mini (CoForge Internal API) |
| Embeddings | CoForge Text Embedding Model |
| AI Framework | LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`) |
| Vector Database | FAISS (`faiss-cpu`) |
| PDF Processing | `pypdf` |
| CSV Processing | `pandas` |
| Excel Processing | `pandas` + `openpyxl` |
| Text Splitting | `RecursiveCharacterTextSplitter` |
| API Communication | `requests` |
| Environment Management | `python-dotenv` |
| Interface | Python Terminal CLI (no web frontend) |
| Testing | `pytest` |

---

## Architecture Diagram

```text
+-------------------------------------------------------------------+
|                      CLI Menu (cli/menu.py)                       |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|          Orchestration Layer (orchestration/workflow.py)          |
+-------------------------------------------------------------------+
          |                                           |
          v (Ingestion Flow)                          v (QA Flow)
+--------------------------+              +-------------------------+
| Document Processing      |              | RAG Pipeline            |
| - document_loader.py     |              | (rag/rag_pipeline.py)   |
| - text_cleaner.py        |              +-------------------------+
| - chunking.py            |                |          |          |
+--------------------------+                v          v          v
          |                           retriever.py  prompt_    llm_client.py
          v                                         template   (GPT-4o mini)
+--------------------------+                |
| Embedding Client         | <--------------+
| (embedding_client.py)    |
+--------------------------+
          |
          v
+--------------------------+
| FAISS Vector Store       |
| (faiss_manager.py)       |
| -> data/faiss_index/     |
+--------------------------+
```

---

## Folder Structure

```text
DocuMind/
│
├── main.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
├── PROJECT_EXPLANATION.md
├── SENIOR_INTERVIEW_QUESTIONS.md
│
├── config/
│   ├── __init__.py
│   └── settings.py
│
├── document_processing/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── text_cleaner.py
│   └── chunking.py
│
├── embeddings/
│   ├── __init__.py
│   └── embedding_client.py
│
├── vector_store/
│   ├── __init__.py
│   └── faiss_manager.py
│
├── llm/
│   ├── __init__.py
│   └── llm_client.py
│
├── rag/
│   ├── __init__.py
│   ├── retriever.py
│   ├── prompt_template.py
│   └── rag_pipeline.py
│
├── orchestration/
│   ├── __init__.py
│   └── workflow.py
│
├── cli/
│   ├── __init__.py
│   └── menu.py
│
├── data/
│   ├── documents/
│   └── faiss_index/
│
└── tests/
    ├── conftest.py
    ├── test_document_loader.py
    ├── test_chunking.py
    └── test_rag_pipeline.py
```

---

## Installation & Setup (Windows 11 PowerShell & VS Code)

### 1. Open the Project in VS Code

1. Open **VS Code**.
2. Go to **File -> Open Folder...** and select the `DocuMind` directory.
3. Open the integrated terminal in VS Code (**Terminal -> New Terminal**, make sure PowerShell is selected).

### 2. Create and Activate a Virtual Environment

Run these commands in Windows 11 PowerShell inside `DocuMind/`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> **Note:** If PowerShell blocks script execution (`UnauthorizedAccess`), run:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Then run `.venv\Scripts\Activate.ps1` again.

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure Environment Variables (`.env`)

Open `.env` (already created from `.env.example`) and fill in your CoForge credentials:

| Variable | Description | Status |
|---|---|---|
| `COFORGE_LLM_API_URL` | `https://quasarmarket.coforge.com/qag/llmrouter-api/v2/chat/completion` | Pre-filled |
| `COFORGE_LLM_MODEL` | `GPT-4o-mini` | Pre-filled |
| `COFORGE_LLM_API_KEY` | Your CoForge LLM API key | **Required from CoForge** |
| `COFORGE_EMBEDDING_API_URL` | CoForge Text Embedding endpoint URL | **Required from CoForge** |
| `COFORGE_EMBEDDING_MODEL` | Approved CoForge Text Embedding model name | **Required from CoForge** |
| `COFORGE_EMBEDDING_API_KEY` | Your CoForge Embedding API key | **Required from CoForge** |
| `CHUNK_SIZE` | Default `800` characters | Pre-filled |
| `CHUNK_OVERLAP` | Default `150` characters | Pre-filled |
| `TOP_K` | Default `3` retrieved chunks | Pre-filled |
| `FAISS_INDEX_PATH` | Default `data/faiss_index` | Pre-filled |

Check the `# TODO (CoForge Integration)` comments in `llm/llm_client.py` and `embeddings/embedding_client.py` to confirm header names (`Authorization: Bearer` vs `X-API-Key`) and JSON schema against your CoForge API documentation.

---

## How to Run

### Run the Application

```powershell
python main.py
```

### Run Offline Unit Tests

```powershell
python -m pytest -v
```

### Run Live CoForge API Tests (only after setting `.env` credentials)

```powershell
$env:RUN_LIVE_API_TESTS="1"
python -m pytest -v tests/test_rag_pipeline.py -k live
```

---

## Sample Terminal Output

```text
================================================
          DOCUMIND - AI DOCUMENT ASSISTANT
================================================
No existing FAISS index found. Ready for new documents.

1. Add Document
2. View Uploaded Documents
3. Ask a Question
4. View Retrieved Chunks
5. Change Chunking Parameters
6. Change Retrieval Parameters
7. Delete Document
8. Test LLM API Connection
9. Exit

Select an option: 1

Files in ...\data\documents: sample_company_policy.txt, sample_team_directory.csv, ...
Enter one or more file paths (comma-separated) for PDF, TXT, CSV, or XLSX.
File path(s): data/documents/sample_company_policy.txt
  -> Loading document...
  -> Extracting document content...
  -> Cleaning text...
  -> Splitting into chunks...
  -> Generating embeddings...
  -> Saving vectors in FAISS...

Ingestion Summary:
  Added (2 chunks): sample_company_policy.txt

Select an option: 3

Enter your question: How many days of annual leave do employees receive?
  -> Searching relevant information...
  -> Preparing context...
  -> Calling GPT-4o mini...
  -> Generating final answer...

============================================================
ANSWER:
Full-time employees receive 20 days of paid annual leave per calendar year
plus 10 designated public holidays, with up to 5 unused days carried forward
(sample_company_policy.txt).

SOURCES:
  - sample_company_policy.txt
============================================================
```

---

## Limitations (Version 1)

- **Text-based multi-format only**: Extracts text and tables from PDF, TXT, CSV, and XLSX. Scanned image-only PDFs, standalone images, audio, and video are not processed in v1.
- **Company API Adapter Verification**: Live calls to GPT-4o mini and CoForge Text Embeddings require company-issued keys, the embedding endpoint URL, and verification of exact CoForge request/response fields marked with `TODO`.
- **Single-machine storage**: FAISS runs locally in memory and persists to `data/faiss_index/`, designed for small-to-medium document sets rather than multi-tenant cloud scale.

---

## Troubleshooting

1. **`Embedding API is not fully configured` or `LLM API is not fully configured`**:
   Ensure `.env` has `COFORGE_LLM_API_KEY`, `COFORGE_EMBEDDING_API_URL`, `COFORGE_EMBEDDING_MODEL`, and `COFORGE_EMBEDDING_API_KEY` filled in.
2. **HTTP 401 / 403 from CoForge API**:
   Verify your API key and check `COFORGE_LLM_AUTH_HEADER` / `COFORGE_LLM_AUTH_PREFIX` in `.env` (for example, `X-API-Key` with an empty prefix).
3. **`No extractable text found in PDF`**:
   The PDF is likely a scanned image without an embedded text layer. OCR is required for scanned PDFs.
4. **PowerShell blocks `.venv\Scripts\Activate.ps1`**:
   Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once in PowerShell.
