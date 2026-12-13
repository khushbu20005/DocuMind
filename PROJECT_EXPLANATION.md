# DocuMind – Project & AI Concepts Explanation

This guide explains every AI and software engineering concept used in **DocuMind** in simple, clear language with real-world analogies and a step-by-step walkthrough of how each module communicates with the next.

---

## Part 1: 21 Core Concepts Explained Simply

### 1. Artificial Intelligence (AI)
**Simple explanation:** Artificial Intelligence is software designed to perform tasks that normally require human intelligence, such as understanding language, recognizing patterns, or answering questions.
**Real-world example:** A customer-support system that reads a question in plain English and gives a helpful reply instead of forcing you to search folders manually.

### 2. Large Language Models (LLMs)
**Simple explanation:** An LLM is an AI model trained on massive amounts of text so it can understand instructions, summarize information, reason over text, and generate human-like answers.
**Real-world example:** Think of an LLM as a very well-read assistant who can read a short briefing you hand them and immediately write a clear summary or answer your question.

### 3. GPT-4o mini
**Simple explanation:** GPT-4o mini is a fast, cost-efficient Large Language Model used in DocuMind through CoForge's internal API. It gives high-quality answers while keeping latency and API cost low.
**Real-world example:** Instead of hiring a slow, expensive specialist for every simple office question, GPT-4o mini acts like a quick, sharp analyst who reads the retrieved excerpts and writes a clear answer in seconds.

### 4. Embeddings
**Simple explanation:** An embedding is a list of numbers (a vector, such as `[0.12, -0.45, 0.88, ...]`) that represents the *meaning* of a piece of text. Texts with similar meanings produce vectors that sit close together in mathematical space.
**Real-world example:** Imagine organizing books in a library not alphabetically, but on a giant map where books about "annual leave" and "paid time off" sit right next to each other even though they use different words.

### 5. Vector Databases
**Simple explanation:** A vector database stores text embeddings and lets you search them rapidly by meaning (vector similarity) instead of exact keyword matching.
**Real-world example:** A traditional SQL database looks for exact words (`WHERE text LIKE '%vacation%'`). A vector database finds `"annual leave policy"` when you ask `"how many vacation days do I get?"`.

### 6. FAISS (Facebook AI Similarity Search)
**Simple explanation:** FAISS is a lightweight, high-speed library for storing and searching vector embeddings locally in memory and saving them to disk (`data/faiss_index/`).
**Real-world example:** FAISS is like a super-fast personal filing cabinet on your own computer—no separate database server needed—that can find the closest matching document chunks in milliseconds.

### 7. RAG (Retrieval-Augmented Generation)
**Simple explanation:** RAG is a pattern that combines *retrieval* (searching your private documents for relevant passages) with *generation* (giving those passages to an LLM so it writes an accurate answer).
**Real-world example:** An open-book exam. Instead of forcing the student (the LLM) to memorize every company document, you let them look up the exact relevant pages first and write the answer from those pages.

### 8. Why RAG Is Needed
**Simple explanation:** Pre-trained LLMs do not know your private company policies, spreadsheets, or recent files, and retraining an LLM on every new document is slow and expensive. RAG solves both problems by supplying up-to-date document context at question time, reducing hallucinations and enabling source citations.

### 9. LangChain
**Simple explanation:** LangChain is a Python framework that provides standard building blocks—such as `Document`, `RecursiveCharacterTextSplitter`, `PromptTemplate`, `Embeddings`, and the `FAISS` wrapper—so different AI components fit together cleanly.
**Real-world example:** Like standardized USB ports: instead of writing custom glue code for every document object, splitter, and vector store, LangChain gives everyone a shared format.

### 10. Document Loaders
**Simple explanation:** A document loader reads files of different formats (`PDF`, `TXT`, `CSV`, `XLSX`), extracts their raw text or tables, and packages them with metadata (filename, page number, document ID).
**Real-world example:** A translator at the front desk who takes papers, spreadsheets, and PDFs and turns all of them into clean, uniform note cards.

### 11. Text Chunking
**Simple explanation:** Text chunking splits long documents into smaller, focused pieces (default: 800 characters in DocuMind) before generating embeddings.
**Real-world example:** Cutting a 100-page employee handbook into index cards—one topic per card—so when you ask about "laptop encryption," you only hand the LLM the 1–2 relevant cards instead of the whole book.

### 12. Chunk Overlap
**Simple explanation:** Chunk overlap repeats a small portion of text (default: 150 characters) between consecutive chunks so sentences or ideas sitting on a boundary are not cut in half.
**Real-world example:** Like overlapping pages when photocopying a wide map so you never lose the street name printed right on the seam.

### 13. Similarity Search
**Simple explanation:** Similarity search compares the embedding vector of the user's question against all chunk vectors in FAISS (using vector distance/similarity) to rank which chunks are closest in meaning.
**Real-world example:** Comparing GPS coordinates: if your question lands at `(10, 20)`, FAISS finds the document chunks located closest to `(10, 20)`.

### 14. Top-K Retrieval
**Simple explanation:** Top-K means selecting only the `K` highest-ranked matching chunks (default `K = 3`) from FAISS to pass to the LLM.
**Real-world example:** Asking a librarian for the top 3 most relevant pages rather than bringing 50 books to your desk.

### 15. Prompt Engineering
**Simple explanation:** Prompt engineering is designing clear instructions and structured templates (`PromptTemplate`) that tell the LLM exactly how to behave—such as answering strictly from context, refusing to guess, and citing filenames/pages.
**Real-world example:** Giving an intern a clear checklist: "Use only the attached policy pages, cite the page number, and say 'Not found' if the answer isn't there."

### 16. Context Window
**Simple explanation:** The context window is the maximum amount of text (measured in tokens) an LLM can read and generate in one request—including system instructions, retrieved chunks, the user question, and the answer.
**Real-world example:** The size of your desk. Even if you own 1,000 books, only a few open pages fit on the desk at once. Chunking and Top-K keep us safely within the context window.

### 17. Hallucination
**Simple explanation:** Hallucination happens when an LLM confidently invents false facts that are not supported by reality or the provided documents.
**Real-world example:** Someone guessing an HR leave policy number instead of admitting they didn't read that section.

### 18. Orchestration
**Simple explanation:** Orchestration is the coordination layer (`orchestration/workflow.py`) that connects document loading, cleaning, chunking, embedding, FAISS storage, retrieval, prompt building, and LLM calls in the right sequence.
**Real-world example:** An orchestra conductor. The conductor doesn't play the violin (the LLM) or the cello (FAISS), but ensures every instrument plays at the right time.

### 19. Multi-Format Document Processing
**Simple explanation:** Multi-format processing means reading multiple file types (`PDF`, `TXT`, `CSV`, `XLSX`) and extracting their text and tabular structures into a common representation.
**Real-world example:** DocuMind converts a PDF handbook, a CSV employee table, and an Excel sheet all into clean text `Document` objects with metadata.

### 20. Difference Between Multi-Format Processing and Multimodal AI
**Simple explanation:**
- **Multi-format text processing (what DocuMind v1 does):** Reads different file containers (`PDF`, `TXT`, `CSV`, `XLSX`), extracts *text and tables*, and embeds text. It cannot "see" photos, charts inside images, or hear audio.
- **Multimodal AI:** Uses models trained across multiple sensory modalities (text + images + audio + video) so the AI directly understands photographs, diagrams, scanned pages, or voice recordings.
**Why this matters:** In DocuMind v1, we clearly separate text loaders (`TEXT_LOADERS`) so image/OCR or audio processors can be added cleanly later when company-approved multimodal models are available.

### 21. Complete DocuMind Architecture
DocuMind follows a clean, layered architecture with zero web frontend:
1. **CLI Layer (`cli/menu.py`, `main.py`)**: Displays the menu, prints progress messages, and shows answers + sources.
2. **Orchestration Layer (`orchestration/workflow.py`)**: Coordinates ingestion and QA workflows and manages shared state.
3. **Document Processing (`document_processing/`)**: Loads (`document_loader.py`), cleans (`text_cleaner.py`), and splits (`chunking.py`) documents.
4. **Embeddings (`embeddings/embedding_client.py`)**: Talks exclusively to the CoForge Text Embedding API.
5. **Vector Store (`vector_store/faiss_manager.py`)**: Stores, searches, persists, and deletes vectors + metadata in `data/faiss_index/`.
6. **RAG Pipeline (`rag/`)**: Retrieves Top-K chunks (`retriever.py`), formats context & prompt (`prompt_template.py`), and calls GPT-4o mini (`rag_pipeline.py`).
7. **LLM Client (`llm/llm_client.py`)**: Talks exclusively to the CoForge GPT-4o mini endpoint.

---

## Part 2: How Every Component Communicates With the Next

### Flow A: Document Upload & Indexing
1. **User -> `cli/menu.py`**: User enters file paths (e.g., `sample_company_policy.txt`).
2. **`cli/menu.py` -> `orchestration/workflow.py`**: Calls `orchestrator.ingest_documents(file_paths)`.
3. **`workflow.py` -> `document_processing/document_loader.py`**: Reads each file by extension (`.pdf`, `.txt`, `.csv`, `.xlsx`), calls `text_cleaner.clean_text()`, attaches metadata (`filename`, `file_type`, `page_number`, `document_id`, `source`), and returns LangChain `Document` objects.
4. **`workflow.py` -> `vector_store/faiss_manager.py`**: Checks `is_duplicate_document(document_id)` before making any paid/network embedding calls.
5. **`workflow.py` -> `document_processing/chunking.py`**: Calls `split_documents()` using `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=150`) and adds `chunk_index`.
6. **`workflow.py` -> `faiss_manager.py` -> `embeddings/embedding_client.py`**: `FAISSManager.add_chunks()` asks `CoForgeEmbeddingClient.embed_documents()` to convert chunk texts into float vectors.
7. **`faiss_manager.py` -> Disk (`data/faiss_index/`)**: Stores vectors + LangChain docstore + ID mappings (`index.faiss`, `index.pkl`, `documents_registry.json`).

### Flow B: Asking a Question (RAG)
1. **User -> `cli/menu.py`**: User types a question.
2. **`cli/menu.py` -> `orchestration/workflow.py`**: Calls `orchestrator.ask_question(question)`.
3. **`workflow.py` -> `rag/rag_pipeline.py`**: Calls `RAGPipeline.run(question, top_k)`.
4. **`rag_pipeline.py` -> `rag/retriever.py` -> `faiss_manager.py` -> `embedding_client.py`**:
   - `CoForgeEmbeddingClient.embed_query(question)` converts the question into a vector.
   - `FAISSManager.similarity_search()` finds the Top-K closest chunk vectors.
   - `DocumentRetriever` returns structured `RetrievedChunk` objects (text, filename, page number, similarity score).
5. **`rag_pipeline.py` -> `rag/prompt_template.py`**: `build_user_prompt()` formats the retrieved chunks with `[Source i | File: ... | Page: ...]` headers and inserts them into LangChain's `PromptTemplate`.
6. **`rag_pipeline.py` -> `llm/llm_client.py`**: Sends `SYSTEM_INSTRUCTIONS` + formatted user prompt to CoForge's GPT-4o mini endpoint and receives the grounded answer.
7. **`rag_pipeline.py` -> `workflow.py` -> `cli/menu.py`**: Formats deduplicated `sources` and prints the final answer and citations to the terminal.
