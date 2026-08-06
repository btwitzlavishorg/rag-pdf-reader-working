# 📄 RAG PDF Intelligence Reader

An enterprise-grade **Retrieval-Augmented Generation (RAG)** application for querying PDF documents powered by **Streamlit**, **LangChain**, **ChromaDB**, **Hugging Face Embeddings**, and **Qwen 2.5 / Ollama**.

---

## ✨ Upgraded Features

- 📚 **Multi-Document Library Management**: Ingest multiple PDF documents concurrently, switch between them, or delete individual files without wiping your entire index.
- ⚡ **Optimized Chunking & Zero Truncation**: Custom 600-character chunking with 120-character overlap aligned to MiniLM's 256-token context limit, eliminating silent vector embedding truncation.
- 🎯 **Relevance Confidence Scoring**: Calculates percentage relevance confidence scores (`🎯 Relevance: 98.3%`) for every retrieved snippet.
- 📌 **Inline AI Citations**: Answers include explicit bracketed inline citations (`[Snippet X, Page Y]`) pointing directly to source pages.
- 🔄 **Conversational Query Contextualization**: Automatically rewrites follow-up questions with past chat context to resolve implicit pronouns (`"it"`, `"this"`).
- ☁️ **Cloud & Local LLM Support**: Instant out-of-the-box cloud inference with **Qwen 2.5** via Hugging Face API, or local offline inference with **Ollama**.
- 🛡️ **Hardened Security & Resource Caching**: Full input path sanitization, HTML XSS protection, and cached resource loading (`@st.cache_resource` & `@lru_cache`).

---

## 🏗️ Architecture

```text
               +----------------------------------+
               |  Multi-PDF Ingestion (Upload/Path)|
               +----------------+-----------------+
                                |
                                ▼
                   +--------------------------+
                   |  PyPDFLoader & Chunker   |
                   |  (chunk_size=600, ovlp=120)|
                   +------------+-------------+
                                |
                                ▼
                  +------------------------------+
                  |  HuggingFace Embeddings      |
                  |  (all-MiniLM-L6-v2)          |
                  +--------------+---------------+
                                |
                                ▼
                   +--------------------------+
                   |  Multi-Doc Chroma DB     |
                   |  (Metadata: doc_id, page) |
                   +------------+-------------+
                                |
             MMR Search + Relevance Score Filtering
                                |
                                ▼
               +----------------------------------+
               | Conversational Query Rewriter    |
               +----------------+-----------------+
                                |
                                ▼
               +----------------------------------+
               | Structured Prompt + Context +    |
               | Inline Bracketed Citations       |
               +----------------+-----------------+
                                |
                                ▼
                   +--------------------------+
                   | Qwen 2.5 / Ollama LLM    |
                   +------------+-------------+
                                |
                                ▼
                💬 Interactive Answer + Citations
```

---

## ⚙️ Quick Start Guide

### 1. Prerequisites & Virtual Environment

Ensure you have **Python 3.10+** installed. Activate the project environment:

```bash
# Activate virtual environment
source venv/bin/activate

# Install requirements (if needed)
pip install -r requirements.txt
```

---

## 🚀 Running the Application

### Option A: Streamlit Web UI (Recommended)

Launch the web interface:

```bash
streamlit run app.py
```

1. Open your browser at `http://localhost:8501`.
2. In the **sidebar**, upload a PDF file or provide a local path, then click **🚀 Ingest Document**.
3. Manage your document library, switch models, and ask questions!

---

### Option B: Command Line Interface (CLI)

#### 1. Ingest a PDF document:
```bash
python ingest.py --file data/campusX_AgenticAI.pdf
```

#### 2. Query interactively in terminal:
```bash
python rag.py
```

#### 3. Single-question execution:
```bash
python rag.py --file data/campusX_AgenticAI.pdf --query "What is the agentic AI syllabus?"
```

---

## 📁 Repository Structure

```text
RAG_Based_PDF_Reader/
├── app.py           # Streamlit Web UI (Multi-doc management, Chat, Citations)
├── ingest.py        # PDF document loader, chunker, & ChromaDB multi-doc indexer
├── rag.py           # Query contextualization, relevance search, & LLM generation
├── config.py        # Centralized configurations, ProviderType Enum, & constants
├── requirements.txt # Dependencies
├── .gitignore       # Git ignore rules
└── README.md        # Project documentation
```
