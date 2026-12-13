# 📄 RAG PDF Intelligence Reader

An enterprise-grade **Retrieval-Augmented Generation (RAG)** application for querying PDF documents, powered by **Streamlit**, **LangChain**, **ChromaDB**, **Hugging Face Embeddings**, and **Qwen 2.5 / Ollama**.

**🌐 Project page:** https://btwitzlavishorg.github.io/rag-pdf-reader-working/ · **📦 Source:** https://github.com/btwitzlavishorg/rag-pdf-reader-working

![RAG PDF Reader home screen](docs/assets/app-home.png)

---

## ✨ Features

- 📚 **Multi-Document Library Management** — Ingest multiple PDFs concurrently, switch between them, or delete individual files without wiping the whole index.
- ⚡ **Optimized Chunking & Zero Truncation** — 600-character chunks with 120-character overlap stay within MiniLM's 256-token limit, eliminating silent embedding truncation.
- 🎯 **Relevance Confidence Scoring** — Every retrieved snippet gets a percentage relevance score (`🎯 Relevance: 98.3%`).
- 📌 **Inline AI Citations** — Answers include bracketed citations (`[Snippet X, Page Y]`) pointing to the exact source page.
- 🔄 **Conversational Query Contextualization** — Follow-up questions are rewritten using chat history so `"it"` and `"this"` resolve correctly.
- ☁️ **Cloud & Local LLM Support** — Qwen 2.5 via the Hugging Face Inference API, or fully offline inference with Ollama.
- 🛡️ **Hardened Inputs & Caching** — Path sanitization, HTML escaping, and cached resources (`@st.cache_resource`, `@lru_cache`).

---

## 🏗️ Architecture

```text
               +-----------------------------------+
               | Multi-PDF Ingestion (Upload/Path) |
               +----------------+------------------+
                                |
                                ▼
                   +--------------------------+
                   |  PyPDFLoader & Chunker   |
                   |  (chunk_size=600, ovlp=120) |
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
                   |  (doc, page, chunk meta) |
                   +------------+-------------+
                                |
              Similarity Search + Relevance Filtering
                                |
                                ▼
               +----------------------------------+
               | Conversational Query Rewriter    |
               +----------------+-----------------+
                                |
                                ▼
               +----------------------------------+
               | Prompt + Context + Citations     |
               +----------------+-----------------+
                                |
                                ▼
                   +--------------------------+
                   | Qwen 2.5 / Ollama LLM    |
                   +------------+-------------+
                                |
                                ▼
                💬 Streaming Answer + Citations
```

---

## ⚙️ Quick Start

**Prerequisites:** Python 3.10+. You also need either [Ollama](https://ollama.com) or a Hugging Face token with Inference API access.

```bash
git clone https://github.com/btwitzlavishorg/rag-pdf-reader-working.git
cd rag-pdf-reader-working

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Model backend

**Option A — Ollama (local, offline):**

```bash
ollama pull qwen2.5
```

**Option B — Hugging Face API (no local model):**

```bash
export HF_TOKEN="hf_your_token_here"
```

---

## 🚀 Running the Application

### Streamlit Web UI (recommended)

```bash
streamlit run app.py
```

1. Open **http://localhost:8501**.
2. In the sidebar, upload a PDF (or enter a path on disk) and click **🚀 Ingest Document**.
3. Ask questions in the chat. Open **📌 View Referenced Source Snippets** to inspect the cited passages.

A small demo document is included at `data/sample.pdf` if you want to try it immediately.

### Command Line Interface

```bash
# Index a document
python ingest.py --file data/sample.pdf

# Interactive chat
python rag.py --provider "Ollama (Local)" --model qwen2.5

# One-shot question
python rag.py --provider "Ollama (Local)" --model qwen2.5 \
  --query "What are the prerequisites for Module 3?"
```

---

## 📁 Repository Structure

```text
rag-pdf-reader-working/
├── app.py              # Streamlit UI — library management, chat, citations
├── ingest.py           # PDF loading, chunking, embedding, ChromaDB indexing
├── rag.py              # Query rewriting, retrieval, prompt & LLM generation
├── config.py           # Central configuration and tunable constants
├── requirements.txt    # Python dependencies
├── data/               # Uploaded PDFs (sample included)
├── docs/               # GitHub Pages project site
└── README.md
```

---

## 🌐 Project Site

The `docs/` folder contains a static landing page published with GitHub Pages:

**https://btwitzlavishorg.github.io/rag-pdf-reader-working/**

To update it, edit `docs/index.html` and push to `main` — Pages redeploys automatically.
