import os
import html
import streamlit as st

from config import (
    DEFAULT_DB_DIR,
    DEFAULT_PROVIDER,
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_K,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    ProviderType,
)
from ingest import ingest_pdf, list_indexed_documents, delete_document_from_db
from rag import is_db_ready, stream_ask_question

# -----------------------------------------------------------------------------
# Page Configuration & Modern Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG PDF Intelligence Reader",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished, modern UI aesthetics
st.markdown("""
<style>
    /* Pure black app shell */
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"] {
        background-color: #000000;
    }

    [data-testid="stSidebar"] {
        background-color: #050505;
        border-right: 1px solid #1f1f1f;
    }

    /* Main container styling */
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }
    
    /* Header card styling */
    .header-card {
        background: linear-gradient(135deg, #000000 0%, #0a0a0a 100%);
        border: 1px solid #262626;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
        color: #fafafa;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.8);
    }
    
    .header-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .header-subtitle {
        color: #a3a3a3;
        font-size: 0.95rem;
    }
    
    /* Source box styling */
    .source-box {
        background-color: #050505;
        border: 1px solid #1f1f1f;
        border-left: 4px solid #c6a15b;
        padding: 0.85rem 1.1rem;
        border-radius: 6px;
        margin-bottom: 0.75rem;
        font-size: 0.9rem;
        color: #e5e5e5;
        box-shadow: 0 2px 4px rgba(0,0,0,0.6);
    }
    
    .source-meta {
        font-weight: 600;
        color: #e4c88a;
        margin-bottom: 0.4rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    
    .relevance-badge {
        background-color: #211a0c;
        color: #e4c88a;
        border: 1px solid rgba(198, 161, 91, 0.35);
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Document card in sidebar */
    .doc-card {
        background-color: #0a0a0a;
        border: 1px solid #262626;
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
    }

    .doc-card-title {
        font-weight: 600;
        color: #fafafa;
        word-break: break-all;
    }

    .doc-card-stats {
        color: #a3a3a3;
        font-size: 0.78rem;
        margin-top: 2px;
    }
    
    /* Sidebar badges */
    .status-badge-active {
        background-color: #065f46;
        color: #34d399;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
    
    .status-badge-inactive {
        background-color: #7f1d1d;
        color: #fca5a5;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Cached DB readiness helper
@st.cache_resource(ttl=5)
def check_db_status(db_dir: str) -> bool:
    return is_db_ready(db_dir)

db_active = check_db_status(DEFAULT_DB_DIR)

# -----------------------------------------------------------------------------
# Sidebar: Document Library & Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ RAG Controls")
    
    # DB Status Banner
    st.markdown("### 📊 Index Status")
    if db_active:
        st.markdown('<span class="status-badge-active">🟢 Vector Database Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge-inactive">🔴 No Documents Indexed</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📚 Document Library")
    indexed_docs = list_indexed_documents(DEFAULT_DB_DIR)
    
    if indexed_docs:
        for doc in indexed_docs:
            fname = html.escape(doc['filename'])
            st.markdown(f"""
            <div class="doc-card">
                <div class="doc-card-title">📄 {fname}</div>
                <div class="doc-card-stats">Chunks: {doc['chunk_count']} | Pages: {doc['max_page']}</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"🗑️ Delete `{doc['filename']}`", key=f"del_{doc['filename']}", use_container_width=True):
                delete_document_from_db(doc['filename'], DEFAULT_DB_DIR)
                check_db_status.clear()
                st.rerun()
    else:
        st.caption("No documents currently indexed in vector store.")

    st.markdown("---")
    st.markdown("### 📥 Add Document")
    
    input_method = st.radio(
        "Choose PDF Source:",
        options=["Upload File", "System Path"],
        help="Upload a PDF file or provide a path on disk."
    )
    
    selected_pdf_source = None
    pdf_filename = "document.pdf"
    
    if input_method == "Upload File":
        uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])
        if uploaded_file:
            selected_pdf_source = uploaded_file
            pdf_filename = uploaded_file.name
    else:
        file_path_input = st.text_input(
            "Enter PDF Path:",
            placeholder="/path/to/document.pdf",
            help="Full path to a PDF file."
        )
        if file_path_input and file_path_input.strip():
            selected_pdf_source = file_path_input.strip()
            pdf_filename = os.path.basename(file_path_input.strip())

    clear_before_ingest = st.checkbox(
        "Clear existing document index before adding",
        value=False,
        help="Check to wipe previous documents from index. Uncheck to append."
    )

    ingest_button = st.button("🚀 Ingest Document", use_container_width=True, type="primary")

    if ingest_button:
        if not selected_pdf_source:
            st.error("Please select or specify a valid PDF file first.")
        else:
            with st.spinner("Extracting text and generating vector embeddings..."):
                res = ingest_pdf(
                    pdf_source=selected_pdf_source,
                    original_filename=pdf_filename,
                    db_dir=DEFAULT_DB_DIR,
                    chunk_size=CHUNK_SIZE,
                    chunk_overlap=CHUNK_OVERLAP,
                    clear_existing=clear_before_ingest
                )
                
            if res["success"]:
                check_db_status.clear()
                st.success(res["message"])
                st.rerun()
            else:
                st.error(f"Ingestion failed: {res.get('error')}")

    st.markdown("---")
    st.markdown("### 🎛️ Model & Settings")
    
    provider_choice = st.selectbox(
        "AI Provider:",
        options=[
            ProviderType.HF_CLOUD.value,
            ProviderType.OLLAMA.value
        ],
        index=0,
        help="Choose Hugging Face Cloud API or local Ollama."
    )

    if provider_choice == ProviderType.HF_CLOUD.value:
        model_name = st.selectbox(
            "Select HF Model:",
            options=[
                "Qwen/Qwen2.5-7B-Instruct",
                "Qwen/Qwen2.5-Coder-32B-Instruct",
                "Qwen/Qwen2.5-72B-Instruct"
            ],
            index=0
        )
        hf_token_input = st.text_input(
            "HF Token (Optional):",
            type="password",
            help="Optional Hugging Face token for higher rate limits."
        )
        user_api_key = hf_token_input.strip() if hf_token_input else None
    else:
        model_name = st.text_input(
            "Ollama Model:",
            value=DEFAULT_OLLAMA_MODEL,
            help="Local model name in Ollama (e.g., `qwen2.5` or `llama3.2`)."
        )
        user_api_key = None

    retrieval_k = st.slider(
        "Retrieved Chunks (k):",
        min_value=1,
        max_value=10,
        value=DEFAULT_K,
        help="Number of context passages retrieved per query."
    )
    
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# -----------------------------------------------------------------------------
# Main Area: Header & Chat Interface
# -----------------------------------------------------------------------------
st.markdown("""
<div class="header-card">
    <div class="header-title">📄 RAG PDF Intelligence Assistant</div>
    <div class="header-subtitle">
        Ask natural language questions about your PDF documents with vector retrieval & AI citations.
    </div>
</div>
""", unsafe_allow_html=True)

# Guidance container if no DB ready
if not is_db_ready(DEFAULT_DB_DIR):
    st.info("""
    👉 **Get Started:**
    1. Use the **sidebar** on the left to **upload a PDF file** or enter a **file path**.
    2. Click **🚀 Ingest Document** to index your PDF.
    3. Once processed, ask questions in the chat interface below!
    """)

def render_source_snippets(sources):
    """Safely renders source snippet cards with HTML escaping and relevance badges."""
    for src in sources:
        idx = src.get("index", 1)
        filename = html.escape(src.get("filename", "Document"))
        page = html.escape(src.get("page", "Page 1"))
        relevance = src.get("relevance_percent", 0.0)
        content = html.escape(src.get("content", ""))

        st.markdown(f"""
        <div class="source-box">
            <div class="source-meta">
                <span>Snippet {idx} | File: <b>{filename}</b> ({page})</span>
                <span class="relevance-badge">🎯 Relevance: {relevance}%</span>
            </div>
            <div>{content}</div>
        </div>
        """, unsafe_allow_html=True)

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # If sources exist for an assistant message, show them in expander
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📌 View Referenced Source Snippets"):
                render_source_snippets(message["sources"])

# Chat Input
user_question = st.chat_input("Ask a question about your PDF documents...")

if user_question:
    if not is_db_ready(DEFAULT_DB_DIR):
        st.warning("Please ingest a PDF document from the sidebar before asking questions.")
    else:
        # Display user message
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        # Generate Assistant Answer with Streaming
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            
            # Prepare conversation history context
            chat_history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            
            token_gen, sources, success = stream_ask_question(
                question=user_question,
                db_dir=DEFAULT_DB_DIR,
                model_name=model_name,
                provider=provider_choice,
                api_key=user_api_key,
                k=retrieval_k,
                history=chat_history
            )
            
            if success:
                full_response = message_placeholder.write_stream(token_gen)
                
                # Show source expander for the new response
                if sources:
                    with st.expander("📌 View Referenced Source Snippets"):
                        render_source_snippets(sources)
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources
                })
            else:
                # Handle error output
                error_output = "".join(list(token_gen))
                st.markdown(error_output)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_output,
                    "sources": []
                })