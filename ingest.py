import os
import argparse
from typing import Union, Dict, Any
from pathlib import Path

import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import (
    DEFAULT_DATA_DIR,
    DEFAULT_DB_DIR,
    EMBEDDING_MODEL_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


import os
import argparse
import logging
from typing import Union, Dict, Any, List
from pathlib import Path
from functools import lru_cache

import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import (
    DEFAULT_DATA_DIR,
    DEFAULT_DB_DIR,
    EMBEDDING_MODEL_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embedding_function(model_name: str = EMBEDDING_MODEL_NAME) -> HuggingFaceEmbeddings:
    """Initialize and return the HuggingFace embedding function with caching."""
    logger.info(f"Loading embedding model: {model_name}")
    return HuggingFaceEmbeddings(model_name=model_name)


def delete_document_from_db(filename: str, db_dir: str = DEFAULT_DB_DIR) -> Dict[str, Any]:
    """Delete all vector chunks associated with a specific PDF filename from Chroma DB."""
    try:
        if not os.path.exists(db_dir):
            return {"success": False, "error": "Vector database directory does not exist."}
        
        client = chromadb.PersistentClient(path=db_dir)
        try:
            collection = client.get_collection("langchain")
        except Exception:
            return {"success": False, "error": "No indexed collection found."}

        # Query and delete where source_filename matches
        results = collection.get(where={"source_filename": filename})
        if results and results.get("ids"):
            collection.delete(ids=results["ids"])
            logger.info(f"Deleted {len(results['ids'])} chunks for document '{filename}'.")
            return {
                "success": True,
                "deleted_chunks": len(results["ids"]),
                "message": f"Successfully removed '{filename}' from index."
            }
        else:
            return {"success": False, "error": f"No records found for document '{filename}'."}

    except Exception as e:
        logger.error(f"Error deleting document '{filename}': {e}")
        return {"success": False, "error": str(e)}


def list_indexed_documents(db_dir: str = DEFAULT_DB_DIR) -> List[Dict[str, Any]]:
    """Retrieve metadata summary of all currently indexed documents in ChromaDB."""
    if not os.path.exists(db_dir):
        return []
    try:
        client = chromadb.PersistentClient(path=db_dir)
        try:
            collection = client.get_collection("langchain")
        except Exception:
            return []

        data = collection.get(include=["metadatas"])
        metadatas = data.get("metadatas", [])
        
        doc_summary: Dict[str, Dict[str, Any]] = {}
        for meta in metadatas:
            if not meta:
                continue
            fname = meta.get("source_filename", "Unknown Document")
            page_num = meta.get("page_number", 0)
            if fname not in doc_summary:
                doc_summary[fname] = {"filename": fname, "chunk_count": 0, "max_page": 0}
            doc_summary[fname]["chunk_count"] += 1
            if isinstance(page_num, int) and page_num > doc_summary[fname]["max_page"]:
                doc_summary[fname]["max_page"] = page_num

        return list(doc_summary.values())
    except Exception as e:
        logger.error(f"Error listing indexed documents: {e}")
        return []


def ingest_pdf(
    pdf_source: Union[str, Path, bytes],
    original_filename: str = "uploaded.pdf",
    db_dir: str = DEFAULT_DB_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    clear_existing: bool = False
) -> Dict[str, Any]:
    """
    Ingests a PDF document from a file path or binary stream, splits it into text chunks,
    generates embeddings, and persists them into a Chroma vector database.

    Args:
        pdf_source: Path to PDF (str/Path) or bytes/binary data.
        original_filename: Name of PDF file.
        db_dir: Directory where Chroma DB is stored.
        chunk_size: Character length per chunk.
        chunk_overlap: Overlapping character count.
        clear_existing: If True, clears entire database before indexing. Otherwise appends/replaces doc.
    """
    try:
        os.makedirs(DEFAULT_DATA_DIR, exist_ok=True)
        os.makedirs(db_dir, exist_ok=True)
        pdf_path = None

        # Process input source securely
        if isinstance(pdf_source, (bytes, bytearray)):
            safe_name = os.path.basename(original_filename)
            pdf_path = os.path.join(DEFAULT_DATA_DIR, safe_name)
            with open(pdf_path, "wb") as f:
                f.write(pdf_source)
        elif hasattr(pdf_source, "read"):  # Streamlit UploadedFile or BytesIO
            raw_name = getattr(pdf_source, "name", original_filename)
            safe_name = os.path.basename(raw_name)
            pdf_path = os.path.join(DEFAULT_DATA_DIR, safe_name)
            with open(pdf_path, "wb") as f:
                f.write(pdf_source.read())
        elif isinstance(pdf_source, (str, Path)):
            resolved_path = Path(pdf_source).resolve()
            if not resolved_path.exists() or not resolved_path.is_file():
                return {"success": False, "error": f"PDF file not found at path: '{pdf_source}'"}
            if resolved_path.suffix.lower() != ".pdf":
                return {"success": False, "error": f"Invalid file format: '{resolved_path.name}'. Only PDF files are supported."}
            pdf_path = str(resolved_path)
            original_filename = resolved_path.name
        else:
            return {"success": False, "error": "Invalid PDF source provided. Expected file path or byte stream."}

        # 1. Load PDF Pages
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        if not documents:
            return {"success": False, "error": f"No text content could be extracted from '{original_filename}'."}

        # 2. Split into Chunks with normalized metadata
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        chunks = text_splitter.split_documents(documents)

        for idx, chunk in enumerate(chunks):
            chunk.metadata["source_filename"] = original_filename
            page_val = chunk.metadata.get("page", 0)
            chunk.metadata["page_number"] = int(page_val) + 1 if isinstance(page_val, int) else 1
            chunk.metadata["chunk_index"] = idx
            chunk.metadata["total_chunks"] = len(chunks)

        # 3. Persistent Client Management
        client = chromadb.PersistentClient(path=db_dir)

        if clear_existing:
            try:
                client.delete_collection("langchain")
            except Exception:
                pass
        else:
            # If re-ingesting the same filename, clean up prior chunks first
            delete_document_from_db(original_filename, db_dir=db_dir)

        # 4. Generate Embeddings & Persist to Chroma
        embeddings = get_embedding_function()
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            client=client,
            collection_name="langchain"
        )

        logger.info(f"Successfully indexed '{original_filename}' ({len(documents)} pages, {len(chunks)} chunks).")
        return {
            "success": True,
            "filename": original_filename,
            "filepath": pdf_path,
            "num_pages": len(documents),
            "num_chunks": len(chunks),
            "db_dir": db_dir,
            "message": f"Successfully indexed '{original_filename}' ({len(documents)} pages, {len(chunks)} chunks)."
        }

    except Exception as e:
        logger.error(f"Failed to ingest PDF: {e}", exc_info=True)
        return {"success": False, "error": f"Failed to ingest PDF: {str(e)}"}


def main():
    parser = argparse.ArgumentParser(description="Ingest a PDF document into ChromaDB for RAG.")
    parser.add_argument("--file", "-f", type=str, required=True, help="Path to the PDF file to ingest.")
    parser.add_argument("--db", type=str, default=DEFAULT_DB_DIR, help="Target ChromaDB storage directory.")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="Chunk size in characters.")
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP, help="Chunk overlap in characters.")
    parser.add_argument("--clear-all", action="store_true", help="Clear all existing documents from index.")

    args = parser.parse_args()

    print(f"Starting ingestion for: {args.file}")
    result = ingest_pdf(
        pdf_source=args.file,
        db_dir=args.db,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        clear_existing=args.clear_all
    )

    if result["success"]:
        print("\n" + "=" * 60)
        print(" SUCCESS!")
        print(result["message"])
        print(f" Vector database stored at: {result['db_dir']}")
        print("=" * 60)
    else:
        print("\n ERROR:", result["error"])


if __name__ == "__main__":
    main()