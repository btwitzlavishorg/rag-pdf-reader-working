import os
import argparse
import logging
from typing import Any, Dict, List, Optional, Tuple, Generator, Union

import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from huggingface_hub import InferenceClient
import ollama
from transformers import pipeline

from config import (
    DEFAULT_DB_DIR,
    DEFAULT_PROVIDER,
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_MODEL,
    EMBEDDING_MODEL_NAME,
    DEFAULT_K,
    DEFAULT_FETCH_K,
    MIN_RELEVANCE_SCORE,
    ProviderType,
)
from ingest import ingest_pdf, get_embedding_function, list_indexed_documents

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Global cache for local transformers pipelines
_transformers_pipes: Dict[str, Any] = {}


def _field(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read a field from either a dict or an ollama/Pydantic response object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def is_db_ready(db_dir: str = DEFAULT_DB_DIR) -> bool:
    """Check if the vector store directory exists and contains collections with documents."""
    if not os.path.exists(db_dir):
        return False
    try:
        client = chromadb.PersistentClient(path=db_dir)
        try:
            col = client.get_collection("langchain")
            return col.count() > 0
        except Exception:
            return False
    except Exception as e:
        logger.debug(f"is_db_ready check failed: {e}")
        return False


def get_vector_db(db_dir: str = DEFAULT_DB_DIR) -> Optional[Chroma]:
    """Load and return Chroma vector database if it exists."""
    if not is_db_ready(db_dir):
        return None
    embedding = get_embedding_function()
    client = chromadb.PersistentClient(path=db_dir)
    return Chroma(
        client=client,
        collection_name="langchain",
        embedding_function=embedding
    )


def contextualize_query(question: str, history: Optional[List[Dict[str, str]]] = None) -> str:
    """
    Contextualizes a user's question if conversation history exists.
    Replaces implicit pronouns (it, this, that, he, she) with explicit context.
    """
    if not history or len(history) == 0:
        return question

    recent_user_msgs = [m["content"] for m in history if m["role"] == "user"]
    if not recent_user_msgs:
        return question

    last_user_query = recent_user_msgs[-1]
    # Simple, fast rule-based contextualization for common pronouns
    lower_q = question.lower()
    pronouns = [" it ", " this ", " that ", " these ", " those ", " its ", " their "]
    if any(p in f" {lower_q} " for p in pronouns):
        contextualized = f"{question} (in reference to: {last_user_query})"
        logger.info(f"Contextualized Query: '{question}' -> '{contextualized}'")
        return contextualized

    return question


def is_summary_query(query: str) -> bool:
    """Check if the user query is asking for a general document summary or overview."""
    q_lower = query.lower().strip()
    summary_keywords = [
        "summary", "summarize", "overview", "main points", "about the document",
        "document about", "table of contents", "syllabus", "what is this pdf", "key topics"
    ]
    return any(kw in q_lower for kw in summary_keywords)


def retrieve_relevant_documents(
    db: Chroma,
    query: str,
    k: int = DEFAULT_K,
    fetch_k: int = DEFAULT_FETCH_K
) -> List[Tuple[Any, float]]:
    """
    Performs MMR search combined with query expansion and similarity score retrieval.
    Returns list of (Document, score) tuples.
    """
    # 1. Summary Query Handling: Fetch overview and introductory chunks
    if is_summary_query(query):
        logger.info("Summary query detected. Executing overview context retrieval.")
        expanded_query = f"{query} course syllabus overview introduction main topics table of contents"
        docs_with_scores = db.similarity_search_with_relevance_scores(expanded_query, k=fetch_k)
        if docs_with_scores:
            # Sort by page number and score to give a coherent document overview
            sorted_docs = sorted(docs_with_scores, key=lambda x: (x[0].metadata.get("page_number", 1), -x[1]))
            return sorted_docs[:k]

    # 2. Term & Concept Query Expansion
    expanded_query = query
    q_lower = query.lower()
    if "agentic ai" in q_lower or "ai agent" in q_lower:
        expanded_query = f"{query} AI Agents autonomous LLM system tools workflow"

    # 3. Retrieve candidates via similarity search with score
    docs_with_scores = db.similarity_search_with_relevance_scores(expanded_query, k=fetch_k)
    
    if not docs_with_scores:
        return []

    # Sort and take top k matching documents above score threshold if possible
    valid_docs = [pair for pair in docs_with_scores if pair[1] >= MIN_RELEVANCE_SCORE]
    if not valid_docs:
        # Fallback to top k without strict threshold filter
        valid_docs = docs_with_scores[:k]
    else:
        valid_docs = valid_docs[:k]

    return valid_docs


def format_context_and_sources(docs_with_scores: List[Tuple[Any, float]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Format document chunks into a single context string and extracted source metadata list."""
    context_blocks = []
    sources = []

    for idx, (doc, score) in enumerate(docs_with_scores, 1):
        page_num = doc.metadata.get("page_number", doc.metadata.get("page", 1))
        page_str = f"Page {page_num}"
        filename = doc.metadata.get("source_filename", "Document")
        
        # Calculate percentage relevance score
        rel_percent = round(max(0.0, min(1.0, float(score))) * 100, 1)

        context_blocks.append(
            f"--- [Snippet {idx} | File: {filename} | {page_str} | Relevance: {rel_percent}%] ---\n{doc.page_content}"
        )

        sources.append({
            "index": idx,
            "filename": filename,
            "page": page_str,
            "page_number": page_num,
            "score": score,
            "relevance_percent": rel_percent,
            "content": doc.page_content
        })

    full_context = "\n\n".join(context_blocks)
    return full_context, sources


def build_system_prompt(context: str, question: str, history: Optional[List[Dict[str, str]]] = None) -> str:
    """Build a structured system prompt incorporating context, strict citation rules, and conversation history."""
    history_str = ""
    if history and len(history) > 0:
        formatted_history = []
        for msg in history[-6:]:
            role = "User" if msg["role"] == "user" else "Assistant"
            formatted_history.append(f"{role}: {msg['content']}")
        history_str = "\nPrevious Conversation History:\n" + "\n".join(formatted_history) + "\n"

    is_sum = is_summary_query(question)
    summary_instruction = ""
    if is_sum:
        summary_instruction = "\nSPECIAL INSTRUCTION: The user is asking for a summary or overview of the document. Synthesize a structured executive summary based on the provided document context snippets, highlighting main topics, modules, and structure."

    prompt = f"""You are an expert AI Document Intelligence Assistant.

Your task is to answer the user's question accurately, clearly, and concisely using ONLY the provided document context snippets below.{summary_instruction}

CRITICAL RULES:
1. Ground every claim strictly on the provided DOCUMENT CONTEXT snippets.
2. CITATION INSTRUCTION: Whenever you state a fact or quote information from a snippet, include an inline citation formatted as `[Snippet X, Page Y]` corresponding to the source snippet used.
3. If relevant information is spread across multiple snippets, combine it logically with citations for each fact.
4. SYNONYMS & CONCEPT DEDUCTION: Terms like "AI Agents", "Agentic AI", "Autonomous Agents", and "Agent Ecosystem" refer to the same domain. Synthesize explanations from snippets discussing these concepts even if exact phrasing varies.
5. Do NOT use outside knowledge or hallucinate facts not present in the document.
6. If the answer cannot be found or deduced from the provided context, state explicitly:
   "I couldn't find relevant information in the provided document to answer your question."

{history_str}
---------------- DOCUMENT CONTEXT ----------------
{context}
--------------------------------------------------

User Question:
{question}

Answer (with inline citations like [Snippet X, Page Y]):
"""
    return prompt.strip()



def get_local_transformers_pipe(model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
    """Load or retrieve cached local HuggingFace transformers pipeline."""
    if model_name not in _transformers_pipes:
        logger.info(f"Initializing local transformer pipeline for {model_name}")
        _transformers_pipes[model_name] = pipeline("text-generation", model=model_name)
    return _transformers_pipes[model_name]


def ask_question(
    question: str,
    db_dir: str = DEFAULT_DB_DIR,
    model_name: str = DEFAULT_MODEL_NAME,
    provider: str = DEFAULT_PROVIDER,
    api_key: Optional[str] = None,
    k: int = DEFAULT_K,
    fetch_k: int = DEFAULT_FETCH_K,
    history: Optional[List[Dict[str, str]]] = None
) -> Dict[str, Any]:
    """Retrieves context for a question and gets an answer from LLM."""
    if not is_db_ready(db_dir):
        return {
            "success": False,
            "answer": "⚠️ Vector database is empty or not indexed yet. Please ingest a PDF document first.",
            "sources": []
        }

    try:
        db = get_vector_db(db_dir)
        if db is None:
            return {"success": False, "answer": "⚠️ Unable to load vector database.", "sources": []}

        # 1. Contextualize query with history
        effective_query = contextualize_query(question, history)

        # 2. Retrieve documents with relevance scores
        docs_with_scores = retrieve_relevant_documents(db, effective_query, k=k, fetch_k=fetch_k)

        if not docs_with_scores:
            return {
                "success": True,
                "answer": "I couldn't find any relevant sections in the document to answer your question.",
                "sources": []
            }

        context, sources = format_context_and_sources(docs_with_scores)
        prompt = build_system_prompt(context, question, history)

        # 3. Model Provider Routing
        if provider == ProviderType.OLLAMA.value or "Ollama" in provider:
            response = ollama.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}]
            )
            answer_text = _field(_field(response, "message", {}), "content", "No response generated.") or "No response generated."
        elif "Local Transformers" in provider or "TinyLlama" in model_name:
            pipe = get_local_transformers_pipe(model_name)
            messages = [{"role": "user", "content": prompt}]
            res = pipe(messages, max_new_tokens=512)
            answer_text = res[0]["generated_text"][-1]["content"]
        else: # Default Hugging Face Cloud API
            client = InferenceClient(model=model_name, api_key=api_key or os.getenv("HF_TOKEN"))
            res = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024
            )
            answer_text = res.choices[0].message.content or "No response generated."

        return {
            "success": True,
            "answer": answer_text,
            "sources": sources
        }

    except Exception as e:
        logger.error(f"Error in ask_question: {e}", exc_info=True)
        return {
            "success": False,
            "answer": f"⚠️ Error generating answer with model {model_name}: {str(e)}",
            "sources": []
        }


def stream_ask_question(
    question: str,
    db_dir: str = DEFAULT_DB_DIR,
    model_name: str = DEFAULT_MODEL_NAME,
    provider: str = DEFAULT_PROVIDER,
    api_key: Optional[str] = None,
    k: int = DEFAULT_K,
    fetch_k: int = DEFAULT_FETCH_K,
    history: Optional[List[Dict[str, str]]] = None
) -> Tuple[Generator[str, None, None], List[Dict[str, Any]], bool]:
    """Retrieves context for a question and returns a generator streaming LLM tokens."""
    if not is_db_ready(db_dir):
        def err_gen():
            yield "⚠️ Vector database is empty or not indexed yet. Please ingest a PDF document first."
        return err_gen(), [], False

    try:
        db = get_vector_db(db_dir)
        if db is None:
            def err_gen():
                yield "⚠️ Unable to load vector database."
            return err_gen(), [], False

        # 1. Contextualize query with history
        effective_query = contextualize_query(question, history)

        # 2. Retrieve documents with relevance scores
        docs_with_scores = retrieve_relevant_documents(db, effective_query, k=k, fetch_k=fetch_k)

        if not docs_with_scores:
            def no_match_gen():
                yield "I couldn't find any relevant sections in the document to answer your question."
            return no_match_gen(), [], True

        context, sources = format_context_and_sources(docs_with_scores)
        prompt = build_system_prompt(context, question, history)

        # 3. Stream Token Generator Routing
        if provider == ProviderType.OLLAMA.value or "Ollama" in provider:
            response_stream = ollama.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                stream=True
            )

            def ollama_token_generator():
                try:
                    for chunk in response_stream:
                        content = _field(_field(chunk, "message", {}), "content", "")
                        if content:
                            yield content
                except Exception as e:
                    err_msg = str(e)
                    if "Connection" in err_msg or "refused" in err_msg.lower() or "111" in err_msg:
                        yield "\n\n⚠️ **Could not connect to Ollama service.**\n\nPlease ensure Ollama is running locally:\n```bash\nollama serve\nollama pull qwen2.5\n```"
                    else:
                        yield f"\n\n⚠️ **Error generating answer:** {err_msg}"

            return ollama_token_generator(), sources, True

        elif "Local Transformers" in provider or "TinyLlama" in model_name:
            def local_transformers_generator():
                try:
                    pipe = get_local_transformers_pipe(model_name)
                    messages = [{"role": "user", "content": prompt}]
                    res = pipe(messages, max_new_tokens=512)
                    output_text = res[0]["generated_text"][-1]["content"]
                    yield output_text
                except Exception as e:
                    yield f"⚠️ **Error running local transformers model ({model_name}):** {str(e)}"

            return local_transformers_generator(), sources, True

        else: # Default Hugging Face Cloud API
            def hf_token_generator():
                try:
                    client = InferenceClient(model=model_name, api_key=api_key or os.getenv("HF_TOKEN"))
                    stream = client.chat.completions.create(
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=1024,
                        stream=True
                    )
                    for chunk in stream:
                        if chunk.choices and len(chunk.choices) > 0:
                            content = chunk.choices[0].delta.content
                            if content:
                                yield content
                except Exception as e:
                    logger.warning(f"HF Streaming encounter issue ({e}). Attempting non-streaming fallback...")
                    try:
                        client = InferenceClient(model=model_name, api_key=api_key or os.getenv("HF_TOKEN"))
                        res = client.chat.completions.create(
                            messages=[{"role": "user", "content": prompt}],
                            max_tokens=1024,
                            stream=False
                        )
                        fallback_text = res.choices[0].message.content or ""
                        if fallback_text:
                            yield fallback_text
                        else:
                            yield f"\n\n⚠️ **Error streaming from Hugging Face API ({model_name}):** {str(e)}"
                    except Exception as err2:
                        yield f"\n\n⚠️ **Error connecting to Hugging Face API ({model_name}):** {str(err2)}"

            return hf_token_generator(), sources, True

    except Exception as e:
        err_msg = str(e)
        logger.error(f"Error preparing stream_ask_question: {e}", exc_info=True)
        def fallback_err_gen():
            yield f"⚠️ Error preparing model request: {err_msg}"
        return fallback_err_gen(), [], False


def main():
    parser = argparse.ArgumentParser(description="Query the RAG system using Qwen / TinyLlama / Ollama.")
    parser.add_argument("--file", "-f", type=str, help="Optional PDF file path to ingest before querying.")
    parser.add_argument("--query", "-q", type=str, help="Single question to answer.")
    parser.add_argument("--db", type=str, default=DEFAULT_DB_DIR, help="ChromaDB directory path.")
    parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER, help="Provider name.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME, help="Model name.")

    args = parser.parse_args()

    if args.file:
        print(f"Ingesting document: {args.file}...")
        ingest_res = ingest_pdf(args.file, db_dir=args.db)
        if not ingest_res["success"]:
            print(f"Ingestion failed: {ingest_res['error']}")
            return

    if not is_db_ready(args.db):
        print(f"No vector database found at '{args.db}'. Use --file <path_to_pdf> to ingest a document first.")
        return

    if args.query:
        print(f"\nQuestion: {args.query}")
        result = ask_question(args.query, db_dir=args.db, model_name=args.model, provider=args.provider)
        print("\nAnswer:\n", result["answer"])
        if result.get("sources"):
            print("\nSources Used:")
            for src in result["sources"]:
                print(f" - {src['filename']} ({src['page']} | Relevance: {src.get('relevance_percent', 'N/A')}%)")
        return

    print("=" * 60)
    print(f" RAG CHATBOT (Provider: {args.provider} | Model: {args.model})")
    print("=" * 60)
    print("Type 'exit' or 'quit' to exit.\n")

    history = []

    while True:
        try:
            question = input("\nYou: ").strip()
            if not question:
                continue
            if question.lower() in ("exit", "quit"):
                print("Goodbye!")
                break

            result = ask_question(
                question,
                db_dir=args.db,
                model_name=args.model,
                provider=args.provider,
                history=history
            )

            print(f"\nBot:\n{result['answer']}")

            if result["success"]:
                history.append({"role": "user", "content": question})
                history.append({"role": "assistant", "content": result["answer"]})

                if result.get("sources"):
                    print("\n[Sources referenced]:")
                    for src in result["sources"]:
                        print(f"  • Snippet {src['index']}: {src['filename']} ({src['page']} | Relevance: {src.get('relevance_percent', 'N/A')}%)")

        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break


if __name__ == "__main__":
    main()