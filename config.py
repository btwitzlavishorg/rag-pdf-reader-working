import os
from enum import Enum

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_DB_DIR = os.path.join(BASE_DIR, "db")

class ProviderType(str, Enum):
    HF_CLOUD = "Hugging Face API (Cloud - No Install Needed)"
    OLLAMA = "Ollama (Local)"

# Model and embedding configurations
DEFAULT_PROVIDER = ProviderType.HF_CLOUD.value
DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_OLLAMA_MODEL = "qwen2.5"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# RAG parameters
# MiniLM-L6-v2 has a 256 token (~750 char) max length, so 600 chars avoids truncation
CHUNK_SIZE = 600
CHUNK_OVERLAP = 120
DEFAULT_K = 6
DEFAULT_FETCH_K = 24
MIN_RELEVANCE_SCORE = 0.2

