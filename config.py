import logging
import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / "key.env")

for _lg in [
    "docling",
    "docling_core",
    "docling.document_converter",
    "docling.datamodel",
    "docling.models",
    "docling.pipeline",
    "docling.utils",
    "datasets",
    "httpx",
]:
    logging.getLogger(_lg).setLevel(logging.ERROR)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "structrag")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

# Embedded Qdrant is the default so the CLI works without a separate service.
# Set QDRANT_PATH= to use the host/port connection instead.
QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_storage").strip()

CHUNK_SIZE_PARENT = int(os.getenv("CHUNK_SIZE_PARENT", 600))
CHUNK_SIZE_CHILD = int(os.getenv("CHUNK_SIZE_CHILD", 300))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 75))

RESPECT_SENTENCE_BOUNDARIES = os.getenv("RESPECT_SENTENCE_BOUNDARIES", "true").lower() == "true"
RESPECT_PARAGRAPH_BOUNDARIES = os.getenv("RESPECT_PARAGRAPH_BOUNDARIES", "true").lower() == "true"

TOP_K_INITIAL = int(os.getenv("TOP_K_INITIAL", 30))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", 15))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", 4000))

DYNAMIC_THRESHOLD_PERCENTILE = float(os.getenv("DYNAMIC_THRESHOLD_PERCENTILE", 0.70))
DYNAMIC_THRESHOLD_MULTIPLIER = float(os.getenv("DYNAMIC_THRESHOLD_MULTIPLIER", 0.7))

RERANK_SCORE_THRESHOLD = float(os.getenv("RERANK_SCORE_THRESHOLD", 0.08))

RRF_K_PARAM = int(os.getenv("RRF_K_PARAM", 100))

DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", 0.70))
SPARSE_WEIGHT = float(os.getenv("SPARSE_WEIGHT", 0.30))

ENABLE_DEDUPLICATION = True
DEDUP_SIMILARITY_THRESHOLD = float(os.getenv("DEDUP_SIMILARITY_THRESHOLD", 0.90))

ENABLE_MMR = True
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", 0.8))

EMBEDDING_MODEL_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}

OPENAI_EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
)
EMBEDDING_MODEL = OPENAI_EMBEDDING_MODEL
EMBEDDING_DIMENSION = int(
    os.getenv(
        "EMBEDDING_DIMENSION",
        EMBEDDING_MODEL_DIMENSIONS.get(OPENAI_EMBEDDING_MODEL, 1536),
    )
)

EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", 2048))
OPENAI_EMBEDDING_MAX_TOKENS_PER_INPUT = int(
    os.getenv("OPENAI_EMBEDDING_MAX_TOKENS_PER_INPUT", 8191)
)
OPENAI_EMBEDDING_MAX_TOKENS_PER_REQUEST = int(
    os.getenv("OPENAI_EMBEDDING_MAX_TOKENS_PER_REQUEST", 250000)
)

RERANKER_MODEL = os.getenv("RERANKER_MODEL", "")
RERANKER_API_URL = os.getenv("RERANKER_API_URL", "").strip()
RERANKER_API_KEY = os.getenv("RERANKER_API_KEY", "")
RERANKER_TIMEOUT_SECONDS = float(os.getenv("RERANKER_TIMEOUT_SECONDS", 20.0))

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_VERIFIER_MODEL = os.getenv("LLM_VERIFIER_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.0))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 800))

ABSTENTION_THRESHOLD = float(os.getenv("ABSTENTION_THRESHOLD", 0.20))
PARENT_CONTEXT_WINDOW = int(os.getenv("PARENT_CONTEXT_WINDOW", 100))

CONFIDENCE_CALIBRATION = {
    "use_calibration": True,
    "verification_weight": 0.30,
    "source_quality_weight": 0.25,
    "citation_quality_weight": 0.25,
    "retrieval_confidence_weight": 0.20,
}

MODE = {
    "name": "Hybrid Quality-First",
    "use_dense": True,
    "use_sparse": True,
    "use_reranker": True,
    "apply_score_threshold": False,
    "dynamic_threshold": False,
    "use_query_rewriting": False,
    "use_mmr": False,
    "mmr_lambda": 0.8,
    "adaptive_threshold": False,
    "min_rerank_score": RERANK_SCORE_THRESHOLD,
    "dedup_method": "fast",
    "dedup_threshold": DEDUP_SIMILARITY_THRESHOLD,
    "context_strategy": "child_with_parent_context",
    "top_k_initial": TOP_K_INITIAL,
    "top_k_rerank": TOP_K_RERANK,
    "abstention_enabled": True,
    "atomic_fact_verification": True,
    "hallucination_penalty": 0.98,
    "numeric_verification": True,
    "numeric_exact_match": True,
    "extract_numeric_context": True,
    "citation_quality_weight": 0.25,
    "require_citations_for_claims": True,
    "citation_recall_threshold": 0.65,
    "rerank_by_query_similarity": True,
    "parent_context_window": PARENT_CONTEXT_WINDOW,
    "dense_weight": DENSE_WEIGHT,
    "sparse_weight": SPARSE_WEIGHT,
    "use_llm_listwise_rerank": False,
    "query_adaptive_weights": True,
    "numeric_boost_factor": 2.0,
}

ENABLE_EMBEDDING_CACHE = os.getenv("ENABLE_EMBEDDING_CACHE", "true").lower() == "true"
CACHE_DIR = Path(os.getenv("CACHE_DIR", ".cache")).expanduser()
if not CACHE_DIR.is_absolute():
    CACHE_DIR = PROJECT_ROOT / CACHE_DIR
CACHE_DIR.mkdir(parents=True, exist_ok=True)

LOG_LEVEL = os.getenv("LOG_LEVEL", "WARNING").upper()
LOG_RETRIEVAL_SCORES = os.getenv("LOG_RETRIEVAL_SCORES", "true").lower() == "true"

ENABLE_RELEVANCE_GATE = os.getenv("ENABLE_RELEVANCE_GATE", "true").lower() == "true"
RELEVANCE_FLOOR = float(os.getenv("RELEVANCE_FLOOR", 0.28))


def _validate_settings() -> None:
    problems = []
    if CHUNK_SIZE_PARENT <= CHUNK_SIZE_CHILD:
        problems.append("CHUNK_SIZE_PARENT must be greater than CHUNK_SIZE_CHILD")
    if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE_CHILD:
        problems.append("CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE_CHILD")
    if abs(DENSE_WEIGHT + SPARSE_WEIGHT - 1.0) >= 0.01:
        problems.append("DENSE_WEIGHT + SPARSE_WEIGHT must equal 1.0")
    if TOP_K_INITIAL < 1 or TOP_K_RERANK < 1 or TOP_K_RERANK > TOP_K_INITIAL:
        problems.append("TOP_K_RERANK must be between 1 and TOP_K_INITIAL")
    if EMBEDDING_DIMENSION <= 0:
        problems.append("EMBEDDING_DIMENSION must be positive")
    if EMBEDDING_BATCH_SIZE < 1:
        problems.append("EMBEDDING_BATCH_SIZE must be positive")
    if MAX_CONTEXT_TOKENS < 1:
        problems.append("MAX_CONTEXT_TOKENS must be positive")
    if problems:
        raise ValueError("Invalid configuration: " + "; ".join(problems))


_validate_settings()
