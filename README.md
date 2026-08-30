<div align="center">

# StructRAG
**Hybrid retrieval-augmented generation for structurally complex PDFs**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

StructRAG extracts, indexes, and answers questions about financial, academic,
and other layout-heavy PDF documents with source-aware responses.

</div>

## What it does

StructRAG is a local CLI pipeline for documents that ordinary text-only RAG
systems often handle poorly:

- **Layout-aware extraction** uses PyMuPDF for normal text, pdfplumber for
  ruled tables, and optional Docling OCR for scanned pages.
- **Hierarchical chunking** creates parent context chunks and smaller child
  retrieval chunks while preserving page and layout metadata.
- **Hybrid retrieval** combines OpenAI dense embeddings with deterministic,
  hash-based BM25-style sparse vectors in Qdrant and fuses the results with
  reciprocal rank fusion.
- **Grounded answers** use a relevance gate, optional HTTP reranking, exact
  numeric checks, claim verification, and consolidated source/page citations.

The pipeline is intentionally CLI-focused. It does not start a web server or
upload documents anywhere by itself.

## Data flow

`PDF → page profiling → extraction → parent/child chunks → dense + sparse vectors → Qdrant → retrieval → verified cited answer`

## Requirements

- Python 3.12 or newer
- An OpenAI API key for dense embeddings and answer generation
- No separate Qdrant process when using the default embedded storage

OCR and RAGAS evaluation are optional because they add large dependencies.

## Quick start

```bash
git clone https://github.com/IvaP10/StructRAG.git
cd StructRAG

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

cp key.env.example key.env
# Edit key.env and set OPENAI_API_KEY.

python main.py /path/to/a/document.pdf
# Or index every .pdf in a folder:
python main.py /path/to/documents/
```

The first run creates the local `qdrant_storage/` directory. It is ignored by
Git and is rebuilt when a new CLI ingestion run starts.

### Qdrant modes

Embedded Qdrant is enabled by default with `QDRANT_PATH=./qdrant_storage`.
For a running Qdrant server, set `QDRANT_PATH=` and configure:

```env
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION=structrag
```

Cloud Qdrant can be used with `QDRANT_API_KEY` and a host name or URL. Keep
credentials in `key.env`; never commit that file.

## Interactive commands

Once ingestion has started, the prompt accepts:

- a natural-language question about the loaded PDFs;
- `status` to show ingestion progress and errors;
- `stats` to show documents, pages, chunks, and token counts;
- `quit`, `exit`, or `q` to stop.

The CLI can accept a query while a folder is still being indexed. It searches
the documents that have completed indexing so far.

## Configuration

All settings are read from `key.env` or environment variables. Useful
overrides include:

| Variable | Default | Purpose |
|---|---:|---|
| `QDRANT_PATH` | `./qdrant_storage` | Embedded Qdrant directory; empty uses host/port |
| `QDRANT_COLLECTION` | `structrag` | Collection name |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Dense embedding model |
| `EMBEDDING_DIMENSION` | model dimension | Stored dense-vector size |
| `LLM_MODEL` | `gpt-4o-mini` | Answer model; GPT-5 models are also supported |
| `LLM_MAX_TOKENS` | `800` | Answer output limit |
| `TOP_K_INITIAL` | `30` | Initial candidates per retrieval path |
| `TOP_K_RERANK` | `15` | Candidates retained after reranking |
| `MAX_CONTEXT_TOKENS` | `4000` | Context budget sent to the LLM |
| `ENABLE_RELEVANCE_GATE` | `true` | Refuse weak dense matches before generation |
| `RERANKER_API_URL` | empty | Optional reranker HTTP endpoint |

See [`key.env.example`](key.env.example) for a safe template and the complete
set of commonly used options.

## Optional features

Install OCR support for scanned PDFs:

```bash
python -m pip install -r requirements-optional.txt
```

Docling is loaded only when the page profiler identifies scanned pages. If it
is not installed, those pages are reported as unavailable instead of making
the whole import fail.

## Evaluation

The optional `evaluate.py` harness expects a JSON dataset containing `query`
and `expected_answer` fields. Install the optional evaluation dependencies and
run:

```bash
python -m pip install -r requirements-optional.txt
python evaluate.py
```

## Development and verification

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m compileall -q .
```

The tests stub external calls where possible. A passing test suite verifies
local code paths; it does not substitute for a live OpenAI request. For a live
run, use a real API key and inspect the indexed result, answer, citations, and
confidence output.

## Repository layout

```text
StructRAG/
├── main.py                  # CLI entry point, ingestion, and interactive loop
├── pdf_parser.py            # Page profiling and extraction backends
├── chunker.py               # Parent/child chunk construction
├── embedder.py              # Dense OpenAI and sparse BM25-style vectors
├── database.py              # Embedded/server Qdrant storage and search
├── retriever.py             # Hybrid fusion, gating, reranking, and context
├── generator.py             # Streaming generation and verification
├── models.py                # Pydantic document and chunk models
├── config.py                # Environment-backed configuration
├── evaluate.py              # Optional RAGAS evaluation harness
├── tests/                   # Focused local regression tests
├── key.env.example          # Configuration template without secrets
└── requirements*.txt        # Core, optional, and development dependencies
```

## Contributing

1. Create a branch for your change.
2. Run `python -m pytest -q` and `python -m compileall -q .`.
3. Keep credentials, PDFs, Qdrant data, caches, and evaluation output out of
   commits.
4. Open a pull request with the behavior change and verification evidence.

## License

MIT. See [`LICENSE`](LICENSE).
