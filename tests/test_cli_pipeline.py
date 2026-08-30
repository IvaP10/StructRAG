import asyncio
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

import config
import httpx
from embedder import EnhancedEmbedder
from generator import EnhancedGenerator
from main import _CitationStream, consolidate_citations
from models import Chunk, ChunkType
from pdf_parser import FastPDFParser, PageProfiler
from pdf_parser import DoclingExtractor
from retriever import EnhancedRetriever
from database import EnhancedVectorDatabase


def test_parser_dispatch_handles_empty_page_list():
    parser = FastPDFParser(num_workers=2)
    assert parser._dispatch("unused.pdf", {}, 0) == []


def test_table_hint_reads_nested_pymupdf_drawing_items():
    from types import SimpleNamespace

    horizontal = [
        ("l", SimpleNamespace(x=0, y=i), SimpleNamespace(x=100, y=i))
        for i in range(3)
    ]
    vertical = [
        ("l", SimpleNamespace(x=i, y=0), SimpleNamespace(x=i, y=50))
        for i in range(2)
    ]

    class FakePage:
        def get_drawings(self):
            return [{"type": "s", "items": horizontal + vertical}]

    assert PageProfiler()._cheap_table_hint(FakePage()) is True


def test_docling_subset_uses_supported_pymupdf_api(tmp_path):
    import fitz

    pdf_path = tmp_path / "two-pages.pdf"
    document = fitz.open()
    document.new_page()
    document.new_page()
    document.save(pdf_path)
    document.close()

    class FakeConverter:
        def convert(self, path):
            subset = fitz.open(path)
            page_count = len(subset)
            subset.close()
            assert page_count == 1
            return SimpleNamespace(document=SimpleNamespace(iterate_items=lambda: []))

    extractor = DoclingExtractor.__new__(DoclingExtractor)
    extractor._converter = FakeConverter()

    assert extractor.extract_pages(str(pdf_path), [2]) == []


def test_citation_stream_handles_chunk_boundaries():
    stream = _CitationStream()
    visible = "".join(
        stream.feed(part)
        for part in [
            "Revenue was $10 million. [[Source: report.pdf | ",
            "Page: 1, 2]]",
        ]
    )
    visible += stream.finish()

    assert visible == "Revenue was $10 million. "
    assert stream.sources == {"report.pdf": {1, 2}}
    assert consolidate_citations("A [[Source: a.pdf | Page: 2]] B") == (
        "A B\n[Source: a.pdf | Page: 2]"
    )


def test_embedding_false_batch_size_uses_configured_batch(monkeypatch):
    embedder = EnhancedEmbedder()
    embedder.enable_cache = False
    calls = []

    def fake_embed(texts, batch_size):
        calls.append((list(texts), batch_size))
        return np.ones((len(texts), config.EMBEDDING_DIMENSION), dtype=np.float32)

    monkeypatch.setattr(embedder, "_ensure_openai", lambda: None)
    monkeypatch.setattr(embedder, "_embed_with_openai", fake_embed)
    result = embedder.embed_texts(["alpha", "beta"], batch_size=False)

    assert result.shape == (2, config.EMBEDDING_DIMENSION)
    assert calls[0][1] == config.EMBEDDING_BATCH_SIZE


def test_short_reranker_response_falls_back(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"scores": [0.9]}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setattr(config, "RERANKER_API_URL", "https://reranker.invalid")
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: FakeClient())
    candidates = [
        {"chunk_id": "a", "text": "alpha", "score": 0.4},
        {"chunk_id": "b", "text": "beta", "score": 0.3},
    ]

    ranked, scores = asyncio.run(EnhancedRetriever()._rerank("query", candidates, 2))

    assert [item["chunk_id"] for item in ranked] == ["a", "b"]
    assert scores == [0.4, 0.3]


def test_citation_metrics_support_a_consolidated_citation():
    generator = EnhancedGenerator.__new__(EnhancedGenerator)
    answer = "Revenue was $10 million. [[Source: report.pdf | Page: 1]]"
    context = "[[Source: report.pdf | Page: 1]]\nRevenue was $10 million."

    metrics = asyncio.run(generator._analyze_citations_async(answer, context))

    assert metrics["supported_claims"] == 1
    assert metrics["citation_f1"] == 1.0


def test_embedded_qdrant_indexes_and_searches_child_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setattr(config, "QDRANT_COLLECTION", "test_collection")
    monkeypatch.setattr(config, "EMBEDDING_DIMENSION", 8)

    document_id = uuid4()
    parent = Chunk(
        document_id=document_id,
        text="Parent context",
        page_number=1,
        token_count=2,
    )
    child = Chunk(
        document_id=document_id,
        parent_id=parent.id,
        text="Child context",
        chunk_type=ChunkType.TEXT,
        page_number=1,
        token_count=2,
    )
    dense = np.ones((2, 8), dtype=np.float32)
    sparse = [{1: 1.0}, {1: 0.5}]

    database = EnhancedVectorDatabase()
    database.index_chunks([parent, child], dense, sparse)
    results = database.dense_search(document_id, dense[1], limit=1)

    assert len(results) == 1
    assert results[0]["chunk_id"] == str(child.id)
