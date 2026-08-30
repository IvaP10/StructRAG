from typing import List, Dict, Any, Optional, Tuple
from uuid import UUID
import config
from database import vector_db
from embedder import embedder
import logging
import numpy as np
import time
import re
import asyncio
import httpx
import math

logger = logging.getLogger(__name__)

class EnhancedRetriever:

    def __init__(self):
        # Local CrossEncoder removed. Now relies on RERANKER_API_URL
        pass

    def _extract_query_numbers(self, query: str) -> List[str]:
        patterns = [
            r'-?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[KMBkmb](?:illion)?)?',
            r'-?\d+(?:\.\d+)?%',
            r'\b(?:19|20)\d{2}\b',
            r'\b(?:Q[1-4]|FY)\s*\d{2,4}\b',
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
        ]
        numbers = []
        for p in patterns:
            numbers.extend(re.findall(p, query, re.IGNORECASE))
        return list(set(numbers))

    def _get_adaptive_weights(self, query: str) -> Tuple[float, float]:
        q = query.lower()
        has_numbers = bool(re.search(r'\d', query))
        exact_keywords = sum(1 for kw in ['code','number','id','exact','name','date','year','price','url','github','parameter'] if kw in q)
        semantic_keywords = sum(1 for kw in ['how','why','what is','explain','describe','summary','overview','concept','purpose','role'] if kw in q)

        if has_numbers or exact_keywords > semantic_keywords:
            return 0.4, 0.6
        return config.DENSE_WEIGHT, config.SPARSE_WEIGHT

    async def retrieve_context(self, query: str, chunks_metadata: List[Dict[str, Any]], document_id: Optional[UUID] = None) -> Dict[str, Any]:
        start_time = time.time()
        exp = config.MODE

        if not query or not query.strip() or not chunks_metadata:
            return self._empty_context()

        query_numbers = self._extract_query_numbers(query)

        candidates = await self._hybrid_search(query, document_id)

        if not candidates:
            return self._empty_context()

        if query_numbers:
            candidates = self._boost_numeric_matches(candidates, query_numbers, chunks_metadata)

        candidates, rerank_scores = await self._rerank(query, candidates, exp["top_k_rerank"])

        candidates, rerank_scores = self._adaptive_rerank_filter(candidates, rerank_scores)

        candidates, rerank_scores = self._absolute_relevance_gate(candidates, rerank_scores)
        if not candidates:
            context_data = self._empty_context()
            context_data["metrics"]["rejected_by_relevance_gate"] = True
            context_data["metrics"]["retrieval_time_ms"] = (time.time() - start_time) * 1000
            return context_data

        if config.ENABLE_DEDUPLICATION:
            candidates = self._deduplicate_fast(candidates, exp["dedup_threshold"])

        context_data = self._build_context(candidates, chunks_metadata, rerank_scores[:len(candidates)])
        context_data["metrics"]["retrieval_time_ms"] = (time.time() - start_time) * 1000
        return context_data

    async def _hybrid_search(self, query: str, document_id: Optional[UUID] = None) -> List[Dict[str, Any]]:
        dense_w, sparse_w = self._get_adaptive_weights(query)

        dense_emb, sparse_vec = await asyncio.gather(
            asyncio.to_thread(embedder.embed_query, query),
            asyncio.to_thread(embedder.create_sparse_vector, query, "query")
        )

        dense_res, sparse_res = await asyncio.gather(
            asyncio.to_thread(vector_db.dense_search, document_id, dense_emb, config.TOP_K_INITIAL),
            asyncio.to_thread(vector_db.sparse_search, document_id, sparse_vec, config.TOP_K_INITIAL)
        )

        return self._fuse_results(dense_res, sparse_res, dense_w, sparse_w)

    def _fuse_results(self, dense: List, sparse: List, dw: float, sw: float) -> List[Dict[str, Any]]:
        k = config.RRF_K_PARAM
        scores: Dict[str, float] = {}
        pool: Dict[str, Dict] = {}

        for rank, r in enumerate(dense, 1):
            cid = r["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + dw / (k + rank)
            candidate = dict(r)
            candidate["dense_score"] = float(r.get("score", 0.0))
            pool[cid] = candidate

        for rank, r in enumerate(sparse, 1):
            cid = r["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + sw / (k + rank)
            pool.setdefault(cid, r)

        ranked = sorted(scores, key=lambda x: scores[x], reverse=True)
        for cid in ranked:
            pool[cid]["score"] = scores[cid]
        return [pool[cid] for cid in ranked]

    def _boost_numeric_matches(self, candidates: List[Dict], query_numbers: List[str], chunks_metadata: List[Dict]) -> List[Dict]:
        meta_map = {c["id"]: c for c in chunks_metadata}
        boost = config.MODE["numeric_boost_factor"]
        for c in candidates:
            meta = meta_map.get(c["chunk_id"])
            if not meta:
                continue
            chunk_nums = [n["value"] for n in meta.get("metadata", {}).get("numbers", [])]
            if any(qn in chunk_nums for qn in query_numbers):
                c["score"] *= boost
                c["numeric_boost"] = True
        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates

    async def _rerank(self, query: str, candidates: List[Dict], top_k: int) -> Tuple[List[Dict], List[float]]:
        if not candidates:
            return [], []

        api_url = getattr(config, "RERANKER_API_URL", "")
        if not api_url:
            scores = [float(c.get("score", 0.0)) for c in candidates]
            return self._sort_reranked(candidates, scores, top_k)

        pairs = [{"query": query, "text": c["text"]} for c in candidates]

        scores = None
        timeout = getattr(config, "RERANKER_TIMEOUT_SECONDS", 20.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                headers = {"Authorization": f"Bearer {config.RERANKER_API_KEY}"} if getattr(config, "RERANKER_API_KEY", "") else {}
                payload = {"pairs": pairs}
                response = await client.post(api_url, json=payload, headers=headers)
                response.raise_for_status()
                body = response.json()
                scores = body.get("scores", []) if isinstance(body, dict) else body
            except Exception as e:
                logger.warning(f"Reranker API fallback triggered. Failed at {api_url}: {e}")
                scores = None

        if not isinstance(scores, list) or len(scores) != len(candidates):
            logger.warning(
                "Reranker returned %s scores for %s candidates; using fusion scores instead.",
                len(scores) if isinstance(scores, list) else "invalid",
                len(candidates),
            )
            scores = [float(c.get("score", 0.0)) for c in candidates]

        try:
            scores = [float(score) if math.isfinite(float(score)) else 0.0 for score in scores]
        except (TypeError, ValueError):
            logger.warning("Reranker returned non-numeric scores; using fusion scores instead.")
            scores = [float(c.get("score", 0.0)) for c in candidates]

        return self._sort_reranked(candidates, scores, top_k)

    @staticmethod
    def _sort_reranked(
        candidates: List[Dict], scores: List[float], top_k: int
    ) -> Tuple[List[Dict], List[float]]:
        ranked = []
        for candidate, score in zip(candidates, scores):
            item = dict(candidate)
            item["rerank_score"] = float(score)
            ranked.append(item)
        ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
        ranked = ranked[:top_k]
        return ranked, [item["rerank_score"] for item in ranked]

    def _adaptive_rerank_filter(self, candidates: List[Dict], scores: List[float]) -> Tuple[List[Dict], List[float]]:
        if not scores:
            return candidates, scores
        mean = np.mean(scores)
        std = np.std(scores)
        threshold = mean - 0.5 * std
        filtered = [(c, s) for c, s in zip(candidates, scores) if s >= threshold]
        if len(filtered) < 3:
            return candidates[:5], scores[:5]
        fc, fs = zip(*filtered)
        return list(fc), list(fs)

    def _absolute_relevance_gate(
        self, candidates: List[Dict], scores: List[float]
    ) -> Tuple[List[Dict], List[float]]:
        """Reject a result set whose best dense match is below the floor."""
        if not config.ENABLE_RELEVANCE_GATE or config.RELEVANCE_FLOOR <= 0:
            return candidates, scores

        dense_scores = [
            float(candidate["dense_score"])
            for candidate in candidates
            if "dense_score" in candidate
        ]
        if not dense_scores:
            # A sparse-only query has no comparable cosine score. Keep its
            # lexical results rather than rejecting them on an invented zero.
            return candidates, scores

        best = max(dense_scores)
        if config.LOG_RETRIEVAL_SCORES:
            logger.info(
                "Relevance gate: best dense cosine %.4f vs floor %.4f",
                best,
                config.RELEVANCE_FLOOR,
            )
        if best < config.RELEVANCE_FLOOR:
            return [], []
        return candidates, scores

    def _deduplicate_fast(self, candidates: List[Dict], threshold: float) -> List[Dict]:
        if not candidates:
            return candidates
        keep = []
        seen_texts = []
        for c in candidates:
            text = c["text"].lower().strip()
            words = set(text.split())
            is_dup = False
            for seen in seen_texts:
                intersection = len(words & seen)
                union = len(words | seen)
                if union > 0 and intersection / union >= threshold:
                    is_dup = True
                    break
            if not is_dup:
                keep.append(c)
                seen_texts.append(words)
        return keep

    def _build_context(self, candidates: List[Dict], chunks_metadata: List[Dict], rerank_scores: List[float]) -> Dict[str, Any]:
        meta_map = {str(c["id"]): c for c in chunks_metadata}
        context_parts = []
        sources = []
        total_tokens = 0
        pw = max(0, config.PARENT_CONTEXT_WINDOW)

        for candidate in candidates:
            cid = str(candidate["chunk_id"])
            meta = meta_map.get(cid)
            if not meta:
                continue
            parent_id = meta.get("parent_id")
            if parent_id:
                parent = meta_map.get(str(parent_id))
                if parent:
                    pt = parent["text"]
                    ct = meta["text"]
                    start = pt.find(ct)
                    if start >= 0:
                        expanded = pt[max(0, start - pw): min(len(pt), start + len(ct) + pw)]
                    else:
                        expanded = ct
                else:
                    expanded = meta["text"]
            else:
                expanded = meta["text"]

            page = meta.get("page_number", 1)
            source = candidate.get("source_filename", meta.get("metadata", {}).get("source_filename", "unknown"))
            header = f"[[Source: {source} | Page: {page}]]\n"
            available = config.MAX_CONTEXT_TOKENS - total_tokens
            header_tokens = self._count_tokens(header)
            if available <= header_tokens:
                break

            expanded = self._truncate_to_tokens(expanded, available - header_tokens)
            if not expanded:
                break
            context_parts.append(header + expanded)
            used_tokens = self._count_tokens(header + expanded)
            sources.append({
                "chunk_id": cid,
                "text": expanded,
                "page": page,
                "source_filename": source,
                "score": candidate.get("rerank_score", candidate.get("score", 0.0)),
            })
            total_tokens += used_tokens

        all_scores = [c.get("rerank_score", c.get("score", 0.0)) for c in candidates]
        avg_r = float(np.mean(all_scores)) if all_scores else 0.0
        return {
            "context": "\n\n".join(context_parts),
            "sources": sources,
            "total_tokens": total_tokens,
            "retrieved_chunks": candidates,
            "rerank_scores": all_scores,
            "metrics": {
                "total_candidates": len(candidates),
                "final_chunks": len(sources),
                "avg_rerank_score": avg_r,
                "max_rerank_score": float(max(all_scores)) if all_scores else 0.0,
                "min_rerank_score": float(min(all_scores)) if all_scores else 0.0,
            }
        }

    @staticmethod
    def _count_tokens(text: str) -> int:
        try:
            import tiktoken
            return len(tiktoken.get_encoding("cl100k_base").encode(text))
        except Exception:
            return max(1, len(text.split()))

    @classmethod
    def _truncate_to_tokens(cls, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        try:
            import tiktoken
            encoding = tiktoken.get_encoding("cl100k_base")
            tokens = encoding.encode(text)
            if len(tokens) <= max_tokens:
                return text
            return encoding.decode(tokens[:max_tokens]).rstrip()
        except Exception:
            words = text.split()
            return " ".join(words[:max_tokens])

    def _empty_context(self) -> Dict[str, Any]:
        return {
            "context": "", "sources": [], "total_tokens": 0,
            "retrieved_chunks": [], "rerank_scores": [],
            "metrics": {"total_candidates": 0, "final_chunks": 0, "avg_rerank_score": 0.0, "max_rerank_score": 0.0, "min_rerank_score": 0.0, "rejected_by_relevance_gate": False}
        }

retriever = EnhancedRetriever()
