import hashlib
import math
import os
import re
from typing import Optional
from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from ecotrace.schemas.core import Rule

TOKEN_RE = re.compile(r"[a-z0-9_]+")
RRF_K = 60


class RetrievedRule(BaseModel):
    rule: Rule
    rrf_score: float
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    embedding_backend: str


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _rule_to_text(rule: Rule) -> str:
    equipment = ", ".join(rule.equipment_types)
    return (
        f"{rule.rule_id} | {rule.industry} | Equipment: {equipment} | "
        f"Pollutant: {rule.pollutant} | Basis: {rule.time_basis} | "
        f"Limit: {rule.operator} {rule.threshold} {rule.unit} | "
        f"{rule.clause_citation} | {rule.clause_text}"
    )


def _local_hash_embed(text: str, dim: int = 256) -> list[float]:
    """Deterministic unit-normalized feature-hash vector for offline/CI runs."""
    vec = [0.0] * dim
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        digest = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        idx = digest % dim
        sign = 1.0 if (digest >> 8) & 1 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HybridRuleRetriever:
    """Combines BM25 sparse retrieval + Qdrant dense retrieval via Reciprocal Rank Fusion."""

    def __init__(
        self,
        rules: list[Rule],
        collection_name: str = "ecotrace_rules",
        use_gemini_embeddings: Optional[bool] = None,
    ) -> None:
        self.rules = rules
        self.collection_name = collection_name
        self._rule_by_id = {r.rule_id: r for r in rules}
        self._corpus_texts = [_rule_to_text(r) for r in rules]

        # 1. Sparse BM25 index
        self._bm25 = BM25Okapi([_tokenize(t) for t in self._corpus_texts])

        # 2. Embedding backend selection
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        enable_gemini = bool(api_key) if use_gemini_embeddings is None else use_gemini_embeddings

        self._embedder = None
        if enable_gemini and api_key:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            self._embedder = GoogleGenerativeAIEmbeddings(
                model="gemini-embedding-001",
                output_dimensionality=768,
            )
            self.embedding_backend = "gemini-embedding-001"
            self._vector_dim = 768
        else:
            self.embedding_backend = "local-hash-fallback"
            self._vector_dim = 256

        # 3. Qdrant client (Qdrant Cloud if URL configured, else in-memory)
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_key = os.getenv("QDRANT_API_KEY")
        if qdrant_url:
            self._qdrant = QdrantClient(url=qdrant_url, api_key=qdrant_key)
        else:
            self._qdrant = QdrantClient(":memory:")

        self._index_qdrant()

    def _embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._embedder is not None:
            return self._embedder.embed_documents(texts)
        return [_local_hash_embed(t, self._vector_dim) for t in texts]

    def _embed_query(self, query: str) -> list[float]:
        if self._embedder is not None:
            return self._embedder.embed_query(query)
        return _local_hash_embed(query, self._vector_dim)

    def _index_qdrant(self) -> None:
        if self._qdrant.collection_exists(self.collection_name):
            self._qdrant.delete_collection(self.collection_name)

        self._qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self._vector_dim,
                distance=models.Distance.COSINE,
            ),
        )
        vectors = self._embed_documents(self._corpus_texts)
        points = [
            models.PointStruct(
                id=idx + 1,
                vector=vec,
                payload={"rule_id": rule.rule_id, "industry": rule.industry},
            )
            for idx, (rule, vec) in enumerate(zip(self.rules, vectors))
        ]
        self._qdrant.upsert(collection_name=self.collection_name, points=points, wait=True)

    def search(self, query: str, top_k: int = 5, candidate_k: int = 20) -> list[RetrievedRule]:
        """Retrieve top_k rules using Reciprocal Rank Fusion: score = sum(1 / (60 + rank))."""
        # Sparse ranks (BM25)
        scores = self._bm25.get_scores(_tokenize(query))
        scored_indices = sorted(range(len(self.rules)), key=lambda i: scores[i], reverse=True)
        positive_indices = [i for i in scored_indices if scores[i] > 0][:candidate_k]
        if not positive_indices:
            positive_indices = scored_indices[:candidate_k]

        bm25_ranks: dict[str, int] = {
            self.rules[idx].rule_id: rank
            for rank, idx in enumerate(positive_indices, start=1)
        }

        # Dense ranks (Qdrant)
        query_vec = self._embed_query(query)
        hits = self._qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            with_payload=True,
            limit=min(candidate_k, len(self.rules)),
        ).points

        dense_ranks: dict[str, int] = {}
        for rank, point in enumerate(hits, start=1):
            if point.payload and "rule_id" in point.payload:
                dense_ranks[str(point.payload["rule_id"])] = rank

        # Reciprocal Rank Fusion
        all_ids = set(bm25_ranks.keys()) | set(dense_ranks.keys())
        fused: list[RetrievedRule] = []
        for rule_id in all_ids:
            rrf = 0.0
            if rule_id in bm25_ranks:
                rrf += 1.0 / (RRF_K + bm25_ranks[rule_id])
            if rule_id in dense_ranks:
                rrf += 1.0 / (RRF_K + dense_ranks[rule_id])
            fused.append(
                RetrievedRule(
                    rule=self._rule_by_id[rule_id],
                    rrf_score=round(rrf, 6),
                    bm25_rank=bm25_ranks.get(rule_id),
                    dense_rank=dense_ranks.get(rule_id),
                    embedding_backend=self.embedding_backend,
                )
            )

        fused.sort(key=lambda item: item.rrf_score, reverse=True)
        return fused[:top_k]