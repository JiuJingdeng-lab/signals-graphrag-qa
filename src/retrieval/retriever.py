"""Unified vector, rank-fused, and reranked retrieval."""
from .models import RetrievalResult


def reciprocal_rank_fusion(ranked_lists, k=60):
    if k < 0:
        raise ValueError('k must be non-negative')
    scores, records, order = {}, {}, {}
    for ranking in ranked_lists:
        seen = set()
        for rank, item in enumerate(ranking, 1):
            if item.chunk_id in seen:
                continue
            seen.add(item.chunk_id)
            if item.chunk_id not in records:
                records[item.chunk_id] = item
                order[item.chunk_id] = len(order)
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1 / (k + rank)
    ids = sorted(scores, key=lambda key: (-scores[key], order[key]))
    return [records[key].model_copy(update={'score': scores[key]}) for key in ids]


class Retriever:
    def __init__(self, vector_store, bm25, client):
        self.vector_store, self.bm25, self.client = vector_store, bm25, client

    def retrieve(self, query, mode='hybrid_rerank', top_k=5, candidate_k=15):
        if mode not in {'vector_only', 'hybrid_rrf', 'hybrid_rerank'}:
            raise ValueError(f'Unknown retrieval mode: {mode}')
        if top_k <= 0 or candidate_k <= 0:
            raise ValueError('top_k and candidate_k must be positive')
        if mode == 'vector_only':
            return self.vector_store.search(query, top_k)
        candidates = reciprocal_rank_fusion([self.vector_store.search(query, candidate_k), self.bm25.search(query, candidate_k)])[:candidate_k]
        if mode == 'hybrid_rrf':
            return candidates[:top_k]
        reranked = self.client.rerank(query, [c.text for c in candidates], top_n=top_k)
        return [candidates[r['index']].model_copy(update={'score': float(r['relevance_score'])}) for r in reranked]
