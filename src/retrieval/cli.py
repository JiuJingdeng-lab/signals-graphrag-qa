"""Build and query the local retrieval indexes."""
import argparse
import json
import logging
from pathlib import Path
from src.config import get_settings, setup_logging
from src.llm_client import SiliconFlowClient
from .bm25 import BM25Index
from .retriever import Retriever
from .vector_store import VectorStore


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('index')
    query = sub.add_parser('query')
    query.add_argument('query')
    query.add_argument('--mode', choices=['vector_only', 'hybrid_rrf', 'hybrid_rerank'], default='hybrid_rerank')
    query.add_argument('--top-k', type=int, default=5)
    query.add_argument('--candidate-k', type=int, default=15)
    args = parser.parse_args()
    setup_logging()
    chunks = [json.loads(line) for line in Path('data/processed/chunks.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    client = SiliconFlowClient()
    store = VectorStore(client, get_settings())
    if args.command == 'index':
        store.upsert_chunks(chunks)
        current = {c['chunk_id'] for c in chunks}
        stale = set(store.collection.get(include=[])['ids']) - current
        store.delete_by_ids(stale)
        logging.getLogger(__name__).info('Indexed %d chunks; removed %d stale chunks', len(chunks), len(stale))
    else:
        hits = Retriever(store, BM25Index(chunks), client).retrieve(args.query, args.mode, args.top_k, args.candidate_k)
        for rank, hit in enumerate(hits, 1):
            print(f'{rank}. {hit.source} | {hit.section} | score={hit.score:.6f}\n   {" ".join(hit.text.split())[:120]}')


if __name__ == '__main__':
    main()
