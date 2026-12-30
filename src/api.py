"""HTTP interface for QA and incremental indexing."""
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints
from src.config import get_settings, setup_logging
from src.graph.schema import load_alias_map
from src.graph.store import GraphStore
from src.ingest.pipeline import run_pipeline
from src.llm_client import SiliconFlowClient
from src.pipeline import Mode, QAResponse, answer_question, load_chunks
from src.retrieval.vector_store import VectorStore

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    setup_logging()
    log.info('QA service starting')
    yield
    log.info('QA service stopped')


app = FastAPI(lifespan=lifespan)


class QueryRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    mode: Mode = 'graphrag'
    top_k: int = Field(default=5, ge=1, le=100)


def health_status():
    count = len(load_chunks())
    settings = get_settings()
    store = None
    graph = {'connected': False, 'nodes': None, 'relationships': None}
    try:
        store = GraphStore(load_alias_map(settings.aliases_path), settings)
        graph.update(store.get_stats())
        graph['connected'] = True
    except Exception as exc:
        log.warning('Neo4j unavailable during health check (%s)', type(exc).__name__)
    finally:
        if store:
            store.close()
    return {'status': 'ok', 'chunk_count': count, 'neo4j': graph}


def incremental_ingest():
    settings = get_settings()
    result = run_pipeline(settings.raw_data_dir, Path('storage/manifest.json'), Path('data/processed/chunks.jsonl'))
    chunks = load_chunks()
    store = VectorStore(SiliconFlowClient(settings), settings)
    current = {c['chunk_id'] for c in chunks}
    indexed = set(store.collection.get(include=[])['ids'])
    missing = [c for c in chunks if c['chunk_id'] not in indexed]
    store.upsert_chunks(missing)
    stale = (indexed - current) | (set(result.stale_chunk_ids) - current)
    store.delete_by_ids(stale)
    return {**asdict(result), 'vectors_upserted': len(missing), 'vectors_deleted': len(stale)}


@app.get('/health')
def health():
    try:
        return health_status()
    except Exception:
        log.error('Health check failed')
        raise HTTPException(status_code=500, detail='Health check failed') from None


@app.post('/query', response_model=QAResponse)
def query(request: QueryRequest):
    try:
        return answer_question(request.question, request.mode, request.top_k)
    except Exception:
        log.error('Query failed')
        raise HTTPException(status_code=500, detail='Question answering failed') from None


@app.post('/ingest')
def ingest():
    try:
        return incremental_ingest()
    except Exception:
        log.error('Ingestion failed')
        raise HTTPException(status_code=500, detail='Ingestion failed; retry to reconcile the index') from None
