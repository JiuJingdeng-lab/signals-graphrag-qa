"""Evidence-grounded question answering."""
import json
import logging
import re
import time
import unicodedata
from pathlib import Path
from typing import Literal
from pydantic import BaseModel
from src.config import get_settings
from src.graph.schema import load_alias_map
from src.graph.store import GraphStore
from src.llm_client import SiliconFlowClient
from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.models import RetrievalResult
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore

log = logging.getLogger(__name__)
Mode = Literal['vector_only', 'hybrid_rrf', 'hybrid_rerank', 'graphrag']
CHUNKS_PATH = Path('data/processed/chunks.jsonl')
SYSTEM = '''你是信号与系统课程的问答助手。仅依据提供的文档片段和图谱路径作答，不要编造；图谱是自动抽取的辅助线索，可能有误，应优先依据文档。关键结论使用文档编号 [1]、[2] 等标注来源；只有图谱支持而片段无法验证的结论应注明依据不足，不要伪造文档引用。如果上下文不足以回答，明确说明“现有资料未提及”或“依据不足”。'''


class QAResponse(BaseModel):
    question: str
    mode: Mode
    answer: str
    citations: list[RetrievalResult]
    graph_paths: list[str]
    latency_ms: float


def load_chunks():
    return [json.loads(line) for line in CHUNKS_PATH.read_text(encoding='utf-8').splitlines() if line.strip()]


def build_retriever():
    settings = get_settings()
    client = SiliconFlowClient(settings)
    return Retriever(VectorStore(client, settings), BM25Index(load_chunks()), client), client


def match_keywords(question, aliases, node_names):
    text = unicodedata.normalize('NFKC', question).casefold()
    candidates = [(alias, canonical) for alias, canonical in aliases.items()]
    candidates.extend((unicodedata.normalize('NFKC', name).casefold(), name) for name in node_names)
    matches = []
    for alias, canonical in candidates:
        if not alias:
            continue
        pattern = re.escape(alias)
        if alias[0].isascii() and alias[0].isalnum():
            pattern = r'(?<![a-z0-9])' + pattern
        if alias[-1].isascii() and alias[-1].isalnum():
            pattern += r'(?![a-z0-9])'
        for m in re.finditer(pattern, text):
            matches.append((m.start(), m.end(), canonical))
    occupied, found = [], []
    for start, end, name in sorted(matches, key=lambda m: (-(m[1]-m[0]), m[0])):
        if any(start < e and end > s for s, e in occupied):
            continue
        occupied.append((start, end))
        if name.casefold() not in {n.casefold() for n in found}:
            found.append(name)
    return found


def graph_context(question):
    settings = get_settings()
    aliases = load_alias_map(settings.aliases_path)
    store = GraphStore(aliases, settings)
    try:
        with store.driver.session() as session:
            names = [r['name'] for r in session.run('MATCH (n:Entity) RETURN n.name AS name') if r['name']]
        terms = match_keywords(question, aliases, names)
        if not terms:
            return [], []
        result = store.query_subgraph(terms, max_hops=2, limit=20)
        ids = store.query_evidence_chunk_ids(terms, max_hops=2, limit=100)
        return (result.splitlines() if result else []), ids
    finally:
        store.close()


def expand_graph_citations(question, citations, evidence_ids, chunks, limit=3):
    """Append actual evidence chunks; scores of zero denote graph-only additions."""
    existing = {c.chunk_id for c in citations}
    by_id = {c['chunk_id']: c for c in chunks}
    words = set(tokenize(question))
    candidates = []
    for order, chunk_id in enumerate(dict.fromkeys(evidence_ids)):
        chunk = by_id.get(chunk_id)
        if not chunk or chunk_id in existing:
            continue
        tokens = set(tokenize(chunk['section'] + ' ' + chunk['text']))
        relevance = len(words & tokens)
        formula = int('$$' in chunk['text'] or bool(re.search(r'\$[^$]+\$', chunk['text'])))
        candidates.append((-relevance, -formula, order, chunk))
    candidates.sort(key=lambda x: x[:3])
    additions = [RetrievalResult(chunk_id=c['chunk_id'], source=c['source'], section=c['section'], text=c['text'], score=0.0) for _, _, _, c in candidates[:limit]]
    return list(citations) + additions


def answer_question(question: str, mode: Mode = 'graphrag', top_k: int = 5) -> QAResponse:
    started = time.perf_counter()
    question = question.strip()
    if not question or mode not in ('vector_only', 'hybrid_rrf', 'hybrid_rerank', 'graphrag') or top_k < 1:
        raise ValueError('Invalid question, mode, or top_k')
    retriever, client = build_retriever()
    citations = retriever.retrieve(question, mode='hybrid_rerank' if mode == 'graphrag' else mode, top_k=top_k, candidate_k=max(15, top_k))
    paths = []
    if mode == 'graphrag':
        try:
            paths, evidence_ids = graph_context(question)
            citations = expand_graph_citations(question, citations, evidence_ids, load_chunks())
        except Exception as exc:
            log.warning('Neo4j graph unavailable; falling back to retrieval (%s)', type(exc).__name__)
    documents = '\n\n'.join(f'[{i}] {c.source} / {c.section}\n{c.text}' for i, c in enumerate(citations, 1)) or '无'
    graph = '\n'.join(paths) or '无'
    answer = client.chat([{'role':'system', 'content':SYSTEM}, {'role':'user', 'content':f'问题：{question}\n\n文档片段：\n{documents}\n\n图谱路径（仅供参考）：\n{graph}'}])
    return QAResponse(question=question, mode=mode, answer=answer, citations=citations, graph_paths=paths, latency_ms=(time.perf_counter()-started)*1000)
