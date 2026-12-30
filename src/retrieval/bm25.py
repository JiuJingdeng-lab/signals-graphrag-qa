"""Simple mixed Chinese, English and formula tokenization and BM25."""
import re
from rank_bm25 import BM25Okapi
from .models import RetrievalResult

TOKEN = re.compile(r'[\u4e00-\u9fff]+|[a-zA-Z][a-zA-Z0-9_]*(?:\([a-zA-Z0-9_]+\))?|\d+(?:\.\d+)?|[^\w\s]', re.UNICODE)


def tokenize(text: str) -> list[str]:
    result = []
    for match in TOKEN.findall(text.lower()):
        if re.fullmatch(r'[\u4e00-\u9fff]+', match):
            result.extend(match)
            result.extend(match[i:i+2] for i in range(len(match)-1))
        else:
            result.append(match)
    return result


class BM25Index:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        corpus = [tokenize(c['text']) for c in self.chunks]
        self.index = BM25Okapi(corpus) if corpus and any(corpus) else None

    def search(self, query, top_k=5):
        if self.index is None or top_k <= 0 or not tokenize(query):
            return []
        scores = self.index.get_scores(tokenize(query))
        indices = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:top_k]
        return [RetrievalResult(chunk_id=self.chunks[i]['chunk_id'], source=self.chunks[i]['source'], section=self.chunks[i]['section'], text=self.chunks[i]['text'], score=float(scores[i])) for i in indices]
