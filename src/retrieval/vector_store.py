"""Persistent Chroma index, using the shared cached embedding client."""
import chromadb
from src.config import get_settings
from .models import RetrievalResult


class VectorStore:
    def __init__(self, client, settings=None, batch_size=32):
        self.settings = settings or get_settings()
        self.client = client
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        self.batch_size = batch_size
        self.db = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
        self.collection = self.db.get_or_create_collection('chunks', metadata={'hnsw:space': 'cosine', 'embedding_model': self.settings.embedding_model}, embedding_function=None)
        if (self.collection.metadata or {}).get('embedding_model') != self.settings.embedding_model:
            raise ValueError('Chroma collection embedding model does not match settings')

    def upsert_chunks(self, chunks):
        chunks = list(chunks)
        for offset in range(0, len(chunks), self.batch_size):
            batch = chunks[offset:offset + self.batch_size]
            vectors = self.client.embed([c['text'] for c in batch])
            if len(vectors) != len(batch):
                raise ValueError('Embedding response length mismatch')
            self.collection.upsert(ids=[c['chunk_id'] for c in batch], documents=[c['text'] for c in batch], metadatas=[{'source': c['source'], 'section': c['section']} for c in batch], embeddings=vectors)

    def delete_by_ids(self, chunk_ids):
        if chunk_ids:
            self.collection.delete(ids=list(chunk_ids))

    def search(self, query, top_k=5):
        if top_k <= 0 or not self.collection.count():
            return []
        vector = self.client.embed([query])[0]
        data = self.collection.query(query_embeddings=[vector], n_results=min(top_k, self.collection.count()), include=['documents', 'metadatas', 'distances'])
        return [RetrievalResult(chunk_id=i, source=m['source'], section=m['section'], text=t, score=1.0-float(d)) for i, m, t, d in zip(data['ids'][0], data['metadatas'][0], data['documents'][0], data['distances'][0], strict=True)]
