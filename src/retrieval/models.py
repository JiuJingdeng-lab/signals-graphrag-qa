from pydantic import BaseModel


class RetrievalResult(BaseModel):
    chunk_id: str
    source: str
    section: str
    score: float
    text: str
