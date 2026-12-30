"""SiliconFlow (OpenAI-compatible) client with retry and SHA-256 disk cache."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


def make_cache_key(namespace: str, payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 key so identical requests never burn API credits twice."""
    serialized = json.dumps(
        {"ns": namespace, "payload": payload},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class SiliconFlowClient:
    """Thin wrapper for chat, embedding, and rerank endpoints with local JSON caching."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.siliconflow_api_key:
            raise ValueError(
                "SILICONFLOW_API_KEY is empty. Copy .env.example to .env and fill in your key."
            )

        self._openai = OpenAI(
            api_key=self.settings.siliconflow_api_key,
            base_url=self.settings.siliconflow_base_url,
        )
        chat_api_key = self.settings.llm_api_key or self.settings.siliconflow_api_key
        chat_base_url = self.settings.llm_base_url or self.settings.siliconflow_base_url
        self._chat_openai = OpenAI(
            api_key=chat_api_key,
            base_url=chat_base_url,
        )
        self._cache_dir = Path(self.settings.cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, namespace: str, key: str) -> Path:
        ns_dir = self._cache_dir / namespace
        ns_dir.mkdir(parents=True, exist_ok=True)
        return ns_dir / f"{key}.json"

    def _read_cache(self, namespace: str, key: str) -> Any | None:
        if not self.settings.enable_api_cache:
            return None
        path = self._cache_path(namespace, key)
        if path.exists():
            logger.debug("Cache hit: %s/%s", namespace, key[:10])
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def _write_cache(self, namespace: str, key: str, value: Any) -> None:
        if not self.settings.enable_api_cache:
            return
        path = self._cache_path(namespace, key)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        chosen_model = model or self.settings.llm_model
        key = make_cache_key(
            "chat",
            {
                "model": chosen_model,
                "messages": messages,
                "temperature": temperature,
                "json_mode": json_mode,
            },
        )
        cached = self._read_cache("chat", key)
        if cached is not None:
            return cached["content"]

        kwargs: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._chat_openai.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        self._write_cache("chat", key, {"content": content})
        return content

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        chosen_model = model or self.settings.embedding_model

        # Cache per-text so incremental updates only embed genuinely new/changed chunks.
        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        missing_keys: list[str] = []

        for idx, text in enumerate(texts):
            key = make_cache_key("embed", {"model": chosen_model, "text": text})
            cached = self._read_cache("embed", key)
            if cached is not None:
                results[idx] = cached["vector"]
            else:
                missing_indices.append(idx)
                missing_texts.append(text)
                missing_keys.append(key)

        if missing_texts:
            logger.info("Embedding %d new text(s) via %s", len(missing_texts), chosen_model)
            resp = self._openai.embeddings.create(model=chosen_model, input=missing_texts)
            for idx, key, item in zip(missing_indices, missing_keys, resp.data, strict=True):
                results[idx] = item.embedding
                self._write_cache("embed", key, {"vector": item.embedding})

        return [vec for vec in results if vec is not None]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int = 5,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        if not documents:
            return []
        chosen_model = model or self.settings.rerank_model
        url = f"{self.settings.siliconflow_base_url.rstrip('/')}/rerank"
        payload = {
            "model": chosen_model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.siliconflow_api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            return resp.json().get("results", [])
