"""Multi-provider embedding client (Gemini, OpenAI, Ollama, or offline/none)."""

import os
from typing import List, Optional

import httpx
import numpy as np

from .config import (
    EMBED_DIM,
    EMBED_MODEL,
    EMBED_PROVIDER,
    EMBED_TIMEOUT_SEC,
    OLLAMA_URL,
    PROXY_URL,
)


def _normalize(vec: List[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr


class EmbeddingClient:
    """Async + sync multi-provider embedding client with graceful offline fallback."""

    def __init__(
        self,
        provider: str = EMBED_PROVIDER,
        model: str = EMBED_MODEL,
        dim: int = EMBED_DIM,
        timeout: float = EMBED_TIMEOUT_SEC,
    ):
        self.provider = (provider or "none").lower()
        self.model = model
        self.dim = dim
        self.timeout = timeout
        self._async_client: Optional[httpx.AsyncClient] = None

    def is_configured(self) -> bool:
        if self.provider == "gemini":
            return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        if self.provider == "openai":
            return bool(os.environ.get("OPENAI_API_KEY"))
        if self.provider == "ollama":
            return True
        return False

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            limits = httpx.Limits(max_keepalive_connections=6, max_connections=12)
            t_cfg = httpx.Timeout(self.timeout, connect=1.0)
            kwargs = {"timeout": t_cfg, "limits": limits, "http2": False}
            if PROXY_URL:
                kwargs["proxy"] = PROXY_URL
            self._async_client = httpx.AsyncClient(**kwargs)
        return self._async_client

    async def aclose(self) -> None:
        if self._async_client is not None:
            await self._async_client.aclose()
            self._async_client = None

    async def embed_async(
        self, text: str, task_type: str = "RETRIEVAL_QUERY", timeout: Optional[float] = None
    ) -> Optional[np.ndarray]:
        if not text or not text.strip() or not self.is_configured():
            return None
        t = timeout or self.timeout
        client = self._get_async_client()
        try:
            if self.provider == "gemini":
                api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
                model = self.model or "gemini-embedding-001"
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent?key={api_key}"
                body = {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text[:8000]}]},
                    "taskType": task_type,
                    "outputDimensionality": self.dim,
                }
                resp = await client.post(url, json=body, timeout=t)
                if resp.status_code == 200:
                    vals = resp.json().get("embedding", {}).get("values")
                    if vals:
                        return _normalize(vals)
            elif self.provider == "openai":
                api_key = os.environ.get("OPENAI_API_KEY", "")
                model = self.model or "text-embedding-3-small"
                resp = await client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": model, "input": text[:8000], "dimensions": self.dim},
                    timeout=t,
                )
                if resp.status_code == 200:
                    data = resp.json().get("data", [])
                    if data and data[0].get("embedding"):
                        return _normalize(data[0]["embedding"])
            elif self.provider == "ollama":
                model = self.model or "nomic-embed-text"
                resp = await client.post(
                    f"{OLLAMA_URL.rstrip('/')}/api/embeddings",
                    json={"model": model, "prompt": text[:8000]},
                    timeout=t,
                )
                if resp.status_code == 200:
                    vec = resp.json().get("embedding")
                    if vec:
                        return _normalize(vec)
        except Exception:
            return None
        return None

    def embed_sync(
        self, text: str, task_type: str = "RETRIEVAL_QUERY", timeout: Optional[float] = None
    ) -> Optional[np.ndarray]:
        if not text or not text.strip() or not self.is_configured():
            return None
        t = timeout or max(self.timeout, 4.0)
        kwargs = {"timeout": t, "http2": False}
        if PROXY_URL:
            kwargs["proxy"] = PROXY_URL
        try:
            with httpx.Client(**kwargs) as client:
                if self.provider == "gemini":
                    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
                    model = self.model or "gemini-embedding-001"
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent?key={api_key}"
                    body = {
                        "model": f"models/{model}",
                        "content": {"parts": [{"text": text[:8000]}]},
                        "taskType": task_type,
                        "outputDimensionality": self.dim,
                    }
                    resp = client.post(url, json=body)
                    if resp.status_code == 200:
                        vals = resp.json().get("embedding", {}).get("values")
                        if vals:
                            return _normalize(vals)
                elif self.provider == "openai":
                    api_key = os.environ.get("OPENAI_API_KEY", "")
                    model = self.model or "text-embedding-3-small"
                    resp = client.post(
                        "https://api.openai.com/v1/embeddings",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={"model": model, "input": text[:8000], "dimensions": self.dim},
                    )
                    if resp.status_code == 200:
                        data = resp.json().get("data", [])
                        if data and data[0].get("embedding"):
                            return _normalize(data[0]["embedding"])
                elif self.provider == "ollama":
                    model = self.model or "nomic-embed-text"
                    resp = client.post(
                        f"{OLLAMA_URL.rstrip('/')}/api/embeddings",
                        json={"model": model, "prompt": text[:8000]},
                    )
                    if resp.status_code == 200:
                        vec = resp.json().get("embedding")
                        if vec:
                            return _normalize(vec)
        except Exception:
            return None
        return None
