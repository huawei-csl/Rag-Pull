"""
OpenRouter API embedding wrapper.
Standalone module — no imports from utils.py, config.py, or opt.py.

Provides OpenRouterEmbeddingModel that mimics SentenceTransformer.encode()
so it can be used as a drop-in via monkey-patching in opt_api.py.

Usage:
    from openrouter_embeddings import OpenRouterEmbeddingModel
    model = OpenRouterEmbeddingModel("openai/text-embedding-3-small")
    embeddings = model.encode(["hello", "world"])  # returns np.ndarray
"""
import os
import time
import threading
import requests
import numpy as np
from dataclasses import dataclass

# Model dimension registry for API models
API_MODEL_DIMS = {
    # Tier 1: Premium / Code-specialized
    "mistralai/codestral-embed-2505": 1536,
    "google/gemini-embedding-001": 3072,
    "openai/text-embedding-3-large": 3072,
    "openai/text-embedding-ada-002": 1536,
    "mistralai/mistral-embed-2312": 1024,
    # Tier 2: High-value
    "openai/text-embedding-3-small": 1536,
    "qwen/qwen3-embedding-4b": 2560,
    "perplexity/pplx-embed-v1-4b": 2560,
    # Tier 3: Budget
    "qwen/qwen3-embedding-8b": 4096,
    "baai/bge-m3": 1024,
    "baai/bge-large-en-v1.5": 1024,
    "nvidia/llama-nemotron-embed-vl-1b-v2:free": 2048,
}

# Short names for CLI convenience
API_MODEL_SHORTCUTS = {
    "codestral-embed": "mistralai/codestral-embed-2505",
    "gemini-embed": "google/gemini-embedding-001",
    "oai-large": "openai/text-embedding-3-large",
    "oai-ada": "openai/text-embedding-ada-002",
    "mistral-embed": "mistralai/mistral-embed-2312",
    "oai-small": "openai/text-embedding-3-small",
    "qwen3-4b": "qwen/qwen3-embedding-4b",
    "pplx-4b": "perplexity/pplx-embed-v1-4b",
    "qwen3-8b": "qwen/qwen3-embedding-8b",
    "bge-m3": "baai/bge-m3",
    "bge-large": "baai/bge-large-en-v1.5",
    "nemotron-free": "nvidia/llama-nemotron-embed-vl-1b-v2:free",
}


@dataclass
class FakeModelCardData:
    """Mimics SentenceTransformer's model_card_data.base_model attribute."""
    base_model: str


class OpenRouterEmbeddingModel:
    """API-based embedding model with SentenceTransformer-compatible interface.

    Usage:
        model = OpenRouterEmbeddingModel("oai-small")  # or full name
        embeddings = model.encode(["hello", "world"])   # returns np.ndarray
    """

    def __init__(self, model_name: str, api_key: str = None, endpoint: str = None):
        # Resolve shortcut names
        if model_name in API_MODEL_SHORTCUTS:
            model_name = API_MODEL_SHORTCUTS[model_name]

        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPEN_AI_API")
        self.endpoint = (endpoint or os.environ.get(
            "API_ENDPOINT", "https://openrouter.ai/api/v1/")).rstrip("/")

        # Mimic SentenceTransformer attributes for get_embs() compatibility
        self.model_card_data = FakeModelCardData(base_model=model_name)

        # Stats tracking
        self._request_count = 0
        self._total_tokens = 0
        self._total_cost = 0.0
        self._stats_lock = threading.Lock()

        if not self.api_key:
            raise ValueError(
                "No API key. Set OPEN_AI_API in .env or pass api_key=")

        if model_name not in API_MODEL_DIMS:
            raise ValueError(
                f"Unknown API model: {model_name}. "
                f"Available: {list(API_MODEL_DIMS.keys())}")

    @property
    def embedding_dim(self):
        return API_MODEL_DIMS[self.model_name]

    def encode(self, sentences, max_length=2048, **kwargs):
        """SentenceTransformer-compatible encode method.

        Args:
            sentences: string or list of strings
            max_length: ignored (API handles truncation)

        Returns:
            np.ndarray of shape (n_sentences, embedding_dim)
        """
        if isinstance(sentences, str):
            sentences = [sentences]

        # Replace empty strings with a single space (API rejects empty input)
        sentences = [s if s.strip() else " " for s in sentences]

        url = f"{self.endpoint}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "input": sentences,
            "encoding_format": "float",
        }

        for attempt in range(5):
            try:
                resp = requests.post(
                    url, headers=headers, json=payload, timeout=60)

                if resp.status_code == 429:
                    wait = min(2 ** attempt, 30)
                    print(f"[API] Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                data = resp.json()

                # OpenRouter returns 200 with error body on some failures
                # These are often transient (provider unavailable) — retry them
                if "error" in data:
                    err = data['error']
                    msg = err.get('message', str(err)) if isinstance(err, dict) else str(err)
                    code = err.get('code', 'unknown') if isinstance(err, dict) else 'unknown'
                    if attempt == 4:
                        raise RuntimeError(f"API error after 5 retries (HTTP {resp.status_code}, code={code}): {msg}")
                    wait = min(2 ** attempt, 30)
                    print(f"[API] Provider error (HTTP {resp.status_code}, code={code}): {msg}, retrying in {wait}s...")
                    time.sleep(wait)
                    continue

                embeddings = [d["embedding"] for d in data["data"]]
                usage = data.get("usage", {})
                with self._stats_lock:
                    self._request_count += 1
                    self._total_tokens += usage.get("total_tokens", 0)
                    self._total_cost += usage.get("cost", 0.0)

                return np.array(embeddings, dtype=np.float32)

            except requests.exceptions.RequestException as e:
                if attempt == 4:
                    raise RuntimeError(
                        f"API call failed after 5 retries: {e}")
                wait = min(2 ** attempt, 30)
                print(f"[API] Error: {e}, retrying in {wait}s...")
                time.sleep(wait)

    @property
    def stats(self):
        return {
            "requests": self._request_count,
            "tokens": self._total_tokens,
            "cost_usd": self._total_cost,
            "model": self.model_name,
        }

    def __repr__(self):
        return (f"OpenRouterEmbeddingModel({self.model_name}, "
                f"dim={self.embedding_dim})")
