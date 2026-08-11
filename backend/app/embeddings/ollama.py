import logging
import httpx
from app.embeddings.base import EmbeddingProvider

logger = logging.getLogger(__name__)


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Embedding provider using local Ollama service with batch request optimization."""

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate vector embeddings for a list of document chunk texts in batch."""
        if not texts:
            return []

        url = f"{self.base_url}/api/embed"
        payload = {"model": self.model, "input": texts}

        try:
            with httpx.Client(timeout=120.0) as client:
                response = client.post(url, json=payload)
                if response.status_code == 200:
                    data = response.json()
                    if "embeddings" in data and len(data["embeddings"]) == len(texts):
                        return data["embeddings"]
        except Exception as e:
            logger.warning(f"Batch embedding request failed ({e}), falling back to individual embeddings.")

        # Fallback to individual requests if batch fails or returns unexpected size
        embeddings = []
        for text in texts:
            embeddings.append(self.embed_query(text))
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        """Generate vector embedding for a single text string."""
        url = f"{self.base_url}/api/embed"
        payload = {"model": self.model, "input": text}

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(url, json=payload)
                if response.status_code == 200:
                    data = response.json()
                    if "embeddings" in data and len(data["embeddings"]) > 0:
                        return data["embeddings"][0]

                # Fallback to legacy endpoint if needed
                legacy_url = f"{self.base_url}/api/embeddings"
                legacy_payload = {"model": self.model, "prompt": text}
                legacy_resp = client.post(legacy_url, json=legacy_payload)
                legacy_resp.raise_for_status()
                return legacy_resp.json()["embedding"]
        except Exception as e:
            logger.error(f"Failed to generate embedding for text using model '{self.model}': {e}")
            raise RuntimeError(f"Ollama embedding failure: {e}") from e
