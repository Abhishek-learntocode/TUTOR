import logging
import httpx
from app.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class OllamaLLMProvider(LLMProvider):
    """LLM provider using local Ollama text generation endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.1,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature

    def generate(
        self,
        prompt: str,
    ) -> str:
        """Generate response string from Ollama for specified prompt."""
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
            },
        }

        try:
            with httpx.Client(timeout=120.0) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                return data.get("response", "").strip()
        except Exception as e:
            logger.error(f"Error generating LLM response using model '{self.model}': {e}")
            raise RuntimeError(f"Ollama generation failure: {e}") from e
