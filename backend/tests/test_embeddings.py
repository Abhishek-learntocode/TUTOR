from unittest.mock import MagicMock, patch
from app.embeddings.ollama import OllamaEmbeddingProvider


def test_ollama_embedding_provider_mock():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"embeddings": [[0.1, 0.2, 0.3]]}

    with patch("httpx.Client.post", return_value=mock_resp):
        provider = OllamaEmbeddingProvider(base_url="http://localhost:11434", model="nomic-embed-text")
        embedding = provider.embed_query("Test input string")

        assert len(embedding) == 3
        assert embedding == [0.1, 0.2, 0.3]
