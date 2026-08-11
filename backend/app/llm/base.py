from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Abstract model-independent interface for text generation."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
    ) -> str:
        """Generate response text for given prompt string."""
        pass
