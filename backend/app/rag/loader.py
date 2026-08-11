import logging
import os
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Extract text and page metadata from documents (PDF / TXT)."""

    def load_pages(self, file_path: str) -> list[tuple[int, str]]:
        """Extract text content per page from the document.

        Returns a list of tuples containing (1-indexed page_number, page_text).
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            return self._load_pdf_pages(file_path)
        elif ext in [".txt", ".md"]:
            return self._load_text_file(file_path)
        else:
            raise ValueError(f"Unsupported file format '{ext}'. Only PDF, TXT, and MD are supported.")

    def load(self, file_path: str) -> str:
        """Extract all text from document as a single string."""
        pages = self.load_pages(file_path)
        return "\n\n".join([page_text for _, page_text in pages])

    def _load_pdf_pages(self, file_path: str) -> list[tuple[int, str]]:
        """Extract pages from PDF using PyMuPDF."""
        pages: list[tuple[int, str]] = []
        try:
            doc = fitz.open(file_path)
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                text = page.get_text("text").strip()
                # 1-indexed page number
                pages.append((page_idx + 1, text))
            doc.close()
            logger.info(f"Loaded {len(pages)} pages from PDF '{file_path}'")
            return pages
        except Exception as e:
            logger.error(f"Failed to extract pages from PDF '{file_path}': {e}")
            raise RuntimeError(f"PDF extraction failure: {e}") from e

    def _load_text_file(self, file_path: str) -> list[tuple[int, str]]:
        """Extract single page representation from plain text file."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
            return [(1, content)]
        except Exception as e:
            logger.error(f"Failed to read text file '{file_path}': {e}")
            raise RuntimeError(f"Text file read failure: {e}") from e
