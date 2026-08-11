from pathlib import Path
from app.models.document import Document
from app.rag.chunker import Chunker
from app.rag.loader import DocumentLoader

PDF_PATH = Path(__file__).parent / "fixtures" / "attention_is_all_you_need.pdf"


def test_load_attention_paper():
    """Verify DocumentLoader opens real PDF, extracts pages with preserved 1-indexed page numbers."""
    assert PDF_PATH.exists(), f"PDF fixture missing at {PDF_PATH}"

    loader = DocumentLoader()
    pages = loader.load_pages(str(PDF_PATH))

    assert pages, "Extracted pages list should not be empty"
    assert len(pages) > 1, f"Expected multiple pages, got {len(pages)}"

    page_number, text = pages[0]

    assert page_number == 1
    assert text.strip(), "First page text should not be empty"
    assert "Attention Is All You Need" in text or "Transformer" in text


def test_chunk_attention_paper():
    """Verify Chunker generates chunks with preserved document and page metadata."""
    loader = DocumentLoader()
    pages = loader.load_pages(str(PDF_PATH))

    doc = Document(
        id="doc_attention_pdf",
        filename="attention_is_all_you_need.pdf",
        file_type=".pdf",
        title="Attention Is All You Need",
    )

    chunker = Chunker(chunk_size=500, chunk_overlap=50)
    chunks = chunker.chunk(doc, pages)

    assert chunks, "Chunks list should not be empty"
    for i, chunk in enumerate(chunks):
        assert chunk.document_id == "doc_attention_pdf"
        assert chunk.page_number is not None and chunk.page_number >= 1
        assert chunk.chunk_index == i
        assert chunk.content.strip()
