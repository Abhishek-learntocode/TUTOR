from app.models.document import Document
from app.rag.chunker import Chunker


def test_chunker_basic():
    doc = Document(id="doc_1", filename="test.pdf", file_type=".pdf")
    pages = [
        (1, "Page 1 content about Newton's laws of motion. First law of inertia."),
        (2, "Page 2 content about Newton's second law F = ma and momentum."),
    ]

    chunker = Chunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk(doc, pages)

    assert len(chunks) > 0
    assert chunks[0].document_id == "doc_1"
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert "Newton" in chunks[0].content


def test_chunker_overlap_and_metadata():
    doc = Document(id="doc_2", filename="sample.txt", file_type=".txt")
    long_text = "Word " * 200  # ~1000 chars
    pages = [(1, long_text)]

    chunker = Chunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk(doc, pages)

    assert len(chunks) >= 3
    for i, chunk in enumerate(chunks):
        assert chunk.document_id == "doc_2"
        assert chunk.page_number == 1
        assert chunk.chunk_index == i
