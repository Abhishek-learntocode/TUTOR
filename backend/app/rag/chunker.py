import uuid
from app.models.chunk import Chunk
from app.models.document import Document


class Chunker:
    """Convert extracted pages into retrieval-friendly chunks preserving page metadata."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and less than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(
        self,
        document: Document,
        pages: list[tuple[int, str]],
    ) -> list[Chunk]:
        """Split page texts into list of Chunk models with metadata preserved."""
        chunks: list[Chunk] = []
        global_chunk_index = 0

        for page_number, page_text in pages:
            text = page_text.strip()
            if not text:
                continue

            if len(text) <= self.chunk_size:
                chunk_id = f"{document.id}_{global_chunk_index}"
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        document_id=document.id,
                        content=text,
                        page_number=page_number,
                        chunk_index=global_chunk_index,
                    )
                )
                global_chunk_index += 1
            else:
                step = self.chunk_size - self.chunk_overlap
                start = 0
                while start < len(text):
                    end = start + self.chunk_size
                    chunk_text = text[start:end].strip()

                    if chunk_text:
                        chunk_id = f"{document.id}_{global_chunk_index}"
                        chunks.append(
                            Chunk(
                                id=chunk_id,
                                document_id=document.id,
                                content=chunk_text,
                                page_number=page_number,
                                chunk_index=global_chunk_index,
                            )
                        )
                        global_chunk_index += 1

                    start += step

        return chunks
