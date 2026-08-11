from app.models.chunk import RetrievedChunk


class PromptBuilder:
    """Construct grounded RAG prompts from retrieved context and user questions."""

    SYSTEM_INSTRUCTIONS = (
        "You are an educational assistant.\n"
        "Answer the user's question using the provided study material.\n"
        "Use only information supported by the provided context.\n"
        "If the context does not contain enough information, say that the uploaded material does not contain enough information to answer confidently.\n"
        "Do not invent facts."
    )

    def build_rag_prompt(
        self,
        question: str,
        context: list[RetrievedChunk],
    ) -> str:
        """Format retrieved context chunks and user question into final grounded prompt."""
        if not context:
            context_str = "No relevant context found in uploaded study material."
        else:
            formatted_blocks = []
            for item in context:
                chunk = item.chunk
                page_str = f"Page {chunk.page_number}" if chunk.page_number else "Page N/A"
                block = f"[Chunk ID: {chunk.id} | Document: {chunk.document_id} | {page_str}]\n{chunk.content}"
                formatted_blocks.append(block)
            context_str = "\n\n".join(formatted_blocks)

        prompt = (
            f"{self.SYSTEM_INSTRUCTIONS}\n\n"
            f"Context:\n{context_str}\n\n"
            f"Question:\n{question}\n\n"
            f"Answer:"
        )

        return prompt
