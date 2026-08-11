import os
import uuid
import logging
from fastapi import APIRouter, UploadFile, File, HTTPException, status, Depends
from app.config import get_settings, Settings
from app.deps import get_rag_service
from app.models.document import Document
from app.rag.service import RAGService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    rag_service: RAGService = Depends(get_rag_service),
    settings: Settings = Depends(get_settings),
):
    """Upload PDF document, save to disk, and index in RAG service."""
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file must have a filename.")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".pdf", ".txt", ".md"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'. Supported formats: .pdf, .txt, .md",
        )

    os.makedirs(settings.upload_dir, exist_ok=True)
    doc_id = str(uuid.uuid4())
    saved_filename = f"{doc_id}_{file.filename}"
    file_path = os.path.join(settings.upload_dir, saved_filename)

    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

        with open(file_path, "wb") as f:
            f.write(content)

        document = Document(
            id=doc_id,
            filename=file.filename,
            file_type=ext,
            title=os.path.splitext(file.filename)[0],
        )

        rag_service.ingest(document, file_path)

        return {
            "document_id": document.id,
            "filename": document.filename,
            "status": "indexed",
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to process document upload: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest document: {str(e)}",
        )
