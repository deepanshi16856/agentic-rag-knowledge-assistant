"""FastAPI application: upload PDFs, list/delete documents, ask questions."""

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile

from app.ingestion import EmptyDocumentError, ingest_pdf
from app.schemas import DocumentInfo, IngestResponse, QueryRequest, QueryResponse
from app.services import Services, build_services

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def create_app(services: Services | None = None) -> FastAPI:
    """App factory. Services are built lazily so /health works without an API key."""
    app = FastAPI(
        title="Agentic RAG Knowledge Assistant",
        description="Upload PDFs and ask questions. Answers are grounded in retrieved chunks with source references.",
        version="1.0.0",
    )
    app.state.services = services

    def get_services(request: Request) -> Services:
        if request.app.state.services is None:
            try:
                request.app.state.services = build_services()
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return request.app.state.services

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/documents", response_model=IngestResponse, status_code=201)
    def upload_document(request: Request, file: UploadFile) -> IngestResponse:
        svc = get_services(request)
        name = Path(file.filename or "").name  # strips any path components
        if not name.lower().endswith(".pdf"):
            raise HTTPException(status_code=415, detail="Only PDF files are supported.")

        data = file.file.read()
        if len(data) > svc.settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"File exceeds {svc.settings.max_upload_mb} MB limit.")
        if not data.startswith(b"%PDF"):
            raise HTTPException(status_code=415, detail="File content is not a valid PDF.")

        svc.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        path = svc.settings.upload_dir / name
        path.write_bytes(data)
        try:
            result = ingest_pdf(path, svc.store, svc.settings.chunk_size, svc.settings.chunk_overlap)
        except EmptyDocumentError as exc:
            path.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            path.unlink(missing_ok=True)
            logger.exception("Ingestion failed for %s", name)
            raise HTTPException(status_code=500, detail="Could not process this PDF.") from exc
        return IngestResponse(source=result.source, pages=result.pages, chunks=result.chunks)

    @app.get("/documents", response_model=list[DocumentInfo])
    def list_documents(request: Request) -> list[dict]:
        return get_services(request).store.list_documents()

    @app.delete("/documents/{source}")
    def delete_document(source: str, request: Request) -> dict:
        svc = get_services(request)
        removed = svc.store.delete_document(source)
        if removed == 0:
            raise HTTPException(status_code=404, detail="Document not found.")
        (svc.settings.upload_dir / Path(source).name).unlink(missing_ok=True)
        return {"deleted": source, "chunks_removed": removed}

    @app.post("/query", response_model=QueryResponse)
    def query(body: QueryRequest, request: Request) -> dict:
        svc = get_services(request)
        try:
            return svc.agent.ask(body.question, top_k=body.top_k)
        except Exception as exc:
            logger.exception("Query failed")
            raise HTTPException(status_code=502, detail="The language model request failed. Try again.") from exc

    return app


app = create_app()
