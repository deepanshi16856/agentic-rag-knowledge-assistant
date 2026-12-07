# Agentic RAG Knowledge Assistant

[![CI](https://github.com/deepanshi16856/agentic-rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/deepanshi16856/agentic-rag-knowledge-assistant/actions/workflows/ci.yml)

A document question-answering assistant. Upload PDFs, ask questions, and get answers that come **only from your documents**, with file and page references. A LangGraph agent decides whether to search the documents, list them, or answer directly. Served through a FastAPI backend with a Streamlit interface.

**Stack:** Python, LangGraph, ChromaDB, Gemini (LLM + embeddings), FastAPI, Pydantic, Streamlit, Docker, GitHub Actions.

## How it works

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI]
    UI -->|HTTP| API[FastAPI]
    API -->|/documents| ING[Ingestion: PDF -> pages -> chunks -> embeddings]
    ING --> DB[(ChromaDB)]
    API -->|/query| AG[LangGraph agent]
    AG --> R{Route}
    R -->|search_documents| S[Top-K similarity search] --> G[Grounded generation]
    R -->|list_documents| L[List documents]
    R -->|direct_answer| D[Short reply, no retrieval]
    S <--> DB
    G --> OUT[Answer + sources + trace]
```

**Ingestion.** Text is extracted per page (pypdf), split into overlapping chunks (configurable chunk size and overlap, breaking at paragraph/sentence boundaries), embedded with Gemini, and stored in ChromaDB with `source` and `page` metadata. Re-uploading a file replaces its old chunks.

**Agent (LangGraph).**
1. `route`: the LLM picks one tool (`search_documents`, `list_documents`, `direct_answer`) and rewrites the question into a standalone search query. Invalid output or an API error falls back to document search.
2. `search_documents`: Top-K cosine similarity search. Chunks beyond a distance threshold are dropped.
3. `generate`: Gemini answers using only the retrieved context and cites `[file, p.N]`. If nothing relevant was retrieved, it refuses with a fixed message instead of guessing.

**Guardrails and observability.**
- Answers are grounded in retrieved context, with source references returned on every answer.
- Relevance threshold: no relevant chunks means no LLM-generated answer.
- Retrieved text is treated as untrusted data; the prompt tells the model not to follow instructions inside documents.
- Upload validation: PDF extension and magic bytes, size limit, sanitised filenames.
- Every response includes a per-node trace (route, detail, latency in ms), and the same data is logged.

## Quick start

```bash
git clone https://github.com/deepanshi16856/agentic-rag-knowledge-assistant.git
cd agentic-rag-knowledge-assistant
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # then put your GEMINI_API_KEY in .env

uvicorn app.api:app --reload                            # terminal 1 -> http://localhost:8000/docs
streamlit run ui/streamlit_app.py                       # terminal 2 -> http://localhost:8501
```

Or with Docker: `docker compose up --build` (API on :8000, UI on :8501).

Try it with the sample PDFs in `data/samples/` (fictional company policies).

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/documents` | Upload and ingest a PDF (multipart `file`) |
| GET | `/documents` | List ingested documents with chunk counts |
| DELETE | `/documents/{source}` | Remove a document and its chunks |
| POST | `/query` | `{"question": "...", "top_k": 4}` returns `answer`, `route`, `sources`, `trace` |

```bash
curl -F "file=@data/samples/acme_leave_policy.pdf" localhost:8000/documents
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
     -d '{"question": "How many days of annual leave do employees get?"}'
```

## Retrieval evaluation

`eval/evaluate.py` measures **Hit@K** (does a Top-K chunk come from the correct source and contain the expected phrase?) and **MRR** for different chunk sizes, overlaps and K values, using `eval/testset.json`.

```bash
python -m eval.evaluate --docs data/samples --testset eval/testset.json \
    --chunk-sizes 300 600 1000 --overlaps 0 100 200 --ks 1 3 5
```

Results are written to `eval/results.csv`. To evaluate on your own documents, put PDFs in a folder and write a test set in the same JSON format.

### Results

> Fill this in after running the command above with your API key.

| Chunk size | Overlap | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| _run_ | _the_ | _eval_ | | | |

## Tests and CI

```bash
pip install -r requirements-dev.txt
python scripts/make_sample_pdfs.py   # only if data/samples is empty
pytest
ruff check .
```

Tests run fully offline using a deterministic fake embedder and a scripted LLM, covering chunking, ingestion, retrieval, agent routing and fallbacks, the refusal path, and the API (including upload validation). GitHub Actions runs lint, tests and a Docker build on every push.

## Project structure

```
app/            config, chunking, ingestion, vector store, Gemini wrappers, LangGraph agent, FastAPI API
ui/             Streamlit interface
eval/           retrieval evaluation script and test set
tests/          pytest suite (offline)
scripts/        sample PDF generator
data/samples/   fictional sample documents
```

## Limitations

- Text-based PDFs only. Scanned PDFs need OCR first and are rejected with a clear error.
- Chunking is character-based and runs per page, so a passage that spans two pages is split at the page boundary.
- No authentication or per-user document isolation; it is a single-tenant demo service.
- The relevance threshold (`MAX_DISTANCE`) should be tuned for your documents.

## License

MIT
