import pytest

from app.ingestion import EmptyDocumentError, ingest_pdf


def test_ingest_and_retrieve_correct_source(samples_dir, store):
    for pdf in samples_dir.glob("*.pdf"):
        ingest_pdf(pdf, store, chunk_size=400, chunk_overlap=80)

    hits = store.search("How many days of paid annual leave do employees get?", k=3)
    assert hits[0].source == "acme_leave_policy.pdf"
    assert any("24 days" in h.text for h in hits)

    hits = store.search("When must a lost device be reported to security?", k=3)
    assert hits[0].source == "acme_remote_work_security.pdf"


def test_reingest_replaces_instead_of_duplicating(samples_dir, store):
    pdf = samples_dir / "acme_leave_policy.pdf"
    first = ingest_pdf(pdf, store)
    ingest_pdf(pdf, store)
    assert store.list_documents() == [{"source": pdf.name, "chunks": first.chunks}]


def test_delete_document(samples_dir, store):
    pdf = samples_dir / "acme_leave_policy.pdf"
    ingest_pdf(pdf, store)
    assert store.delete_document(pdf.name) > 0
    assert store.list_documents() == []
    assert store.search("annual leave", k=3) == []


def test_pdf_without_text_is_rejected(tmp_path, store):
    from pypdf import PdfWriter

    blank = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with blank.open("wb") as f:
        writer.write(f)
    with pytest.raises(EmptyDocumentError):
        ingest_pdf(blank, store)


def test_page_numbers_are_kept(samples_dir, store):
    ingest_pdf(samples_dir / "acme_leave_policy.pdf", store, chunk_size=400, chunk_overlap=50)
    hit = store.search("How far in advance must leave requests be submitted?", k=1)[0]
    assert hit.page == 2
