import hashlib
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docx import Document as DocxDocument
from langchain_core.documents import Document

from rag_assistant.ingestion import (
    FilePayload,
    chunk_documents,
    load_file_payloads,
    load_file_payloads_from_paths,
)


def test_loads_text_and_preserves_source_metadata():
    result = load_file_payloads(
        [
            FilePayload(
                name="notes.md",
                data="# Notes\n\nCafé uses citations.".encode("utf-8"),
            )
        ]
    )

    assert result.files_processed == 1
    assert result.pages_processed == 1
    assert not result.errors
    assert result.documents[0].metadata["source"] == "notes.md"
    assert result.documents[0].metadata["file_type"] == "md"
    assert result.documents[0].page_content == "# Notes\n\nCafé uses citations."


def test_text_extraction_preserves_utf8_bom_behavior():
    result = load_file_payloads(
        [FilePayload(name="bom.txt", data=b"\xef\xbb\xbfUTF-8 text with a BOM.")]
    )

    assert not result.errors
    assert result.documents[0].page_content == "UTF-8 text with a BOM."


def test_text_source_identity_and_chunk_ids_are_stable_across_line_endings():
    lf_payload = FilePayload(
        name="notes.md",
        data=b"# Title\n\nOne line.\n",
    )
    crlf_payload = FilePayload(
        name="notes.md",
        data=lf_payload.data.replace(b"\n", b"\r\n"),
    )
    changed_payload = FilePayload(
        name="notes.md",
        data=lf_payload.data.replace(b"One line.", b"Changed line."),
    )

    lf_result = load_file_payloads([lf_payload])
    crlf_result = load_file_payloads([crlf_payload])
    changed_result = load_file_payloads([changed_payload])
    lf_chunks = chunk_documents(lf_result.documents)
    crlf_chunks = chunk_documents(crlf_result.documents)
    changed_chunks = chunk_documents(changed_result.documents)

    assert lf_result.documents[0].page_content == "# Title\n\nOne line."
    assert crlf_result.documents[0].page_content == lf_result.documents[0].page_content
    assert (
        lf_result.documents[0].metadata["content_hash"]
        == crlf_result.documents[0].metadata["content_hash"]
        == hashlib.sha256(lf_payload.data).hexdigest()
    )
    assert lf_chunks[0].metadata["chunk_id"] == crlf_chunks[0].metadata["chunk_id"]
    assert lf_chunks[0].metadata["chunk_id"] != changed_chunks[0].metadata["chunk_id"]
    assert (
        lf_result.documents[0].metadata["content_hash"]
        != changed_result.documents[0].metadata["content_hash"]
    )


def test_text_duplicate_detection_normalizes_line_endings():
    lf = b"Same text.\n"
    crlf = lf.replace(b"\n", b"\r\n")

    result = load_file_payloads(
        [
            FilePayload(name="first.txt", data=lf),
            FilePayload(name="copy.txt", data=crlf),
        ]
    )

    assert result.files_processed == 1
    assert len(result.documents) == 1
    assert len(result.errors) == 1
    assert "duplicate" in result.errors[0]


def test_malformed_utf8_is_reported_without_blocking_valid_files():
    result = load_file_payloads(
        [
            FilePayload(name="malformed.txt", data=b"Before\xffAfter"),
            FilePayload(
                name="valid.md",
                data="Valid UTF-8: café".encode("utf-8"),
            ),
        ]
    )

    assert result.files_processed == 1
    assert [document.metadata["source"] for document in result.documents] == ["valid.md"]
    assert result.documents[0].page_content == "Valid UTF-8: café"
    assert len(result.errors) == 1
    assert result.errors[0].startswith("malformed.txt:")


def test_rejects_unsupported_and_duplicate_files():
    result = load_file_payloads(
        [
            FilePayload(name="image.png", data=b"not-an-image"),
            FilePayload(name="notes.txt", data=b"same content"),
            FilePayload(name="copy.txt", data=b"same content"),
        ]
    )

    assert result.files_processed == 1
    assert len(result.errors) == 2
    assert any("unsupported" in error for error in result.errors)
    assert any("duplicate" in error for error in result.errors)


def test_rejects_file_exceeding_configured_size_limit():
    result = load_file_payloads(
        [FilePayload(name="large.txt", data=b"x" * (1024 * 1024 + 1))],
        max_file_size_mb=1,
    )

    assert result.files_processed == 0
    assert not result.documents
    assert result.errors == ["large.txt: exceeds the 1 MB file-size limit."]


def test_chunking_adds_stable_metadata():
    source = Document(
        page_content="A" * 900,
        metadata={"source": "long.txt", "page": 2},
    )

    chunks = chunk_documents([source], chunk_size=300, chunk_overlap=50, max_chunks=10)

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "long.txt" for chunk in chunks)
    assert all(chunk.metadata["page"] == 2 for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all("chunk_id" in chunk.metadata for chunk in chunks)


def test_loads_files_from_paths(tmp_path: Path):
    path = tmp_path / "sample.txt"
    path.write_text("A small knowledge base.", encoding="utf-8")

    result = load_file_payloads_from_paths([path])

    assert result.files_processed == 1
    assert result.documents[0].page_content == "A small knowledge base."


def test_docx_preserves_interleaved_paragraph_and_table_order():
    doc = DocxDocument()
    doc.add_paragraph("Paragraph A")

    table_a = doc.add_table(rows=1, cols=2)
    table_a.cell(0, 0).text = "A1"
    table_a.cell(0, 1).text = "A2"

    doc.add_paragraph("Paragraph B")

    table_b = doc.add_table(rows=2, cols=2)
    table_b.cell(0, 0).text = "B1"
    table_b.cell(0, 1).text = "B2"
    table_b.cell(1, 0).text = "B3"
    table_b.cell(1, 1).text = "B4"

    doc.add_paragraph("Paragraph C")

    buffer = io.BytesIO()
    doc.save(buffer)
    result = load_file_payloads(
        [FilePayload(name="ordered.docx", data=buffer.getvalue())]
    )

    assert result.files_processed == 1
    assert not result.errors
    assert result.documents[0].page_content == (
        "Paragraph A\n"
        "A1 | A2\n"
        "Paragraph B\n"
        "B1 | B2\n"
        "B3 | B4\n"
        "Paragraph C"
    )
    assert result.documents[0].metadata["source"] == "ordered.docx"
    assert result.documents[0].metadata["file_type"] == "docx"
    assert result.documents[0].metadata["page"] == 1
    assert result.documents[0].metadata["page_count"] == 1
    assert result.documents[0].metadata["content_hash"] == hashlib.sha256(
        buffer.getvalue()
    ).hexdigest()


def test_docx_preserves_multiple_empty_paragraph_blocks_and_tables():
    doc = DocxDocument()
    doc.add_paragraph("First")
    doc.add_paragraph("")

    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Left"
    table.cell(0, 1).text = "Right"

    doc.add_paragraph("")
    doc.add_paragraph("Middle")
    doc.add_paragraph("Last")

    second_table = doc.add_table(rows=1, cols=1)
    second_table.cell(0, 0).text = "Only"

    buffer = io.BytesIO()
    doc.save(buffer)
    result = load_file_payloads(
        [FilePayload(name="blocks.docx", data=buffer.getvalue())]
    )

    assert result.files_processed == 1
    assert not result.errors
    assert result.documents[0].page_content == (
        "First\n\n"
        "Left | Right\n\n"
        "Middle\n"
        "Last\n"
        "Only"
    )


def test_same_filename_documents_get_distinct_full_hash_chunk_ids():
    result = load_file_payloads(
        [
            FilePayload(name="report.txt", data=b"First report content."),
            FilePayload(name="report.txt", data=b"Second report content."),
        ]
    )

    chunks = chunk_documents(result.documents, chunk_size=256, chunk_overlap=0, max_chunks=10)

    assert len(chunks) == 2
    assert chunks[0].metadata["chunk_id"] != chunks[1].metadata["chunk_id"]
    assert len(chunks[0].metadata["content_hash"]) == 64
    assert len(chunks[1].metadata["content_hash"]) == 64
    assert chunks[0].metadata["chunk_id"].startswith(
        chunks[0].metadata["content_hash"] + ":"
    )
    assert chunks[1].metadata["chunk_id"].startswith(
        chunks[1].metadata["content_hash"] + ":"
    )


def test_reingestion_has_stable_chunk_ids():
    payload = FilePayload(name="stable.md", data=b"# Stable\n\nRe-ingestion is deterministic.")

    first = load_file_payloads([payload])
    second = load_file_payloads([payload])
    first_chunks = chunk_documents(first.documents, chunk_size=256, chunk_overlap=30)
    second_chunks = chunk_documents(second.documents, chunk_size=256, chunk_overlap=30)

    assert [chunk.metadata["chunk_id"] for chunk in first_chunks] == [
        chunk.metadata["chunk_id"] for chunk in second_chunks
    ]
    assert first.documents[0].metadata["content_hash"] == hashlib.sha256(payload.data).hexdigest()


def test_multipage_pdf_extracts_every_valid_page():
    pages = [
        SimpleNamespace(extract_text=lambda: "Page one text."),
        SimpleNamespace(extract_text=lambda: "Page two text."),
        SimpleNamespace(extract_text=lambda: "Page three text."),
    ]
    reader = SimpleNamespace(is_encrypted=False, pages=pages)

    payload = FilePayload(name="multipage.pdf", data=b"mock-pdf")
    with patch("pypdf.PdfReader", return_value=reader):
        result = load_file_payloads(
            [payload]
        )

    assert result.files_processed == 1
    assert result.pages_processed == 3
    assert not result.errors
    assert [document.page_content for document in result.documents] == [
        "Page one text.",
        "Page two text.",
        "Page three text.",
    ]
    assert [document.metadata["page"] for document in result.documents] == [1, 2, 3]
    assert all(document.metadata["page_count"] == 3 for document in result.documents)
    assert all(
        document.metadata["content_hash"] == hashlib.sha256(payload.data).hexdigest()
        for document in result.documents
    )


def test_pdf_one_page_failure_preserves_and_continues_with_surrounding_pages():
    def failing_page():
        raise RuntimeError("mocked page extraction failure")

    pages = [
        SimpleNamespace(extract_text=lambda: "Before failure."),
        SimpleNamespace(extract_text=failing_page),
        SimpleNamespace(extract_text=lambda: "After failure."),
    ]
    reader = SimpleNamespace(is_encrypted=False, pages=pages)

    with patch("pypdf.PdfReader", return_value=reader):
        result = load_file_payloads(
            [FilePayload(name="partly-readable.pdf", data=b"mock-pdf")]
        )

    assert result.files_processed == 1
    assert result.pages_processed == 2
    assert [document.metadata["page"] for document in result.documents] == [1, 3]
    assert [document.page_content for document in result.documents] == [
        "Before failure.",
        "After failure.",
    ]
    assert result.errors == [
        "partly-readable.pdf: page 2: RuntimeError: mocked page extraction failure"
    ]


def test_pdf_all_pages_failing_reports_page_errors():
    def first_failure():
        raise RuntimeError("first failure")

    def second_failure():
        raise ValueError("second failure")

    pages = [
        SimpleNamespace(extract_text=first_failure),
        SimpleNamespace(extract_text=second_failure),
    ]
    reader = SimpleNamespace(is_encrypted=False, pages=pages)

    with patch("pypdf.PdfReader", return_value=reader):
        result = load_file_payloads(
            [FilePayload(name="failed.pdf", data=b"mock-pdf")]
        )

    assert result.files_processed == 0
    assert result.pages_processed == 0
    assert not result.documents
    assert result.errors == [
        "failed.pdf: page 1: RuntimeError: first failure",
        "failed.pdf: page 2: ValueError: second failure",
    ]


def test_malformed_pdf_handling_remains_correct():
    result = load_file_payloads(
        [FilePayload(name="broken.pdf", data=b"not a pdf")]
    )

    assert result.files_processed == 0
    assert result.pages_processed == 0
    assert not result.documents
    assert len(result.errors) == 1
    assert "broken.pdf:" in result.errors[0]
