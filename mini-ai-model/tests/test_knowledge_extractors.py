"""Extraction, cleaning, chunking, embedding and failure handling tests."""

from __future__ import annotations

import io
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from mie.core.exceptions import (
    DocumentCorruptedError,
    DocumentEmptyError,
    DocumentTooLargeError,
    EmbeddingError,
    UnsupportedDocumentFormatError,
)
from mie.knowledge import (
    HashingEmbedder,
    LlamaCppEmbedder,
    LocalDocumentFileStore,
    SQLiteKnowledgeStore,
    build_embedder,
    extract_document,
    supported_formats,
)
from mie.knowledge.chunking import chunk_document
from mie.knowledge.cleaning import clean_markdown_text, clean_text
from mie.knowledge.schemas import ExtractedDocument, ExtractedSegment
from tests.knowledge_fixtures import SAMPLE_FILES, SAMPLES_DIR, ingest_samples, make_manager


@pytest.mark.parametrize(
    ("filename", "expected_format", "expected_fragment"),
    [
        ("backup_policy.txt", "txt", "every six hours"),
        ("mie_overview.md", "markdown", "%LOCALAPPDATA%\\MIE\\models"),
        ("product_catalog.csv", "csv", "Aurora Laptop Dock"),
        ("remote_work_handbook.docx", "docx", "three days per week"),
        ("warranty_policy.pdf", "pdf", "36-month warranty"),
    ],
)
def test_sample_document_extraction(
    filename: str, expected_format: str, expected_fragment: str
) -> None:
    document = extract_document(filename, (SAMPLES_DIR / filename).read_bytes())
    assert document.format == expected_format
    assert document.segments
    text = "\n".join(segment.text for segment in document.segments)
    assert expected_fragment in text
    assert document.title


def test_supported_formats_and_docx_structure() -> None:
    assert set(supported_formats()) == {"pdf", "txt", "markdown", "docx", "csv"}
    document = extract_document(
        "remote_work_handbook.docx", (SAMPLES_DIR / "remote_work_handbook.docx").read_bytes()
    )
    headings = [segment.heading for segment in document.segments]
    assert "Eligibility" in headings
    assert "Equipment Stipend" in headings
    assert document.title == "Remote Work Handbook"
    eligibility = next(segment for segment in document.segments if segment.heading == "Eligibility")
    assert eligibility.locator == "section: Eligibility"


def test_pdf_page_locator_and_markdown_cleaning() -> None:
    pdf = extract_document(
        "warranty_policy.pdf", (SAMPLES_DIR / "warranty_policy.pdf").read_bytes()
    )
    assert pdf.segments[0].locator == "page 1"
    assert pdf.segments[0].page_number == 1

    markdown = extract_document(
        "notes.md",
        b"# Title\n\n## Section\n\n**bold** and [link](https://example.test) text.\n",
    )
    assert markdown.title == "Title"
    assert markdown.segments[0].heading == "Section"
    assert "bold and link text." in markdown.segments[0].text
    assert "https://example.test" not in markdown.segments[0].text


def test_cleaning_normalises_text_and_controls() -> None:
    cleaned = clean_text("A\u00a0B\r\n\r\n\r\nC\x00D\u200bE")
    assert cleaned == "A B\n\nCDE"
    assert clean_markdown_text("## H\n\n- **one** `two`") == "H\n\none two"


def test_unsupported_format_is_rejected() -> None:
    with pytest.raises(UnsupportedDocumentFormatError) as excinfo:
        extract_document("malware.exe", b"MZ...")
    assert excinfo.value.http_status == 415
    assert excinfo.value.code == "unsupported_document_format"
    with pytest.raises(UnsupportedDocumentFormatError):
        extract_document("no_extension", b"plain text")


def test_empty_and_binary_text_files_are_rejected(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    with pytest.raises(DocumentEmptyError):
        manager.ingest("alice", "empty.txt", b"")
    with pytest.raises(DocumentCorruptedError):
        manager.ingest("alice", "binary.txt", b"hello\x00world\x01\x02")
    with pytest.raises(DocumentEmptyError):
        manager.ingest("alice", "blank.txt", b"   \n\t  ")


def test_corrupted_pdf_and_docx_are_rejected_safely(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    with pytest.raises(DocumentCorruptedError):
        manager.ingest("alice", "bad.pdf", b"%PDF-1.4\nthis is not a real pdf")
    with pytest.raises(DocumentCorruptedError):
        manager.ingest("alice", "fake.pdf", b"plain text pretending to be pdf")
    with pytest.raises(DocumentCorruptedError):
        manager.ingest("alice", "bad.docx", b"PK not really a zip")
    with pytest.raises(DocumentEmptyError):
        manager.ingest("alice", "empty.pdf", b"")

    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "<w:document><broken")
    with pytest.raises(DocumentCorruptedError):
        manager.ingest("alice", "broken_xml.docx", buffer.getvalue())

    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("other.xml", "<x/>")
    with pytest.raises(DocumentCorruptedError):
        manager.ingest("alice", "missing_body.docx", buffer.getvalue())

    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            "word/document.xml",
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<w:document><w:body><w:p><w:r><w:t>&lol2;</w:t></w:r></w:p></w:body></w:document>",
        )
    with pytest.raises(DocumentCorruptedError):
        manager.ingest("alice", "laughs.docx", buffer.getvalue())


def test_csv_corruption_and_single_header(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    result = manager.ingest("alice", "header_only.csv", b"name,value\n")
    assert result.chunks_created == 1
    assert result.document.metadata["row_count"] == 0
    with pytest.raises(DocumentEmptyError):
        manager.ingest("alice", "empty.csv", b"\n\n")


def test_upload_size_limit(tmp_path: Path) -> None:
    manager = make_manager(tmp_path, max_upload_bytes=1024)
    with pytest.raises(DocumentTooLargeError) as excinfo:
        manager.ingest("alice", "big.txt", b"a" * 2048)
    assert excinfo.value.http_status == 413


def test_client_path_in_filename_cannot_escape_storage(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    result = manager.ingest("alice", "../../outside.txt", b"safe content about a lighthouse.")
    assert result.document.filename == "outside.txt"
    assert result.document.storage_name.startswith("doc_")
    assert (manager.files.root / result.document.storage_name).is_file()
    assert not (tmp_path.parent / "outside.txt").exists()
    dumped = result.document.model_dump()
    assert "storage_name" not in dumped


def test_chunking_respects_budget_overlap_and_locators() -> None:
    sentences = [
        f"Sentence number {index} explains topic {index} in enough detail." for index in range(120)
    ]
    document = ExtractedDocument(
        format="txt",
        title="Long",
        segments=[ExtractedSegment(text=" ".join(sentences), locator="page 1", heading="Guide")],
    )
    chunks = chunk_document(document, chunk_tokens=64, overlap_tokens=16)
    assert len(chunks) > 3
    assert all(chunk.token_count <= 64 for chunk in chunks)
    assert all(chunk.char_count <= 64 * 4 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all("part" in chunk.locator for chunk in chunks)
    assert all(chunk.text.startswith("Guide\n\n") for chunk in chunks)

    first_words = set(chunks[0].text.split())
    second_words = set(chunks[1].text.split())
    assert len(first_words & second_words) >= 4


def test_hashing_embedder_is_deterministic_normalised_and_local() -> None:
    embedder = HashingEmbedder(384)
    first = embedder.embed_query("local retrieval with vectors")
    second = embedder.embed_query("local retrieval with vectors")
    other = embedder.embed_query("completely unrelated sentence about gardening")
    assert first == second
    assert len(first) == 384
    assert math.isclose(sum(value * value for value in first), 1.0, rel_tol=1e-9)
    assert first != other
    assert embedder.model_id == "mie-hash-ngram-v1-384"
    assert embedder.backend == "hashing"


def test_embedder_factory_and_missing_llama_runtime(tmp_path: Path) -> None:
    assert build_embedder(backend="auto").backend == "hashing"
    assert build_embedder(backend="hashing", dimensions=128).dimension == 128
    with pytest.raises(EmbeddingError):
        build_embedder(backend="llama_cpp")
    with pytest.raises(EmbeddingError):
        build_embedder(backend="unknown")
    with pytest.raises(EmbeddingError):
        LlamaCppEmbedder(tmp_path / "missing.gguf")
    with pytest.raises(EmbeddingError):
        build_embedder(backend="llama_cpp", model_path=tmp_path / "missing.gguf")


def test_ingest_samples_creates_owner_scoped_files_and_chunks(tmp_path: Path) -> None:
    manager = make_manager(tmp_path)
    results = ingest_samples(manager)
    assert set(results) == set(SAMPLE_FILES)
    stored_files = [path for path in manager.files.root.iterdir() if path.is_file()]
    assert len(stored_files) == len(SAMPLE_FILES)
    for result in results.values():
        document = result.document
        assert document.owner_id == "alice"
        assert document.chunk_count == result.chunks_created
        assert (
            manager.store.get_document("alice", document.document_id).document_id
            == document.document_id
        )
    assert SQLiteKnowledgeStore(tmp_path / "knowledge.db").stats("alice")["document_count"] == 5
    assert LocalDocumentFileStore(tmp_path / "knowledge_files").root == manager.files.root
