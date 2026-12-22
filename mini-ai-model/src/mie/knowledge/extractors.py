"""Safe text extraction for PDF, TXT, Markdown, DOCX and CSV documents.

Every parser receives bytes and never touches a client-supplied path. Corrupt,
encrypted, empty or oversized inputs raise typed :class:`KnowledgeError`
subclasses instead of leaking parser exceptions.
"""

from __future__ import annotations

import csv
import io
import logging
import re
import zipfile
from pathlib import PurePosixPath
from xml.etree import ElementTree as ET

from mie.core.exceptions import (
    DocumentCorruptedError,
    DocumentEmptyError,
    KnowledgeError,
)
from mie.knowledge.cleaning import clean_markdown_text, clean_text, is_meaningful
from mie.knowledge.schemas import (
    SUPPORTED_FORMATS,
    DocumentFormat,
    ExtractedDocument,
    ExtractedSegment,
    detect_format,
)

logger = logging.getLogger("mie.knowledge.extractors")

MAX_EXTRACTED_CHARS = 5_000_000
MAX_PDF_PAGES = 1000
MAX_DOCX_ENTRIES = 10_000
MAX_DOCX_UNCOMPRESSED_BYTES = 100_000_000
MAX_XML_BYTES = 50_000_000
CSV_ROWS_PER_SEGMENT = 15
TEXT_BLOCK_GROUP_CHARS = 2400

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _decode_text(data: bytes, filename: str) -> str:
    if not data:
        raise DocumentEmptyError("Document is empty", filename=filename)
    utf16_bom = data.startswith((b"\xff\xfe", b"\xfe\xff"))
    if not utf16_bom:
        sample = data[:4096]
        if b"\x00" in sample:
            raise DocumentCorruptedError(
                "File looks binary, not text", filename=filename, reason="nul_byte"
            )
        control_count = sum(1 for byte in sample if byte < 32 and byte not in (9, 10, 12, 13))
        if control_count > max(8, len(sample) // 50):
            raise DocumentCorruptedError(
                "File contains binary control bytes", filename=filename, reason="binary_controls"
            )
    encodings = ("utf-16",) if utf16_bom else ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentCorruptedError(
        "Text could not be decoded as UTF-8, UTF-16 or Windows-1252", filename=filename
    )


def _base_title(filename: str) -> str:
    stem = PurePosixPath(filename).stem
    title = clean_text(stem.replace("_", " ").replace("-", " ")).strip()
    return title or "Untitled"


def _clean_title(candidate: object, filename: str) -> str:
    if isinstance(candidate, str):
        title = clean_text(candidate).split("\n", 1)[0].strip()
        if title and is_meaningful(title):
            return title[:200]
    return _base_title(filename)


def _append_segment(
    segments: list[ExtractedSegment],
    warnings: list[str],
    segment: ExtractedSegment,
    running_chars: int,
) -> int:
    text = clean_text(segment.text)
    if not is_meaningful(text):
        return running_chars
    if running_chars >= MAX_EXTRACTED_CHARS:
        if "Document text was truncated at the extraction limit." not in warnings:
            warnings.append("Document text was truncated at the extraction limit.")
        return running_chars
    remaining = MAX_EXTRACTED_CHARS - running_chars
    if len(text) > remaining:
        text = text[:remaining].rstrip()
        if "Document text was truncated at the extraction limit." not in warnings:
            warnings.append("Document text was truncated at the extraction limit.")
    segment = segment.model_copy(update={"text": text})
    segments.append(segment)
    return running_chars + len(text)


def _group_blocks(
    blocks: list[str], *, label: str, max_chars: int = TEXT_BLOCK_GROUP_CHARS
) -> list[ExtractedSegment]:
    groups: list[ExtractedSegment] = []
    current: list[str] = []
    current_len = 0
    start = 1
    for number, block in enumerate(blocks, start=1):
        added = len(block) + (2 if current else 0)
        if current and current_len + added > max_chars:
            locator = f"{label} {start}" if start == number - 1 else f"{label} {start}-{number - 1}"
            groups.append(ExtractedSegment(text="\n\n".join(current), locator=locator))
            current = []
            current_len = 0
            start = number
        current.append(block)
        current_len += len(block) + (2 if len(current) > 1 else 0)
    if current:
        end = len(blocks)
        locator = f"{label} {start}" if start == end else f"{label} {start}-{end}"
        groups.append(ExtractedSegment(text="\n\n".join(current), locator=locator))
    return groups


def _extract_txt(data: bytes, filename: str) -> ExtractedDocument:
    text = clean_text(_decode_text(data, filename))
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        raise DocumentEmptyError("Document contains no text", filename=filename)
    return ExtractedDocument(
        format="txt",
        title=_base_title(filename),
        segments=_group_blocks(paragraphs, label="paragraphs"),
    )


def _extract_markdown(data: bytes, filename: str) -> ExtractedDocument:
    raw = clean_text(_decode_text(data, filename))
    if not raw:
        raise DocumentEmptyError("Document contains no text", filename=filename)

    sections: list[tuple[str | None, list[str]]] = []
    heading: str | None = None
    buffer: list[str] = []
    in_fence = False
    fence_char = ""
    first_heading: str | None = None

    def flush() -> None:
        if buffer and any(line.strip() for line in buffer):
            sections.append((heading, list(buffer)))
        buffer.clear()

    for line in raw.split("\n"):
        stripped = line.strip()
        fence_match = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_match:
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_char = marker
            elif marker == fence_char:
                in_fence = False
            buffer.append(line)
            continue
        if not in_fence:
            match = _MD_HEADING_RE.match(line)
            if match:
                flush()
                heading = clean_markdown_text(match.group(2)).strip() or match.group(2).strip()
                heading = heading[:200]
                if first_heading is None and len(match.group(1)) == 1:
                    first_heading = heading
                continue
        buffer.append(line)
    flush()

    segments: list[ExtractedSegment] = []
    warnings: list[str] = []
    running = 0
    for section_heading, lines in sections:
        body = clean_markdown_text("\n".join(lines))
        if not is_meaningful(body):
            continue
        locator = f"section: {section_heading}" if section_heading else "document"
        running = _append_segment(
            segments,
            warnings,
            ExtractedSegment(text=body, locator=locator, heading=section_heading),
            running,
        )
    if not segments:
        raise DocumentEmptyError("Document contains no readable text", filename=filename)
    return ExtractedDocument(
        format="markdown",
        title=_clean_title(first_heading, filename),
        segments=segments,
        warnings=warnings,
    )


def _format_csv_row(header: list[str], row: list[str]) -> str:
    width = max(len(header), len(row))
    lines: list[str] = []
    for index in range(width):
        value = clean_text(row[index]) if index < len(row) else ""
        if not value:
            continue
        name = clean_text(header[index]) if index < len(header) and header[index] else ""
        if not name:
            name = f"column {index + 1}"
        lines.append(f"{name}: {value}")
    return "\n".join(lines)


def _extract_csv(data: bytes, filename: str) -> ExtractedDocument:
    text = _decode_text(data, filename)
    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as exc:
        raise DocumentCorruptedError(f"CSV could not be parsed: {exc}", filename=filename) from exc
    if not rows or not any(any(cell.strip() for cell in row) for row in rows):
        raise DocumentEmptyError("CSV contains no rows", filename=filename)

    header = [clean_text(cell) for cell in rows[0]]
    numbered: list[tuple[int, list[str]]] = [
        (number, row)
        for number, row in enumerate(rows[1:], start=2)
        if any(cell.strip() for cell in row)
    ]
    segments: list[ExtractedSegment] = []
    warnings: list[str] = []
    running = 0

    if not numbered:
        header_line = " | ".join(cell for cell in header if cell)
        running = _append_segment(
            segments,
            warnings,
            ExtractedSegment(text=header_line, locator="header", row_start=1, row_end=1),
            running,
        )
    else:
        for offset in range(0, len(numbered), CSV_ROWS_PER_SEGMENT):
            batch = numbered[offset : offset + CSV_ROWS_PER_SEGMENT]
            rendered = [text for _, row in batch if (text := _format_csv_row(header, row))]
            if not rendered:
                continue
            start_row = batch[0][0]
            end_row = batch[-1][0]
            locator = f"row {start_row}" if start_row == end_row else f"rows {start_row}-{end_row}"
            running = _append_segment(
                segments,
                warnings,
                ExtractedSegment(
                    text="\n\n".join(rendered),
                    locator=locator,
                    row_start=start_row,
                    row_end=end_row,
                ),
                running,
            )
    if not segments:
        raise DocumentEmptyError("CSV contains no readable rows", filename=filename)
    return ExtractedDocument(
        format="csv",
        title=_base_title(filename),
        segments=segments,
        metadata={"row_count": len(numbered), "columns": len(header)},
        warnings=warnings,
    )


def _extract_pdf(data: bytes, filename: str) -> ExtractedDocument:
    if b"%PDF-" not in data[:1024]:
        raise DocumentCorruptedError("File is not a PDF document", filename=filename)
    try:
        from pypdf import PdfReader  # noqa: PLC0415 - optional at import time
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise DocumentCorruptedError(
            "PDF support is unavailable because pypdf is not installed", filename=filename
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as exc:  # noqa: BLE001 - pypdf raises several error types
                raise DocumentCorruptedError(
                    "PDF is encrypted and cannot be read", filename=filename, reason="encrypted"
                ) from exc
            if not decrypted:
                raise DocumentCorruptedError(
                    "PDF is encrypted and cannot be read", filename=filename, reason="encrypted"
                )
        pages = list(reader.pages)
    except KnowledgeError:
        raise
    except Exception as exc:  # noqa: BLE001 - malformed PDFs raise varied parser errors
        raise DocumentCorruptedError(
            f"PDF could not be read: {exc}", filename=filename, reason="parse_error"
        ) from exc

    warnings: list[str] = []
    if len(pages) > MAX_PDF_PAGES:
        pages = pages[:MAX_PDF_PAGES]
        warnings.append(f"Only the first {MAX_PDF_PAGES} PDF pages were extracted.")

    segments: list[ExtractedSegment] = []
    running = 0
    for page_number, page in enumerate(pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001 - one bad page must not hide others
            warnings.append(f"Page {page_number} could not be extracted: {exc}")
            continue
        running = _append_segment(
            segments,
            warnings,
            ExtractedSegment(
                text=page_text, locator=f"page {page_number}", page_number=page_number
            ),
            running,
        )
    if not segments:
        raise DocumentEmptyError(
            "PDF contains no extractable text (it may be scanned images)", filename=filename
        )

    raw_title: object = None
    try:
        metadata = reader.metadata
        raw_title = metadata.title if metadata is not None else None
    except Exception:  # noqa: BLE001 - broken metadata must not fail extraction
        raw_title = None
    return ExtractedDocument(
        format="pdf",
        title=_clean_title(raw_title, filename),
        segments=segments,
        metadata={"page_count": len(pages)},
        warnings=warnings,
    )


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _docx_paragraph_text(paragraph: ET.Element) -> str:
    parts: list[str] = []
    for node in paragraph.iter():
        name = _local_name(node.tag)
        if name == "t" and node.text:
            parts.append(node.text)
        elif name == "tab":
            parts.append(" ")
        elif name in {"br", "cr"}:
            parts.append("\n")
    return clean_text("".join(parts))


def _docx_paragraph_style(paragraph: ET.Element) -> str:
    for child in paragraph:
        if _local_name(child.tag) == "pPr":
            for prop in child:
                if _local_name(prop.tag) == "pStyle":
                    return str(prop.get(f"{{{_W_NS}}}val", "")).strip().lower()
    return ""


def _docx_cell_text(cell: ET.Element) -> str:
    texts: list[str] = []
    for paragraph in cell.iter():
        if _local_name(paragraph.tag) == "p":
            text = _docx_paragraph_text(paragraph)
            if text:
                texts.append(text)
    return " ".join(texts).strip()


def _docx_table_text(table: ET.Element, table_number: int) -> str:
    rows: list[str] = []
    for row in table:
        if _local_name(row.tag) != "tr":
            continue
        cells = [_docx_cell_text(cell) for cell in row if _local_name(cell.tag) == "tc"]
        if any(cells):
            rows.append(" | ".join(cells))
    if not rows:
        return ""
    prefix = f"Table {table_number}\n" if len(rows) > 0 else ""
    return prefix + "\n".join(rows)


def _extract_docx(data: bytes, filename: str) -> ExtractedDocument:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError) as exc:
        raise DocumentCorruptedError(
            "File is not a valid DOCX archive", filename=filename, reason="bad_zip"
        ) from exc

    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_DOCX_ENTRIES:
            raise DocumentCorruptedError(
                "DOCX contains too many archive entries", filename=filename, reason="archive_limit"
            )
        if any(info.flag_bits & 0x1 for info in infos):
            raise DocumentCorruptedError(
                "DOCX archive is encrypted", filename=filename, reason="encrypted"
            )
        total_uncompressed = sum(info.file_size for info in infos)
        if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
            raise DocumentCorruptedError(
                "DOCX expands beyond the safe extraction limit",
                filename=filename,
                reason="archive_limit",
            )
        names = {info.filename for info in infos}
        if "word/document.xml" not in names:
            raise DocumentCorruptedError(
                "Archive is missing word/document.xml; not a Word document", filename=filename
            )
        try:
            xml_bytes = archive.read("word/document.xml")
        except (KeyError, RuntimeError, OSError, zipfile.BadZipFile) as exc:
            raise DocumentCorruptedError(
                "DOCX document body could not be read", filename=filename
            ) from exc
    if len(xml_bytes) > MAX_XML_BYTES:
        raise DocumentCorruptedError(
            "DOCX document body exceeds the safe extraction limit", filename=filename
        )

    # OOXML never uses DTDs. Reject them before parsing so crafted documents
    # cannot trigger entity-expansion ("billion laughs") attacks in ElementTree.
    lowered = xml_bytes.lower()
    if b"<!doctype" in lowered or b"<!entity" in lowered:
        raise DocumentCorruptedError(
            "DOCX document XML must not contain DTD or entity declarations",
            filename=filename,
            reason="unsafe_xml",
        )

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise DocumentCorruptedError(
            "DOCX document XML is malformed", filename=filename, reason="bad_xml"
        ) from exc

    body = next((child for child in root if _local_name(child.tag) == "body"), None)
    if body is None:
        raise DocumentEmptyError("DOCX document has no body", filename=filename)

    segments: list[ExtractedSegment] = []
    warnings: list[str] = []
    running = 0
    heading: str | None = None
    paragraph_buffer: list[str] = []
    title: str | None = None
    table_number = 0

    def flush_paragraphs() -> None:
        nonlocal running
        if not paragraph_buffer:
            return
        locator = f"section: {heading}" if heading else "document"
        running = _append_segment(
            segments,
            warnings,
            ExtractedSegment(
                text="\n\n".join(paragraph_buffer),
                locator=locator,
                heading=heading,
            ),
            running,
        )
        paragraph_buffer.clear()

    for child in body:
        name = _local_name(child.tag)
        if name == "p":
            text = _docx_paragraph_text(child)
            if not text:
                continue
            style = _docx_paragraph_style(child)
            is_heading = style.startswith("heading") or style == "title"
            if is_heading:
                flush_paragraphs()
                heading = text[:200]
                if title is None:
                    title = heading
                continue
            paragraph_buffer.append(text)
        elif name == "tbl":
            flush_paragraphs()
            table_number += 1
            table_text = _docx_table_text(child, table_number)
            if not is_meaningful(table_text):
                continue
            locator = f"table {table_number}"
            if heading:
                locator = f"section: {heading}, table {table_number}"
            running = _append_segment(
                segments,
                warnings,
                ExtractedSegment(text=table_text, locator=locator, heading=heading),
                running,
            )
    flush_paragraphs()

    if not segments:
        raise DocumentEmptyError("DOCX contains no readable text", filename=filename)
    return ExtractedDocument(
        format="docx",
        title=_clean_title(title, filename),
        segments=segments,
        metadata={"table_count": table_number},
        warnings=warnings,
    )


def extract_document(filename: str, data: bytes) -> ExtractedDocument:
    """Extract clean, located text segments from supported document bytes."""
    fmt = detect_format(filename)
    if not data:
        raise DocumentEmptyError("Document is empty", filename=filename)
    extractor = {
        "txt": _extract_txt,
        "markdown": _extract_markdown,
        "csv": _extract_csv,
        "pdf": _extract_pdf,
        "docx": _extract_docx,
    }[fmt]
    document = extractor(data, filename)
    if not document.segments:
        raise DocumentEmptyError("Document contains no extractable text", filename=filename)
    return document


def supported_formats() -> tuple[DocumentFormat, ...]:
    return tuple(dict.fromkeys(SUPPORTED_FORMATS.values()))
