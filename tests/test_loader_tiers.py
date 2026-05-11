"""
Tests for src/ingestion/loader.py — DocumentLoader tier pipeline.

Strategy: mock all heavy dependencies (pypdf, pdfplumber, pytesseract, docling,
pdf2image, openai) so tests run instantly without GPU, Tesseract, or API keys.
Pure-logic helpers (_needs_ocr, _table_to_markdown, _stitch_tables) are tested
without mocking.
"""
from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open

import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def loader():
    """Return a fresh DocumentLoader with no cached models."""
    from src.ingestion.loader import DocumentLoader
    dl = DocumentLoader()
    # Reset class-level model caches from any previous test
    DocumentLoader._surya_det_model = None
    DocumentLoader._surya_det_processor = None
    DocumentLoader._surya_rec_model = None
    DocumentLoader._surya_rec_processor = None
    DocumentLoader._indictrans2_model = None
    DocumentLoader._indictrans2_tokenizer = None
    return dl


def _fake_pdf(tmp_path: Path, name: str = "test.pdf") -> Path:
    """Create a placeholder PDF file (content doesn't matter — pypdf is mocked)."""
    p = tmp_path / name
    p.write_bytes(b"%PDF-1.4 placeholder")
    return p


# ── RawDocument Dataclass ─────────────────────────────────────────────────────

class TestRawDocument:

    def test_defaults_populated(self):
        from src.ingestion.loader import RawDocument
        doc = RawDocument(content="hello", file_name="f.pdf", file_path="/tmp/f.pdf", file_type="pdf")
        assert doc.metadata["source"] == "f.pdf"
        assert doc.metadata["file_type"] == "pdf"
        assert doc.metadata["original_language"] == "en"
        assert doc.metadata["translated"] is False
        assert doc.metadata["table_count"] == 0

    def test_explicit_metadata_not_overwritten(self):
        from src.ingestion.loader import RawDocument
        doc = RawDocument(
            content="hi", file_name="f.pdf", file_path="/tmp/f.pdf", file_type="pdf",
            metadata={"source": "custom_source", "table_count": 3},
        )
        assert doc.metadata["source"] == "custom_source"
        assert doc.metadata["table_count"] == 3


# ── Load routing ──────────────────────────────────────────────────────────────

class TestLoadRouting:

    def test_missing_file_raises(self, loader, tmp_path):
        with pytest.raises(FileNotFoundError):
            loader.load(str(tmp_path / "nonexistent.pdf"))

    def test_unsupported_extension_raises(self, loader, tmp_path):
        bad = tmp_path / "file.xyz"
        bad.write_text("content")
        with pytest.raises(ValueError, match="Unsupported"):
            loader.load(str(bad))

    def test_txt_file_loads(self, loader, tmp_path):
        txt = tmp_path / "readme.txt"
        txt.write_text("This is a plain text document.", encoding="utf-8")
        doc = loader.load(str(txt))
        assert "plain text" in doc.content
        assert doc.file_type == "txt"

    def test_md_file_loads(self, loader, tmp_path):
        md = tmp_path / "notes.md"
        md.write_text("# Title\n\nSome markdown content here.", encoding="utf-8")
        doc = loader.load(str(md))
        assert "Title" in doc.content
        assert doc.file_type == "md"

    def test_load_many_skips_failures(self, loader, tmp_path):
        good = tmp_path / "good.txt"
        good.write_text("valid content for testing")
        bad = tmp_path / "missing.txt"  # does not exist

        docs = loader.load_many([str(good), str(bad)])
        assert len(docs) == 1
        assert "valid content" in docs[0].content


# ── _needs_ocr ────────────────────────────────────────────────────────────────

class TestNeedsOcr:

    def test_empty_text_needs_ocr(self, loader):
        assert loader._needs_ocr("") is True
        assert loader._needs_ocr("   ") is True

    def test_short_text_needs_ocr(self, loader):
        # settings.ocr_chars_threshold is typically 100
        assert loader._needs_ocr("x" * 10) is True

    def test_long_ascii_text_ok(self, loader):
        text = "The revenue was $4.2 billion in FY2024. " * 10  # 400+ chars
        assert loader._needs_ocr(text) is False

    def test_high_non_ascii_fraction_needs_ocr(self, loader):
        # Simulate garbled pypdf output (font encoding errors → lots of > 127 chars)
        garbled = "".join(chr(200 + i % 50) for i in range(500))
        assert loader._needs_ocr(garbled) is True


# ── Tier 0: Docling ───────────────────────────────────────────────────────────

class TestTier0Docling:

    def _mock_docling_modules(self, converter_mock=None):
        """Build a sys.modules patch dict that makes docling importable."""
        mock_docling = MagicMock()
        mock_dc_mod = MagicMock()
        if converter_mock is not None:
            mock_dc_mod.DocumentConverter = converter_mock
        else:
            mock_dc_mod.DocumentConverter = MagicMock()
        mock_pipeline = MagicMock()
        mock_pipeline.PdfPipelineOptions = MagicMock()
        mock_pipeline.TesseractCliOcrOptions = MagicMock()
        mock_dc_mod.InputFormat = MagicMock()
        mock_dc_mod.PdfFormatOption = MagicMock()
        return {
            "docling": mock_docling,
            "docling.document_converter": mock_dc_mod,
            "docling.datamodel": MagicMock(),
            "docling.datamodel.pipeline_options": mock_pipeline,
        }

    def test_docling_not_installed_returns_empty(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        with patch.dict("sys.modules", {"docling": None, "docling.document_converter": None}):
            result = loader._tier0_docling(pdf)
        assert result == ""

    def test_docling_exception_returns_empty(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        mock_converter = MagicMock()
        mock_converter.return_value.convert.side_effect = Exception("Docling failed")
        mods = self._mock_docling_modules(mock_converter)
        with patch.dict("sys.modules", mods):
            result = loader._tier0_docling(pdf)
        assert result == ""

    def test_docling_short_output_triggers_fallback(self, loader, tmp_path):
        """_load_pdf should fall back when Docling returns fewer than 200 chars."""
        pdf = _fake_pdf(tmp_path)
        mock_doc = MagicMock()
        mock_doc.document.export_to_markdown.return_value = "tiny"  # < 200 chars
        mock_converter = MagicMock()
        mock_converter.return_value.convert.return_value = mock_doc
        mods = self._mock_docling_modules(mock_converter)

        mock_reader = MagicMock()
        mock_reader.pages = [MagicMock()]
        mock_reader.pages[0].extract_text.return_value = "A" * 500

        with patch.dict("sys.modules", mods):
            with patch("pypdf.PdfReader", return_value=mock_reader):
                with patch.object(loader, "_extract_page", return_value=("Page text here " * 20, 0)):
                    with patch.object(loader, "_translate_if_needed", side_effect=lambda d: d):
                        doc = loader._load_pdf(pdf)
        assert doc.metadata.get("extractor") == "tiered"

    def test_docling_success_skips_tiered(self, loader, tmp_path):
        """When Docling returns >= 200 chars, tiered pipeline should NOT be called."""
        pdf = _fake_pdf(tmp_path)
        long_markdown = "# Section\n\nThe revenue was $4.2B. " * 20  # >200 chars
        mock_doc = MagicMock()
        mock_doc.document.export_to_markdown.return_value = long_markdown
        mock_converter = MagicMock()
        mock_converter.return_value.convert.return_value = mock_doc
        mods = self._mock_docling_modules(mock_converter)

        mock_reader = MagicMock()
        mock_reader.pages = [MagicMock()]

        with patch.dict("sys.modules", mods):
            with patch("pypdf.PdfReader", return_value=mock_reader):
                with patch.object(loader, "_translate_if_needed", side_effect=lambda d: d):
                    doc = loader._load_pdf(pdf)

        assert doc.metadata.get("extractor") == "docling"
        assert "revenue" in doc.content.lower()


# ── Tier 1: pypdf ─────────────────────────────────────────────────────────────

class TestTier1Pypdf:

    def test_extracts_text_from_page(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Revenue was $4.2B in FY2024."
        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]

        with patch("pypdf.PdfReader", return_value=mock_reader):
            text = loader._tier1_pypdf(pdf, 0)

        assert "4.2B" in text

    def test_returns_empty_on_pypdf_error(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        with patch("pypdf.PdfReader", side_effect=Exception("corrupt PDF")):
            text = loader._tier1_pypdf(pdf, 0)
        assert text == ""

    def test_returns_empty_when_extract_text_returns_none(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        mock_page = MagicMock()
        mock_page.extract_text.return_value = None
        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]
        with patch("pypdf.PdfReader", return_value=mock_reader):
            text = loader._tier1_pypdf(pdf, 0)
        assert text == ""


# ── Tier 2: pdfplumber tables ─────────────────────────────────────────────────

class TestTier2Tables:

    def test_extracts_table_as_markdown(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        raw_table = [
            ["Name", "Revenue", "Year"],
            ["Acme Corp", "$4.2B", "FY2024"],
            ["Beta Inc", "$1.1B", "FY2024"],
        ]
        mock_page = MagicMock()
        mock_page.extract_tables.return_value = [raw_table]
        mock_pdf_ctx = MagicMock()
        mock_pdf_ctx.__enter__ = MagicMock(return_value=mock_pdf_ctx)
        mock_pdf_ctx.__exit__ = MagicMock(return_value=False)
        mock_pdf_ctx.pages = [mock_page]

        with patch("pdfplumber.open", return_value=mock_pdf_ctx):
            md, count = loader._tier2_tables(pdf, 0)

        assert count == 1
        assert "Revenue" in md
        assert "Acme Corp" in md
        assert "---" in md  # markdown separator

    def test_returns_empty_when_no_tables(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        mock_page = MagicMock()
        mock_page.extract_tables.return_value = []
        mock_pdf_ctx = MagicMock()
        mock_pdf_ctx.__enter__ = MagicMock(return_value=mock_pdf_ctx)
        mock_pdf_ctx.__exit__ = MagicMock(return_value=False)
        mock_pdf_ctx.pages = [mock_page]

        with patch("pdfplumber.open", return_value=mock_pdf_ctx):
            md, count = loader._tier2_tables(pdf, 0)

        assert md == ""
        assert count == 0

    def test_pdfplumber_not_installed_returns_empty(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        with patch.dict("sys.modules", {"pdfplumber": None}):
            md, count = loader._tier2_tables(pdf, 0)
        assert md == ""
        assert count == 0

    def test_pdfplumber_error_returns_empty(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        with patch("pdfplumber.open", side_effect=Exception("corrupt")):
            md, count = loader._tier2_tables(pdf, 0)
        assert md == ""
        assert count == 0


# ── Tier 3: Tesseract OCR ─────────────────────────────────────────────────────

class TestTier3Tesseract:

    def test_extracts_text_via_tesseract(self, loader):
        mock_image = MagicMock()
        with patch("pytesseract.image_to_string", return_value="  OCR extracted text  "):
            text = loader._tier3_tesseract(mock_image, 0)
        assert text == "OCR extracted text"

    def test_pytesseract_not_installed_returns_empty(self, loader):
        mock_image = MagicMock()
        with patch.dict("sys.modules", {"pytesseract": None}):
            text = loader._tier3_tesseract(mock_image, 0)
        assert text == ""

    def test_tesseract_exception_returns_empty(self, loader):
        mock_image = MagicMock()
        with patch("pytesseract.image_to_string", side_effect=Exception("Tesseract not found")):
            text = loader._tier3_tesseract(mock_image, 0)
        assert text == ""

    def test_tier3_ocr_uses_tesseract_when_surya_unavailable(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        mock_image = MagicMock()

        with patch("pdf2image.convert_from_path", return_value=[mock_image]):
            with patch.dict("sys.modules", {"surya": None, "surya.ocr": None}):
                with patch("pytesseract.image_to_string", return_value="Tesseract OCR output"):
                    text = loader._tier3_ocr(pdf, 0)

        assert "Tesseract OCR output" in text

    def test_tier3_ocr_pdf2image_missing_returns_empty(self, loader, tmp_path):
        pdf = _fake_pdf(tmp_path)
        with patch.dict("sys.modules", {"pdf2image": None}):
            text = loader._tier3_ocr(pdf, 0)
        assert text == ""


# ── _table_to_markdown ────────────────────────────────────────────────────────

class TestTableToMarkdown:

    def test_basic_table_structure(self, loader):
        table = [["Name", "Value"], ["Alpha", "100"], ["Beta", "200"]]
        md = loader._table_to_markdown(table)
        assert "| Name | Value |" in md
        assert "| --- | --- |" in md
        assert "| Alpha | 100 |" in md

    def test_none_cells_become_empty(self, loader):
        table = [["A", None, "C"], ["1", "2", None]]
        md = loader._table_to_markdown(table)
        assert "None" not in md
        assert "|  |" in md or "| |" in md or "| A |" in md

    def test_empty_table_returns_empty(self, loader):
        assert loader._table_to_markdown([]) == ""

    def test_single_row_no_separator(self, loader):
        table = [["Header only"]]
        md = loader._table_to_markdown(table)
        assert "---" not in md


# ── _stitch_tables ────────────────────────────────────────────────────────────

class TestStitchTables:

    def test_merges_split_table(self, loader):
        page1 = "Some text\n| Col1 | Col2 |"
        page2 = "| Data1 | Data2 |"
        result = loader._stitch_tables([page1, page2])
        assert len(result) == 1
        assert "Col1" in result[0]
        assert "Data1" in result[0]

    def test_does_not_merge_separator_rows(self, loader):
        page1 = "| Header | Value |"
        page2 = "| --- | --- |"  # separator → new table header, don't merge
        result = loader._stitch_tables([page1, page2])
        assert len(result) == 2

    def test_non_table_pages_not_merged(self, loader):
        page1 = "Regular prose on page one ends here."
        page2 = "Regular prose on page two starts here."
        result = loader._stitch_tables([page1, page2])
        assert len(result) == 2

    def test_single_page_unchanged(self, loader):
        pages = ["Only one page of text here."]
        result = loader._stitch_tables(pages)
        assert result == pages

    def test_multiple_continuations_all_merged(self, loader):
        pages = [
            "| A | B |",
            "| 1 | 2 |",
            "| 3 | 4 |",
        ]
        result = loader._stitch_tables(pages)
        assert len(result) == 1
        assert "| A | B |" in result[0]
        assert "| 3 | 4 |" in result[0]
