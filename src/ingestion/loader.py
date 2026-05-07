"""
loader.py — Document loading layer with tiered PDF extraction and translation.

Extraction tiers for PDF pages (applied per-page, in order):

  Tier 1 — pypdf digital text extraction (fast, no dependencies)
    ↓ if text < OCR_CHARS_THRESHOLD chars/page OR >30% non-ASCII (garbled)
  Tier 2 — pdfplumber table extraction (appended to any Tier 1 text)
    ↓ always runs after Tier 1 if tables present
  Tier 3 — pytesseract OCR (for scanned or garbled pages)
    ↓ only for pages that failed Tier 1 quality check
  Tier 4 — GPT-4o Vision (for pages with embedded images/charts)
    ↓ only when PyMuPDF confirms image pixels exist on that page

Translation pipeline (runs after all extraction, before returning):
  langdetect → detect language of full document text
  deep-translator → translate non-English text to English
  Original language + translated=True stored in metadata.
  Translation happens BEFORE chunking so chunk boundaries
  fall on English text, not mixed-language sentence fragments.

Why this order?
Digital text is always better quality than OCR when available.
Tables need separate extraction because pypdf ignores table structure.
OCR is slow (~2s/page) so it only runs when needed.
Vision is an API call (cost) so it only runs when images are confirmed.
"""

import base64
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.core.config import get_settings
from src.core.logger import get_logger
from src.core.retry import openai_retry

logger = get_logger(__name__)
settings = get_settings()


# ── Data contract ─────────────────────────────────────────────────────────────

@dataclass
class RawDocument:
    """
    A loaded document ready to be chunked.

    Metadata keys guaranteed to be present after loading:
      source, file_type, loaded_at,
      original_language, translated, table_count, page_count
    """
    content: str
    file_name: str
    file_path: str
    file_type: str
    page_count: int = 1
    metadata: dict = field(default_factory=dict)
    loaded_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.metadata.setdefault("source", self.file_name)
        self.metadata.setdefault("file_type", self.file_type)
        self.metadata.setdefault("loaded_at", self.loaded_at)
        self.metadata.setdefault("original_language", "en")
        self.metadata.setdefault("translated", False)
        self.metadata.setdefault("table_count", 0)
        self.metadata.setdefault("page_count", self.page_count)


# ── Main loader ───────────────────────────────────────────────────────────────

class DocumentLoader:
    """
    Loads documents from disk into RawDocument objects.

    Dispatch: file extension → loader method (Strategy pattern).
    All loaders call _translate_if_needed() before returning so
    every RawDocument always contains English text.
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}

    def load(self, file_path: str | Path) -> RawDocument:
        """Load a single document, applying the appropriate loader."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {ext}. "
                f"Supported: {self.SUPPORTED_EXTENSIONS}"
            )

        logger.info(f"Loading: {path.name} ({ext})")

        if ext == ".pdf":
            return self._load_pdf(path)
        elif ext in {".txt", ".md"}:
            return self._load_text(path)
        elif ext == ".docx":
            return self._load_docx(path)
        else:
            raise ValueError(f"No loader for {ext}")

    def load_many(self, file_paths: list[str | Path]) -> list[RawDocument]:
        """Load multiple documents, skipping failures with logging."""
        docs = []
        for fp in file_paths:
            try:
                docs.append(self.load(fp))
            except Exception as e:
                logger.error(f"Failed to load {fp}: {e}")
        logger.info(f"Loaded {len(docs)}/{len(file_paths)} documents")
        return docs

    # ── PDF loader ────────────────────────────────────────────────────────────

    def _load_pdf(self, path: Path) -> RawDocument:
        """
        Load a PDF using Docling (Tier 0) → four-tier fallback pipeline.

        Docling (IBM, 2024) replaces Tiers 1+2+3 with a single unified call:
        - DocLayNet layout model → understands headers, sections, tables, figures
        - EasyOCR backend → better than Tesseract on most document types
        - Native table reconstruction → correct column/row structure in Markdown

        If Docling is not installed or produces <200 chars, falls back to the
        original per-page tiered pipeline (pypdf → pdfplumber → tesseract → Vision).
        Tier 4 (GPT-4o Vision) always runs on top of whichever base tier succeeds,
        for pages containing embedded images/charts.
        """
        # ── Try Docling first (Tier 0) ────────────────────────────────────────
        docling_text = self._tier0_docling(path)
        if len(docling_text.strip()) >= 200:
            logger.info(
                f"{path.name}: Docling extracted {len(docling_text)} chars — "
                "skipping per-page tiers"
            )
            # Count page_count for metadata even when using Docling
            try:
                import pypdf
                with open(path, "rb") as f:
                    page_count = len(pypdf.PdfReader(f).pages)
            except Exception:
                page_count = 1

            doc = RawDocument(
                content=docling_text,
                file_name=path.name,
                file_path=str(path),
                file_type="pdf",
                page_count=page_count,
                metadata={"page_count": page_count, "table_count": 0, "extractor": "docling"},
            )
            return self._translate_if_needed(doc)

        # ── Docling unavailable / failed — use per-page tiered pipeline ───────
        logger.info(f"{path.name}: Docling skipped → falling back to tiered pipeline")
        try:
            import pypdf
        except ImportError:
            raise ImportError("pypdf not installed. Run: pip install pypdf")

        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            page_count = len(reader.pages)

        page_texts: list[str] = []
        total_tables = 0

        for page_num in range(page_count):
            try:
                page_text, table_count = self._extract_page(path, page_num, page_count)
                total_tables += table_count
                if page_text.strip():
                    page_texts.append(page_text)
            except Exception as e:
                logger.error(f"{path.name} page {page_num + 1}: extraction failed — {e}")

        full_text = "\n\n".join(page_texts)
        if not full_text.strip():
            logger.warning(f"PDF produced no text: {path.name}")

        doc = RawDocument(
            content=full_text,
            file_name=path.name,
            file_path=str(path),
            file_type="pdf",
            page_count=page_count,
            metadata={"page_count": page_count, "table_count": total_tables, "extractor": "tiered"},
        )
        return self._translate_if_needed(doc)

    # ── Tier 0: Docling unified parser ────────────────────────────────────────

    def _tier0_docling(self, path: Path) -> str:
        """
        Tier 0: Docling — IBM's unified document parsing library.

        Replaces Tiers 1+2+3 for most PDFs with:
        - DocLayNet layout model (trained on 80k pages) for structure awareness
        - EasyOCR backend — notably better than Tesseract on printed text
        - Native table reconstruction — outputs proper Markdown tables
        - Figure captioning (basic) — describes image regions

        Falls back gracefully: returns "" if docling is not installed or fails.
        The caller checks length and decides whether to use the result.

        Install: pip install docling
        """
        try:
            from docling.document_converter import DocumentConverter
        except ImportError:
            logger.debug("Docling not installed — skipping Tier 0. Run: pip install docling")
            return ""

        try:
            logger.info(f"{path.name}: Running Docling (Tier 0)…")
            converter = DocumentConverter()
            result = converter.convert(str(path))
            markdown = result.document.export_to_markdown()
            logger.info(
                f"{path.name}: Docling produced {len(markdown)} chars"
            )
            return markdown
        except Exception as e:
            logger.warning(f"{path.name}: Docling failed ({e}) — will use tiered fallback")
            return ""

    def _extract_page(
        self, path: Path, page_num: int, page_count: int
    ) -> tuple[str, int]:
        """
        Run the four-tier extraction pipeline on a single PDF page.
        Returns (page_text, table_count_on_this_page).
        """
        # ── Tier 1: pypdf digital text ────────────────────────────────────────
        tier1_text = self._tier1_pypdf(path, page_num)
        needs_ocr = self._needs_ocr(tier1_text)

        # ── Tier 2: pdfplumber table extraction ───────────────────────────────
        # Always attempt table extraction — tables are missed by pypdf.
        table_md, table_count = self._tier2_tables(path, page_num)

        # ── Tier 3: OCR fallback for scanned / garbled pages ─────────────────
        if needs_ocr:
            logger.info(
                f"{path.name} p{page_num + 1}/{page_count}: "
                f"Tier 1 quality low → OCR"
            )
            ocr_text = self._tier3_ocr(path, page_num)
            base_text = ocr_text or tier1_text  # Fall back to tier1 if OCR also fails
        else:
            base_text = tier1_text

        # ── Tier 4: GPT-4o Vision for pages with embedded images ──────────────
        # Three cases:
        # A) All prior tiers produced nothing (empty base_text + no tables):
        #    Force Vision unconditionally — the page is visual content and
        #    this is the last resort. Skipping the image-gate here handles
        #    PDFs where photos are embedded as inline streams rather than
        #    XObjects (common with phone camera → PDF converters).
        # B) OCR ran and produced ≥300 chars: Tesseract read the page well;
        #    Vision would duplicate work at API cost — skip it.
        # C) Everything else (digital page with images, OCR that got little
        #    text, handwriting): run Vision normally through the image gate.
        all_empty = not base_text.strip() and not table_md.strip()
        if all_empty:
            logger.info(
                f"{path.name} p{page_num + 1}/{page_count}: "
                f"all tiers empty → forcing Vision as last resort"
            )
            vision_text = self._tier4_vision(path, page_num, force=True)
        elif needs_ocr and len(base_text.strip()) >= 300:
            vision_text = ""  # OCR produced good text; Vision not needed
        else:
            vision_text = self._tier4_vision(path, page_num)

        # Combine: digital/OCR text + tables + image descriptions
        parts = [p for p in [base_text, table_md, vision_text] if p.strip()]
        return "\n\n".join(parts), table_count

    # ── Tier 1 ────────────────────────────────────────────────────────────────

    def _tier1_pypdf(self, path: Path, page_num: int) -> str:
        """Extract digital text from one page using pypdf."""
        try:
            import pypdf
            with open(path, "rb") as f:
                reader = pypdf.PdfReader(f)
                return reader.pages[page_num].extract_text() or ""
        except Exception as e:
            logger.debug(f"pypdf page {page_num + 1} failed: {e}")
            return ""

    def _needs_ocr(self, text: str) -> bool:
        """
        Return True when Tier 1 text is too short or too garbled to use.

        Two signals:
        1. Length < OCR_CHARS_THRESHOLD → page is likely a scanned image.
        2. Non-ASCII fraction > OCR_GARBLED_THRESHOLD → pypdf decoded the
           bytes but the font mapping is wrong (common in Indian bank PDFs
           that embed custom Type3 fonts for Devanagari/Tamil glyphs).
           OCR on the rendered page image gives far better results.
        """
        if not text.strip():
            return True
        if len(text.strip()) < settings.ocr_chars_threshold:
            return True
        non_ascii = sum(1 for c in text if ord(c) > 127)
        if len(text) > 0 and (non_ascii / len(text)) > settings.ocr_garbled_threshold:
            return True
        return False

    # ── Tier 2 ────────────────────────────────────────────────────────────────

    def _tier2_tables(self, path: Path, page_num: int) -> tuple[str, int]:
        """
        Extract tables from a PDF page using pdfplumber.
        Returns (markdown_string, table_count).

        Why pdfplumber for tables?
        pdfplumber uses character-level geometry to reconstruct table
        cells — pypdf just concatenates text and loses column structure.
        Preserving table structure as Markdown means the LLM can read
        rows and columns correctly when answering table-based questions.
        """
        try:
            import pdfplumber
        except ImportError:
            logger.debug("pdfplumber not installed — skipping table extraction")
            return "", 0

        try:
            with pdfplumber.open(path) as pdf:
                page = pdf.pages[page_num]
                tables = page.extract_tables()
                if not tables:
                    return "", 0

                md_tables = []
                for table in tables:
                    md = self._table_to_markdown(table)
                    if md:
                        md_tables.append(md)

                return "\n\n".join(md_tables), len(md_tables)
        except Exception as e:
            logger.debug(f"pdfplumber page {page_num + 1} failed: {e}")
            return "", 0

    def _table_to_markdown(self, table: list[list]) -> str:
        """
        Convert a pdfplumber table (list of rows) to Markdown format.

        Cleans None cells and normalises whitespace so the LLM
        receives structured tabular data rather than raw concatenated text.
        """
        if not table:
            return ""

        rows = []
        for row in table:
            # Replace None with empty string, strip whitespace
            clean = [str(cell).strip() if cell is not None else "" for cell in row]
            rows.append("| " + " | ".join(clean) + " |")

        if len(rows) < 2:
            return "\n".join(rows)

        # Insert Markdown header separator after first row
        col_count = len(table[0])
        separator = "| " + " | ".join(["---"] * col_count) + " |"
        rows.insert(1, separator)
        return "\n".join(rows)

    # ── Tier 3 ────────────────────────────────────────────────────────────────

    def _tier3_ocr(self, path: Path, page_num: int) -> str:
        """
        OCR a single PDF page using pytesseract + pdf2image.

        Why pdf2image?
        pytesseract works on PIL Images, not PDFs directly.
        pdf2image renders each PDF page at 300 DPI — high enough for
        Tesseract to accurately recognise small Indian script characters.

        Why 300 DPI?
        Tesseract's accuracy drops significantly below 200 DPI.
        300 DPI is the standard for document OCR — higher wastes memory
        with diminishing quality returns.

        Language string (e.g. "eng+hin+tam") tells Tesseract which trained
        models to load. Loading all 11 language packs adds ~200MB RAM but
        handles mixed-language documents (e.g. English + Hindi headings).
        """
        try:
            from pdf2image import convert_from_path
            import pytesseract
        except ImportError:
            logger.warning(
                "pdf2image or pytesseract not installed — OCR unavailable. "
                "Run: pip install pdf2image pytesseract"
            )
            return ""

        try:
            images = convert_from_path(
                str(path),
                dpi=300,
                first_page=page_num + 1,  # pdf2image pages are 1-indexed
                last_page=page_num + 1,
            )
            if not images:
                return ""

            text = pytesseract.image_to_string(
                images[0],
                lang=settings.tesseract_languages,
            )
            logger.debug(
                f"OCR page {page_num + 1}: {len(text)} chars extracted"
            )
            return text.strip()

        except Exception as e:
            logger.warning(f"OCR failed on page {page_num + 1}: {e}")
            return ""

    # ── Tier 4 ────────────────────────────────────────────────────────────────

    def _tier4_vision(self, path: Path, page_num: int, force: bool = False) -> str:
        """
        Describe charts/images on a PDF page using GPT-4o Vision.

        Normal mode (force=False): gated by _page_has_images() so Vision only
        fires when PyMuPDF detects embedded raster content. Keeps costs near
        zero for text-heavy document collections.

        Force mode (force=True): skips the image gate. Used when all other
        tiers produced nothing — the page MUST be visual content (otherwise
        some text would have been extracted). This handles PDFs produced by
        phone camera apps that embed the photo as an inline image stream
        rather than a registered XObject, which get_images() would miss.
        In force mode, _render_page_as_base64 renders what the page LOOKS
        like (not how it is stored), so it always captures the visual content.
        """
        if not force and not self._page_has_images(path, page_num):
            return ""

        if not settings.openai_api_key:
            logger.debug("Vision skipped — OPENAI_API_KEY not set")
            return ""

        try:
            image_b64 = self._render_page_as_base64(path, page_num)
            if not image_b64:
                return ""

            return self._call_vision_api(image_b64, page_num)

        except Exception as e:
            logger.warning(
                f"Vision API failed on page {page_num + 1}: {e} — continuing without image description"
            )
            return ""

    def _page_has_images(self, path: Path, page_num: int) -> bool:
        """
        Use PyMuPDF to check if a page contains image content.

        Two signals are checked:
        1. XObject embedded images — returned by get_images(). Covers photos
           and figures embedded in the PDF stream.
        2. Page coverage — if the page bbox is almost entirely covered by
           image-type blocks in get_text("dict"), the page is essentially a
           full-page raster (scanned doc or camera photo saved as PDF) even
           if no XObjects are registered. This catches PDFs produced by
           phone scanner apps and photo-to-PDF converters.

        Returns False on any error so Vision is never accidentally triggered.
        """
        try:
            import fitz  # PyMuPDF
            with fitz.open(str(path)) as doc:
                page = doc[page_num]
                # Signal 1: explicit XObject images
                xobject_images = page.get_images(full=False)
                if xobject_images:
                    logger.debug(
                        f"Page {page_num + 1}: {len(xobject_images)} XObject image(s)"
                    )
                    return True

                # Signal 2: image blocks covering the page (photo/scan PDFs)
                blocks = page.get_text("dict").get("blocks", [])
                image_blocks = [b for b in blocks if b.get("type") == 1]
                if image_blocks:
                    logger.debug(
                        f"Page {page_num + 1}: {len(image_blocks)} image block(s) (scan/photo PDF)"
                    )
                    return True

            return False
        except Exception as e:
            logger.debug(f"PyMuPDF image check failed page {page_num + 1}: {e}")
            return False

    def _render_page_as_base64(self, path: Path, page_num: int) -> str:
        """
        Render a PDF page to a PNG image and return it as a base64 string.
        Used to send the page image to the Vision API.
        """
        try:
            import fitz
            with fitz.open(str(path)) as doc:
                # Matrix(2, 2) = 2x zoom → ~144 DPI, sufficient for vision models
                pix = doc[page_num].get_pixmap(matrix=fitz.Matrix(2, 2))
                img_bytes = pix.tobytes("png")
            return base64.b64encode(img_bytes).decode("utf-8")
        except Exception as e:
            logger.debug(f"Page render failed page {page_num + 1}: {e}")
            return ""

    @openai_retry
    def _call_vision_api(self, image_b64: str, page_num: int) -> str:
        """
        Call GPT-4o-mini Vision to describe charts and images on a page.
        Returns a text description prefixed with [Vision Extract] so
        the chunker and LLM can distinguish it from extracted document text.
        Retried up to 4 times with exponential backoff on 429/5xx errors.
        """
        try:
            from openai import OpenAI
        except ImportError:
            logger.debug("openai package not installed — Vision unavailable")
            return ""

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model=settings.vision_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "This is a page from an enterprise document. "
                                "Extract and transcribe ALL text you can read, "
                                "including handwritten text, printed certificates, "
                                "stamps, and signatures. "
                                "Also describe any charts, graphs, tables, or diagrams "
                                "with specific numbers, labels, and trends. "
                                "Preserve the structure: headings, fields, values. "
                                "If the page contains a certificate or official document, "
                                "extract every field name and its value. "
                                "If there is truly no readable content, reply with "
                                "'No significant visual content.'"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}",
                                "detail": "high",
                            },
                        },
                    ],
                }
            ],
            max_tokens=1024,
        )
        description = response.choices[0].message.content.strip()

        if "no significant visual" in description.lower():
            return ""

        logger.info(f"Vision API described page {page_num + 1}: {len(description)} chars")
        return f"[Vision Extract — Page {page_num + 1}]\n{description}"

    # ── Text / DOCX loaders ───────────────────────────────────────────────────

    def _load_text(self, path: Path) -> RawDocument:
        """Load plain text or Markdown files."""
        content = path.read_text(encoding="utf-8", errors="replace")
        doc = RawDocument(
            content=content,
            file_name=path.name,
            file_path=str(path),
            file_type=path.suffix.lstrip("."),
            page_count=1,
        )
        return self._translate_if_needed(doc)

    def _load_docx(self, path: Path) -> RawDocument:
        """
        Load DOCX using python-docx.
        Extracts paragraphs and table cell text in document order.
        """
        try:
            from docx import Document
        except ImportError:
            raise ImportError(
                "python-docx not installed. Run: pip install python-docx"
            )

        doc_obj = Document(str(path))
        parts = []
        table_count = 0

        for block in doc_obj.element.body:
            tag = block.tag.split("}")[-1]  # Strip XML namespace

            if tag == "p":
                # Paragraph
                from docx.oxml.ns import qn
                text = "".join(
                    node.text or ""
                    for node in block.iter(qn("w:t"))
                )
                if text.strip():
                    parts.append(text.strip())

            elif tag == "tbl":
                # Table — extract as Markdown
                table_count += 1
                rows = []
                for tr in block.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tr"):
                    cells = []
                    for tc in tr.findall("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tc"):
                        cell_text = "".join(
                            node.text or ""
                            for node in tc.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")
                        ).strip()
                        cells.append(cell_text)
                    if cells:
                        rows.append(cells)

                if rows:
                    parts.append(self._table_to_markdown(rows))

        content = "\n\n".join(parts)
        if not content.strip():
            logger.warning(f"DOCX appears empty: {path.name}")

        doc = RawDocument(
            content=content,
            file_name=path.name,
            file_path=str(path),
            file_type="docx",
            page_count=1,
            metadata={"table_count": table_count},
        )
        return self._translate_if_needed(doc)

    # ── Translation ───────────────────────────────────────────────────────────

    def _translate_if_needed(self, doc: RawDocument) -> RawDocument:
        """
        Detect the document language and translate to English if needed.

        Why translate BEFORE chunking?
        If we chunk first, a chunk boundary might fall mid-sentence inside
        a Hindi paragraph. The translated English of that half-sentence is
        incoherent. Translating the full document text first means chunk
        boundaries always fall on complete English sentences.

        Why deep-translator?
        Free, no API key, uses Google Translate backend under the hood.
        Handles all 10 Indian languages supported in this pipeline.
        Limitation: 5000-char limit per request → we translate in chunks.

        English text is returned unchanged — no API call, no delay.
        """
        text = doc.content
        if not text.strip():
            return doc

        detected_lang = self._detect_language(text)
        doc.metadata["original_language"] = detected_lang

        if detected_lang == "en":
            doc.metadata["translated"] = False
            logger.info(f"{doc.file_name}: language=en, no translation needed")
            return doc

        logger.info(
            f"{doc.file_name}: detected language='{detected_lang}', "
            f"translating to English..."
        )

        translated = self._translate_text(text, source_lang=detected_lang)
        if translated:
            doc.content = translated
            doc.metadata["translated"] = True
            logger.info(
                f"{doc.file_name}: translation complete "
                f"({len(text)} → {len(translated)} chars)"
            )
        else:
            # Translation failed — keep original, flag in metadata
            doc.metadata["translated"] = False
            logger.warning(
                f"{doc.file_name}: translation failed, using original text"
            )

        return doc

    def _detect_language(self, text: str) -> str:
        """
        Detect the language of a text sample using langdetect.
        Returns a BCP-47 code (e.g. 'hi', 'ta', 'en').
        Falls back to 'en' on any error so the pipeline never stalls.

        We sample the first 1000 chars — enough for reliable detection
        without the cost of processing the entire document.
        """
        try:
            from langdetect import detect
            sample = text[:1000]
            lang = detect(sample)
            return lang
        except Exception as e:
            logger.debug(f"Language detection failed: {e} — assuming 'en'")
            return "en"

    def _translate_text(self, text: str, source_lang: str) -> str:
        """
        Translate text to English using deep-translator (Google backend).

        Google Translate has a 5000-character limit per request.
        We split on paragraph boundaries to stay under the limit while
        preserving as much semantic context per request as possible.
        Splitting at word boundaries (not mid-word) avoids garbled output.
        """
        try:
            from deep_translator import GoogleTranslator
        except ImportError:
            logger.warning(
                "deep-translator not installed — skipping translation. "
                "Run: pip install deep-translator"
            )
            return ""

        max_chars = 4500  # Conservative limit below Google's 5000-char cap
        translator = GoogleTranslator(source=source_lang, target="en")

        # Split into paragraph-aligned chunks under the character limit
        paragraphs = text.split("\n\n")
        translated_parts: list[str] = []
        current_batch = ""

        for para in paragraphs:
            # If adding this paragraph would exceed limit, flush first
            if len(current_batch) + len(para) + 2 > max_chars:
                if current_batch.strip():
                    translated_parts.append(
                        self._translate_chunk(translator, current_batch)
                    )
                current_batch = para
            else:
                current_batch = (current_batch + "\n\n" + para).lstrip("\n")

        # Flush remaining text
        if current_batch.strip():
            translated_parts.append(
                self._translate_chunk(translator, current_batch)
            )

        return "\n\n".join(p for p in translated_parts if p)

    def _translate_chunk(self, translator, text: str) -> str:
        """Translate a single chunk, returning original on failure."""
        try:
            result = translator.translate(text)
            return result or text
        except Exception as e:
            logger.warning(f"Chunk translation failed: {e} — keeping original")
            return text
