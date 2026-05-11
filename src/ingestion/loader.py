"""
loader.py — Document loading layer with tiered PDF extraction and translation.

Extraction tiers for PDF pages (applied per-page, in order):

  Tier 1 — pypdf digital text extraction (fast, no dependencies)
    ↓ if text < OCR_CHARS_THRESHOLD chars/page OR >30% non-ASCII (garbled)
  Tier 2 — pdfplumber table extraction (appended to any Tier 1 text)
    ↓ always runs after Tier 1 if tables present
  Tier 3 — Surya OCR (primary) → Tesseract (fallback) for scanned pages
    ↓ only for pages that failed Tier 1 quality check
  Tier 4 — GPT-4o Vision (for pages with embedded images/charts)
    ↓ only when PyMuPDF confirms image pixels exist on that page

Translation pipeline (runs after all extraction, before returning):
  Unicode script detection → instant Indian language ID (no ML)
  langdetect → non-Indian scripts + Devanagari disambiguation
  IndicTrans2 (primary) / Google Translate (fallback) → English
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
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.core.config import get_settings
from src.core.logger import get_logger
from src.core.retry import openai_retry

logger = get_logger(__name__)
settings = get_settings()


# ── Indian script detection constants ─────────────────────────────────────────
# Each Indian script maps uniquely to one language in Unicode — no ML needed.
# Devanagari covers Hindi, Marathi, Nepali; langdetect disambiguates those.
_INDIC_SCRIPT_MAP: list[tuple[int, int, str]] = [
    (0x0900, 0x097F, "hi"),   # Devanagari → Hindi (may be mr/ne, refined below)
    (0x0980, 0x09FF, "bn"),   # Bengali
    (0x0A00, 0x0A7F, "pa"),   # Gurmukhi → Punjabi
    (0x0A80, 0x0AFF, "gu"),   # Gujarati
    (0x0B00, 0x0B7F, "or"),   # Odia
    (0x0B80, 0x0BFF, "ta"),   # Tamil
    (0x0C00, 0x0C7F, "te"),   # Telugu
    (0x0C80, 0x0CFF, "kn"),   # Kannada
    (0x0D00, 0x0D7F, "ml"),   # Malayalam
]

# FLORES-200 codes used by IndicTrans2 (indic → English direction)
_LANG_TO_FLORES: dict[str, str] = {
    "hi": "hin_Deva", "mr": "mar_Deva", "ne": "npi_Deva",
    "bn": "ben_Beng", "pa": "pan_Guru", "gu": "guj_Gujr",
    "or": "ory_Orya", "ta": "tam_Taml", "te": "tel_Telu",
    "kn": "kan_Knda", "ml": "mal_Mlym",
}

# Surya language codes (ISO 639-1) for recognition model
_SURYA_LANGS: list[str] = ["en", "hi", "ta", "te", "ml", "kn", "bn", "mr", "gu", "pa", "or"]

# Sentinel — marks that a model load was attempted and failed; don't retry.
_LOAD_FAILED = object()

# ── Thread-safety locks for parallel page processing ─────────────────────────
_vision_lock = threading.Lock()         # guards _vision_pages_used counter
_surya_load_lock = threading.Lock()     # prevents concurrent Surya model init
_indictrans2_load_lock = threading.Lock()  # prevents concurrent IT2 model init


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

    # ── Class-level model caches (shared across all instances / documents) ─────
    # None = not yet loaded; _LOAD_FAILED = tried and failed (don't retry);
    # anything else = the loaded model object.
    _surya_det_model = None
    _surya_det_processor = None
    _surya_rec_model = None
    _surya_rec_processor = None
    _indictrans2_model = None
    _indictrans2_tokenizer = None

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
        self._vision_pages_used = 0  # reset per-document Vision page counter
        try:
            import pypdf
        except ImportError:
            raise ImportError("pypdf not installed. Run: pip install pypdf")

        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            page_count = len(reader.pages)

        # ── Parallel page extraction ──────────────────────────────────────────
        # ThreadPoolExecutor parallelises Vision API calls (I/O bound) and
        # Tesseract subprocess calls. Surya and the GIL still serialise
        # model inference, but Vision latency (2-5s/page) is the bottleneck
        # for image-heavy documents. Cap workers at 4 to avoid rate limits.
        max_workers = min(4, page_count)
        results: dict[int, tuple[str, int]] = {}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._extract_page, path, pn, page_count): pn
                for pn in range(page_count)
            }
            for future in as_completed(futures):
                pn = futures[future]
                try:
                    results[pn] = future.result()
                except Exception as e:
                    logger.error(f"{path.name} page {pn + 1}: extraction failed — {e}")
                    results[pn] = ("", 0)

        # Reassemble in page order
        page_texts: list[str] = []
        total_tables = 0
        for pn in sorted(results):
            text, tables = results[pn]
            total_tables += tables
            if text.strip():
                page_texts.append(text)

        # Stitch tables that were split across page boundaries
        page_texts = self._stitch_tables(page_texts)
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

    def _stitch_tables(self, page_texts: list[str]) -> list[str]:
        """
        Merge Markdown tables that were split across page boundaries.

        Heuristic: when page N ends with a table data row (`| ... |`) and
        page N+1 immediately starts with another data row (not a header
        separator `| --- |`), they belong to the same table. The page break
        was inserted mid-table by the PDF renderer; removing it restores the
        correct structure so the LLM sees a complete table in one chunk.

        Pages are merged in-place and the list is shortened. Multiple
        consecutive continuations are handled by repeated passes through
        the while loop.
        """
        if len(page_texts) < 2:
            return page_texts

        result = list(page_texts)
        i = 0
        while i < len(result) - 1:
            last_line = result[i].rstrip().split("\n")[-1].strip()
            first_lines = [l.strip() for l in result[i + 1].lstrip().split("\n") if l.strip()]
            first_line = first_lines[0] if first_lines else ""

            last_is_row = last_line.startswith("|") and last_line.endswith("|")
            first_is_row = first_line.startswith("|") and first_line.endswith("|")
            first_is_separator = "---" in first_line and first_is_row

            if last_is_row and first_is_row and not first_is_separator:
                result[i] = result[i].rstrip() + "\n" + result[i + 1].lstrip()
                result.pop(i + 1)
                logger.debug(f"Stitched table continuation at page-text index {i}")
            else:
                i += 1

        return result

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
            # Configure Docling to use Tesseract with Indian language packs
            # instead of the default EasyOCR backend. Tesseract is already
            # installed in the container with all 11 Indian script models.
            try:
                from docling.datamodel.pipeline_options import (
                    PdfPipelineOptions,
                    TesseractCliOcrOptions,
                )
                from docling.document_converter import InputFormat, PdfFormatOption

                _ocr_langs = ["eng", "hin", "tam", "tel", "mal", "kan",
                               "ben", "mar", "guj", "pan", "ori"]
                _opts = PdfPipelineOptions()
                _opts.do_ocr = True
                _opts.ocr_options = TesseractCliOcrOptions(lang=_ocr_langs)
                converter = DocumentConverter(
                    format_options={
                        InputFormat.PDF: PdfFormatOption(pipeline_options=_opts)
                    }
                )
                logger.debug(f"{path.name}: Docling using Tesseract OCR backend")
            except Exception:
                converter = DocumentConverter()  # fallback to Docling defaults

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

        # ── Tier 4: Vision routing ────────────────────────────────────────────
        # Handwriting heuristic: OCR attempted but returned < 50 chars AND the
        # page contains image content → almost certainly handwritten. Route to
        # handwriting-specific Vision prompt (better at cursive transcription).
        all_empty = not base_text.strip() and not table_md.strip()
        possibly_handwritten = (
            not all_empty
            and needs_ocr
            and len(base_text.strip()) < 50
            and self._page_has_images(path, page_num)
        )

        if all_empty:
            logger.info(
                f"{path.name} p{page_num + 1}/{page_count}: "
                "all tiers empty → forcing Vision (handwriting/inline-image mode)"
            )
            vision_text = self._tier4_vision(path, page_num, force=True, handwriting=True)
        elif possibly_handwritten:
            logger.info(
                f"{path.name} p{page_num + 1}/{page_count}: "
                "sparse OCR + image content → handwriting Vision"
            )
            vision_text = self._tier4_vision(path, page_num, force=True, handwriting=True)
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
        OCR dispatcher: Surya (primary) → Tesseract (fallback).

        Renders the page once at 300 DPI via pdf2image, then tries:
        1. Surya — transformer-based OCR, significantly better on Indian scripts
           and complex layouts. Models cached after first load (~500MB).
        2. Tesseract — rule-based OCR, lighter, works offline without HuggingFace.
           Still available as a reliable fallback when Surya is not installed.
        """
        try:
            from pdf2image import convert_from_path
        except ImportError:
            logger.warning("pdf2image not installed — OCR unavailable")
            return ""

        try:
            images = convert_from_path(
                str(path),
                dpi=300,
                first_page=page_num + 1,
                last_page=page_num + 1,
            )
        except Exception as e:
            logger.warning(f"PDF render failed for OCR (page {page_num + 1}): {e}")
            return ""

        if not images:
            return ""
        pil_image = images[0]

        surya_text = self._tier3_surya(pil_image, page_num)
        if surya_text.strip():
            return surya_text

        return self._tier3_tesseract(pil_image, page_num)

    def _tier3_surya(self, pil_image, page_num: int) -> str:
        """
        OCR using Surya (Datalab.to). Transformer-based, handles 90+ languages
        including all Indian scripts with much higher accuracy than Tesseract.
        Models are downloaded from HuggingFace on first use and cached.
        Returns "" on import error or model failure so Tesseract takes over.
        """
        try:
            from surya.ocr import run_ocr
            from surya.model.detection.model import (
                load_model as load_det_model,
                load_processor as load_det_processor,
            )
            from surya.model.recognition.model import load_model as load_rec_model
            from surya.model.recognition.processor import load_processor as load_rec_processor
        except ImportError:
            logger.debug("surya-ocr not installed — using Tesseract fallback")
            return ""

        # Load models once; lock prevents concurrent loads under parallel page processing.
        with _surya_load_lock:
            if DocumentLoader._surya_det_model is None:
                try:
                    logger.info("Loading Surya OCR models (first use — downloading from HuggingFace)…")
                    DocumentLoader._surya_det_processor = load_det_processor()
                    DocumentLoader._surya_det_model = load_det_model()
                    DocumentLoader._surya_rec_model = load_rec_model()
                    DocumentLoader._surya_rec_processor = load_rec_processor()
                    logger.info("Surya OCR models loaded.")
                except Exception as e:
                    logger.warning(f"Surya model load failed: {e} — disabling Surya for this session")
                    DocumentLoader._surya_det_model = _LOAD_FAILED

        if DocumentLoader._surya_det_model is _LOAD_FAILED:
            return ""

        try:
            predictions = run_ocr(
                [pil_image],
                [_SURYA_LANGS],
                DocumentLoader._surya_det_model,
                DocumentLoader._surya_det_processor,
                DocumentLoader._surya_rec_model,
                DocumentLoader._surya_rec_processor,
            )
            if not predictions or not predictions[0].text_lines:
                return ""
            text = "\n".join(line.text for line in predictions[0].text_lines)
            logger.debug(f"Surya OCR page {page_num + 1}: {len(text)} chars")
            return text.strip()
        except Exception as e:
            logger.warning(f"Surya OCR failed page {page_num + 1}: {e} — falling back to Tesseract")
            return ""

    def _tier3_tesseract(self, pil_image, page_num: int) -> str:
        """
        OCR using pytesseract (Tesseract). Fallback when Surya is unavailable
        or fails. Requires tesseract-ocr system packages (installed in Dockerfile).
        Language string loads all 11 Indian script packs simultaneously.
        """
        try:
            import pytesseract
        except ImportError:
            logger.warning("pytesseract not installed — OCR unavailable")
            return ""

        try:
            text = pytesseract.image_to_string(pil_image, lang=settings.tesseract_languages)
            logger.debug(f"Tesseract OCR page {page_num + 1}: {len(text)} chars")
            return text.strip()
        except Exception as e:
            logger.warning(f"Tesseract OCR failed page {page_num + 1}: {e}")
            return ""

    # ── Tier 4 ────────────────────────────────────────────────────────────────

    def _tier4_vision(
        self, path: Path, page_num: int, force: bool = False, handwriting: bool = False
    ) -> str:
        """
        Describe charts/images on a PDF page using GPT-4o Vision.

        force=True: skips the image gate (caller already confirmed visual content).
        handwriting=True: routes to the handwriting-specialised prompt instead
            of the general chart/text extraction prompt.
        """
        if not force and not self._page_has_images(path, page_num):
            return ""

        # Thread-safe vision counter (parallel page processing uses threads).
        with _vision_lock:
            vision_used = getattr(self, "_vision_pages_used", 0)
            if vision_used >= settings.max_vision_pages:
                logger.info(
                    f"{path.name} p{page_num + 1}: Vision cap ({settings.max_vision_pages} pages) reached — skipping"
                )
                return ""
            self._vision_pages_used = vision_used + 1

        if not settings.openai_api_key:
            logger.debug("Vision skipped — OPENAI_API_KEY not set")
            return ""

        try:
            image_b64 = self._render_page_as_base64(path, page_num)
            if not image_b64:
                return ""

            if handwriting:
                return self._call_vision_handwriting_api(image_b64, page_num)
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
        GPT-4o Vision extraction for charts, tables, and mixed visual content.

        Prompt upgraded (Phase C) to extract chart data values explicitly
        rather than only describing them in prose — critical for numerical
        Q&A ("What was Q3 revenue?"). Tables are reproduced as Markdown so
        the LLM sees structured rows and columns, not linearised cell text.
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
                                "This is a page from an enterprise document. Extract everything:\n"
                                "1. ALL visible text (printed and handwritten)\n"
                                "2. Charts/graphs: state the chart type, then list EVERY data point "
                                "with its exact label and value (e.g. 'Q1: ₹42L, Q2: ₹55L, Q3: ₹68L')\n"
                                "3. Tables: reproduce as Markdown (| col | col |)\n"
                                "4. Diagrams/flowcharts: describe structure and label all components\n"
                                "5. Certificates/stamps/seals: extract every field name and its value\n"
                                "Be precise with numbers, percentages, currency, dates, and units. "
                                "If the page has truly no readable content, reply with "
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

    @openai_retry
    def _call_vision_handwriting_api(self, image_b64: str, page_num: int) -> str:
        """
        GPT-4o Vision specialised for handwritten content.

        Used when Surya+Tesseract returned very little text but the page
        has confirmed image content — indicating handwriting, cursive notes,
        hand-drawn diagrams, or hybrid print+handwriting forms.
        """
        try:
            from openai import OpenAI
        except ImportError:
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
                                "This page likely contains handwritten content. Transcribe carefully:\n"
                                "1. ALL handwritten text, preserving paragraph and line structure\n"
                                "2. Dates, names, and signatures — transcribe exactly as written\n"
                                "3. Form fields: include the printed label AND its handwritten value "
                                "(e.g. 'Name: राम कुमार, Date: 15/03/2024')\n"
                                "4. Numbers, calculations, and amounts\n"
                                "5. Any printed text or rubber stamps alongside the handwriting\n"
                                "Mark illegible words as [unclear]. "
                                "If no handwriting or text is visible, reply with "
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

        logger.info(f"Handwriting Vision transcribed page {page_num + 1}: {len(description)} chars")
        return f"[Handwriting Extract — Page {page_num + 1}]\n{description}"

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

        # Extract and describe embedded images (diagrams, charts, photos) via Vision
        image_descriptions = self._extract_docx_images(doc_obj, path.name)
        if image_descriptions:
            content = (content + "\n\n" + "\n\n".join(image_descriptions)).strip()

        doc = RawDocument(
            content=content,
            file_name=path.name,
            file_path=str(path),
            file_type="docx",
            page_count=1,
            metadata={"table_count": table_count},
        )
        return self._translate_if_needed(doc)

    def _extract_docx_images(self, doc_obj, file_name: str) -> list[str]:
        """
        Iterate DOCX relationship parts and call Vision on each embedded image.

        python-docx stores images as ImagePart objects inside the package OPC
        structure. Each image is accessible via doc_obj.part.rels — a dict of
        {rId: relationship}. The blob (raw bytes) + content_type live on the
        target part, so no disk I/O is needed.

        Returns a list of Vision description strings (one per image).
        Empty list when Vision is disabled or no images are found.
        """
        if not settings.openai_api_key:
            return []

        descriptions: list[str] = []
        try:
            from docx.parts.image import ImagePart
        except ImportError:
            return []

        seen_blobs: set[int] = set()  # deduplicate by content hash
        for rel in doc_obj.part.rels.values():
            try:
                if not isinstance(rel.target_part, ImagePart):
                    continue
                img_part = rel.target_part
                blob: bytes = img_part.blob
                blob_id = hash(blob)
                if blob_id in seen_blobs:
                    continue
                seen_blobs.add(blob_id)

                content_type: str = img_part.content_type  # e.g. "image/jpeg"
                img_idx = len(descriptions)
                desc = self._describe_image_bytes(
                    blob, content_type, label=f"{file_name} image {img_idx + 1}"
                )
                if desc:
                    descriptions.append(desc)
            except Exception as e:
                logger.debug(f"DOCX image rel extraction failed: {e}")

        if descriptions:
            logger.info(f"{file_name}: extracted {len(descriptions)} embedded image(s) via Vision")
        return descriptions

    def _describe_image_bytes(self, blob: bytes, content_type: str, label: str) -> str:
        """
        Send raw image bytes to GPT-4o Vision and return a text description.
        Used for embedded images in DOCX files (not PDF page renders).
        """
        try:
            from openai import OpenAI
        except ImportError:
            return ""

        try:
            image_b64 = base64.b64encode(blob).decode("utf-8")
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
                                    "This is an embedded image from an enterprise document. "
                                    "Extract and transcribe ALL text you can read. "
                                    "Describe any charts, graphs, tables, or diagrams "
                                    "with specific numbers, labels, and trends. "
                                    "If there is truly no readable content, reply with "
                                    "'No significant visual content.'"
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{content_type};base64,{image_b64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ],
                max_tokens=1024,
            )
            desc = response.choices[0].message.content.strip()
            if "no significant visual" in desc.lower():
                return ""
            logger.info(f"Vision described '{label}': {len(desc)} chars")
            return f"[Vision Extract — {label}]\n{desc}"
        except Exception as e:
            logger.warning(f"Vision API failed for '{label}': {e}")
            return ""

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
        Two-stage language detection:
        1. Unicode script detection — instant, zero dependencies, perfect for
           Indian scripts (each script block uniquely identifies a language
           except Devanagari which covers Hindi/Marathi/Nepali).
        2. langdetect fallback — for Latin-script languages and to disambiguate
           Devanagari (hi vs mr vs ne). Samples from beginning + middle + end
           so an English header doesn't mask a Hindi body.
        """
        # Stage 1: Indian script detection via Unicode ranges
        script_lang = self._detect_indic_script(text)
        if script_lang and script_lang != "hi":
            # Non-Devanagari Indian script → unambiguous (Tamil, Telugu, etc.)
            return script_lang

        # Stage 2: langdetect for everything else + Devanagari disambiguation
        try:
            from langdetect import detect, DetectorFactory
            DetectorFactory.seed = 0
            n = len(text)
            if n <= 3000:
                sample = text
            else:
                chunk = 1000
                mid = n // 2
                sample = (
                    text[:chunk] + " "
                    + text[mid : mid + chunk] + " "
                    + text[-chunk:]
                )
            lang = detect(sample)
            # If script detection found Devanagari but langdetect says something
            # unrelated (often happens with short mixed docs), trust the script.
            if script_lang == "hi" and lang not in ("hi", "mr", "ne", "sa"):
                return "hi"
            return lang
        except Exception as e:
            logger.debug(f"Language detection failed: {e} — assuming 'en'")
            return script_lang or "en"

    def _detect_indic_script(self, text: str) -> str:
        """
        Count characters by Unicode script block. Return the BCP-47 code
        for the dominant Indian script if it covers ≥5% of the text,
        otherwise return "" (text is primarily non-Indian script).

        5% threshold: handles forms/documents that mix English headers with
        Indian-script body content without false-triggering on a few loanwords.
        """
        if not text:
            return ""
        total = len(text)
        counts: dict[str, int] = {}
        for ch in text:
            cp = ord(ch)
            for lo, hi, lang in _INDIC_SCRIPT_MAP:
                if lo <= cp <= hi:
                    counts[lang] = counts.get(lang, 0) + 1
                    break
        if not counts:
            return ""
        dominant, count = max(counts.items(), key=lambda kv: kv[1])
        return dominant if count / total >= 0.05 else ""

    def _translate_text(self, text: str, source_lang: str) -> str:
        """
        Translation dispatcher: IndicTrans2 (primary) → Google Translate (fallback).

        IndicTrans2 (AI4Bharat) provides much higher quality for all 22 Indian
        scheduled languages. Model (~1.2GB) is downloaded from HuggingFace on
        first use and cached. Falls back to Google Translate if not installed,
        not downloaded, or for languages outside IndicTrans2's coverage.
        """
        flores_code = _LANG_TO_FLORES.get(source_lang)
        if flores_code:
            result = self._translate_indictrans2(text, flores_code)
            if result:
                return result

        return self._translate_google(text, source_lang)

    def _translate_indictrans2(self, text: str, src_flores: str) -> str:
        """
        Translate Indian-language text to English using IndicTrans2
        (model: ai4bharat/indictrans2-indic-en-1B via HuggingFace transformers).

        Uses FLORES-200 language codes (e.g. "hin_Deva") as required by the
        model's tokenizer. Splits on paragraphs to stay within the 256-token
        limit per inference call. Model is cached after first load.
        Returns "" on any error so Google Translate fallback kicks in.
        """
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError:
            return ""

        model_name = "ai4bharat/indictrans2-indic-en-1B"

        with _indictrans2_load_lock:
            if DocumentLoader._indictrans2_tokenizer is None:
                try:
                    logger.info(
                        "Loading IndicTrans2 model (first use — ~1.2GB download from HuggingFace)…"
                    )
                    DocumentLoader._indictrans2_tokenizer = AutoTokenizer.from_pretrained(
                        model_name, trust_remote_code=True
                    )
                    DocumentLoader._indictrans2_model = AutoModelForSeq2SeqLM.from_pretrained(
                        model_name, trust_remote_code=True
                    )
                    logger.info("IndicTrans2 model loaded.")
                except Exception as e:
                    logger.warning(
                        f"IndicTrans2 model load failed: {e} — using Google Translate fallback"
                    )
                    DocumentLoader._indictrans2_tokenizer = _LOAD_FAILED

        if DocumentLoader._indictrans2_tokenizer is _LOAD_FAILED:
            return ""

        tokenizer = DocumentLoader._indictrans2_tokenizer
        model = DocumentLoader._indictrans2_model

        try:
            tokenizer.src_lang = src_flores
            # Resolve the forced BOS token for English output
            try:
                eng_bos = tokenizer.lang_code_to_id["eng_Latn"]
            except (AttributeError, KeyError):
                eng_bos = tokenizer.convert_tokens_to_ids("eng_Latn")

            paragraphs = text.split("\n\n")
            translated_parts: list[str] = []
            batch = ""

            for para in paragraphs:
                if len(batch) + len(para) + 2 > 1500:
                    if batch.strip():
                        translated_parts.append(
                            self._call_indictrans2_chunk(tokenizer, model, batch, eng_bos)
                        )
                    batch = para
                else:
                    batch = (batch + "\n\n" + para).lstrip("\n")

            if batch.strip():
                translated_parts.append(
                    self._call_indictrans2_chunk(tokenizer, model, batch, eng_bos)
                )

            return "\n\n".join(p for p in translated_parts if p)
        except Exception as e:
            logger.warning(f"IndicTrans2 translation failed: {e} — falling back to Google Translate")
            return ""

    def _call_indictrans2_chunk(self, tokenizer, model, text: str, eng_bos: int) -> str:
        """Translate a single text chunk via IndicTrans2, return original on failure."""
        try:
            import torch
            inputs = tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    num_beams=4,
                    max_length=512,
                    forced_bos_token_id=eng_bos,
                )
            results = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            return results[0] if results else text
        except Exception as e:
            logger.warning(f"IndicTrans2 chunk failed: {e}")
            return text

    def _translate_google(self, text: str, source_lang: str) -> str:
        """
        Translate text to English using deep-translator (Google backend).
        Fallback when IndicTrans2 is unavailable or the language is outside
        its coverage. Splits on paragraph boundaries to stay under the
        Google Translate 5000-character limit per request.
        """
        try:
            from deep_translator import GoogleTranslator
        except ImportError:
            logger.warning("deep-translator not installed — skipping translation")
            return ""

        max_chars = 4500
        translator = GoogleTranslator(source=source_lang, target="en")
        paragraphs = text.split("\n\n")
        translated_parts: list[str] = []
        current_batch = ""

        for para in paragraphs:
            if len(current_batch) + len(para) + 2 > max_chars:
                if current_batch.strip():
                    translated_parts.append(self._translate_chunk(translator, current_batch))
                current_batch = para
            else:
                current_batch = (current_batch + "\n\n" + para).lstrip("\n")

        if current_batch.strip():
            translated_parts.append(self._translate_chunk(translator, current_batch))

        return "\n\n".join(p for p in translated_parts if p)

    def _translate_chunk(self, translator, text: str) -> str:
        """Translate a single chunk, returning original on failure."""
        try:
            result = translator.translate(text)
            return result or text
        except Exception as e:
            logger.warning(f"Chunk translation failed: {e} — keeping original")
            return text
