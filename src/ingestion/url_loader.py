"""
url_loader.py — Load and convert web pages into RawDocument for ingestion.

Fetch a URL, strip HTML boilerplate, convert to clean Markdown-like text,
then hand off to the standard ingestion pipeline (chunker → embedder → store).

Pipeline:
    URL → requests (HTTP GET) → BeautifulSoup (DOM cleanup)
        → html2text (HTML→Markdown) → RawDocument

Why html2text instead of raw text?
- Preserves headings (# H1, ## H2) → chunker's header-first separators work
- Preserves table structure → table stitching remains valid
- Strips nav/footer/script noise → fewer irrelevant chunks
- Output is human-readable for debugging

Error handling:
- Network timeout: 30 s (configurable)
- Non-200 status: raises ValueError with status code
- Non-HTML content-type: raises ValueError
- Parse failure: propagates exception with URL in message

INTERVIEW TALKING POINT:
"URL ingestion uses the same downstream pipeline as PDF upload.
The URL loader is just another document source that produces a
RawDocument. This is the Open/Closed Principle: the ingestion
pipeline is closed for modification but open for extension —
adding a new source only requires writing a new loader."
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


@dataclass
class RawDocument:
    """Minimal document DTO consumed by the ingestion pipeline."""
    content: str
    source_name: str
    metadata: dict


def load_url(
    url: str,
    timeout: int = 30,
    user_agent: str = "EnterpriseDocQA/1.0",
) -> RawDocument:
    """
    Fetch a URL and return its text content as a RawDocument.

    Args:
        url:        HTTP/HTTPS URL to fetch.
        timeout:    Request timeout in seconds.
        user_agent: UA string sent in the request header.

    Returns:
        RawDocument with Markdown-converted body text.

    Raises:
        ValueError: Bad status code or non-HTML content.
        ImportError: beautifulsoup4 / html2text not installed.
        requests.RequestException: Network error.
    """
    try:
        import requests
    except ImportError as exc:
        raise ImportError("requests is not installed. Run: pip install requests") from exc

    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise ImportError(
            "beautifulsoup4 is not installed. Run: pip install beautifulsoup4 lxml"
        ) from exc

    try:
        import html2text as h2t
    except ImportError as exc:
        raise ImportError(
            "html2text is not installed. Run: pip install html2text"
        ) from exc

    logger.info("URL loader: fetching %s", url)

    resp = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": user_agent},
        allow_redirects=True,
    )

    if resp.status_code != 200:
        raise ValueError(
            f"URL fetch failed: HTTP {resp.status_code} for {url}"
        )

    content_type = resp.headers.get("Content-Type", "")
    if "text/html" not in content_type and "application/xhtml" not in content_type:
        raise ValueError(
            f"URL returned non-HTML content-type '{content_type}' for {url}. "
            "Only HTML pages are supported."
        )

    # ── DOM cleanup ───────────────────────────────────────────────────────────
    soup = BeautifulSoup(resp.text, "lxml")

    # Remove noise elements: scripts, styles, navigation, ads, footers
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "form", "noscript", "iframe", "figure"]):
        tag.decompose()

    # Extract main content: prefer <main>, <article>, then <body>
    main = soup.find("main") or soup.find("article") or soup.find("body")
    html_body = str(main) if main else resp.text

    # ── HTML → Markdown ───────────────────────────────────────────────────────
    converter = h2t.HTML2Text()
    converter.ignore_links = False
    converter.ignore_images = True
    converter.ignore_tables = False
    converter.body_width = 0          # no line wrapping
    converter.unicode_snob = True
    converter.mark_code = True

    text = converter.handle(html_body)

    # Collapse excessive blank lines (> 2 consecutive)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    logger.info(
        "URL loader: %s → %d chars of text",
        url, len(text),
    )

    # Derive a human-readable source name from the URL
    parsed = urlparse(url)
    source_name = parsed.netloc + parsed.path.rstrip("/")

    return RawDocument(
        content=text,
        source_name=source_name,
        metadata={
            "source": source_name,
            "source_url": url,
            "file_type": "url",
            "domain": parsed.netloc,
        },
    )
