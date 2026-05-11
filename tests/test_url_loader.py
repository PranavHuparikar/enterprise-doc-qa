"""Tests for url_loader.py — web page fetching and HTML→text conversion."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


class TestLoadUrl:

    def _mock_response(self, text: str, status: int = 200, content_type: str = "text/html"):
        resp = MagicMock()
        resp.status_code = status
        resp.text = text
        resp.headers = {"Content-Type": content_type}
        resp.raise_for_status = MagicMock()
        if status >= 400:
            import requests
            resp.raise_for_status.side_effect = requests.HTTPError(f"{status}")
        return resp

    def test_basic_html_returns_raw_document(self):
        """Valid HTML page should return a RawDocument with content."""
        from src.ingestion.url_loader import load_url

        html = "<html><body><h1>Test</h1><p>Hello world.</p></body></html>"
        with patch("requests.get", return_value=self._mock_response(html)):
            doc = load_url("https://example.com/page")

        assert doc.content
        assert "hello world" in doc.content.lower() or "Hello world" in doc.content
        assert doc.source_name == "example.com/page"

    def test_source_name_strips_scheme(self):
        """source_name should be the URL without https:// prefix."""
        from src.ingestion.url_loader import load_url

        html = "<html><body><p>Content</p></body></html>"
        with patch("requests.get", return_value=self._mock_response(html)):
            doc = load_url("https://docs.python.org/3/library/os.html")

        assert not doc.source_name.startswith("http")
        assert "docs.python.org" in doc.source_name

    def test_non_html_content_type_raises(self):
        """Non-HTML content type (e.g. PDF) should raise ValueError."""
        from src.ingestion.url_loader import load_url

        with patch("requests.get", return_value=self._mock_response(
            b"%PDF-1.4", content_type="application/pdf"
        )):
            with pytest.raises((ValueError, Exception)):
                load_url("https://example.com/file.pdf")

    def test_network_timeout_raises(self):
        """Network timeout should propagate as an exception."""
        import requests as req_lib
        from src.ingestion.url_loader import load_url

        with patch("requests.get", side_effect=req_lib.Timeout("timed out")):
            with pytest.raises(Exception):
                load_url("https://example.com/slow")

    def test_metadata_contains_url(self):
        """Returned document metadata should contain the original URL."""
        from src.ingestion.url_loader import load_url

        html = "<html><body><p>Some content here.</p></body></html>"
        url = "https://example.com/article"
        with patch("requests.get", return_value=self._mock_response(html)):
            doc = load_url(url)

        assert doc.metadata.get("url") == url or url in str(doc.metadata)

    def test_html_headings_preserved_in_output(self):
        """Headings in HTML should appear in the converted text."""
        from src.ingestion.url_loader import load_url

        html = """
        <html><body>
          <h1>Main Heading</h1>
          <h2>Sub Heading</h2>
          <p>Body text here.</p>
        </body></html>
        """
        with patch("requests.get", return_value=self._mock_response(html)):
            doc = load_url("https://example.com")

        assert "Main Heading" in doc.content or "main heading" in doc.content.lower()

    def test_script_and_style_tags_stripped(self):
        """JavaScript and CSS should not appear in the output."""
        from src.ingestion.url_loader import load_url

        html = """
        <html>
          <head><style>body { color: red; }</style></head>
          <body>
            <script>alert('xss')</script>
            <p>Clean content.</p>
          </body>
        </html>
        """
        with patch("requests.get", return_value=self._mock_response(html)):
            doc = load_url("https://example.com")

        assert "alert(" not in doc.content
        assert "color: red" not in doc.content
        assert "Clean content" in doc.content

    def test_minimum_content_length(self):
        """Returned document should have meaningful content (> 10 chars)."""
        from src.ingestion.url_loader import load_url

        html = "<html><body><p>Meaningful article content here.</p></body></html>"
        with patch("requests.get", return_value=self._mock_response(html)):
            doc = load_url("https://example.com")

        assert len(doc.content.strip()) > 10
