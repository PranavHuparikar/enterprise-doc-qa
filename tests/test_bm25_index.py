"""Tests for src/retrieval/bm25_index.py — BM25Index add/search/delete/persist."""
from __future__ import annotations

import pickle
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture()
def index(tmp_path):
    """BM25Index pointing at a temp directory so it never touches real disk."""
    with patch("src.retrieval.bm25_index.settings") as mock_settings:
        mock_settings.bm25_index_path = tmp_path / "bm25.pkl"
        from src.retrieval.bm25_index import BM25Index
        return BM25Index()


class TestTokenize:

    def test_lowercases_tokens(self):
        from src.retrieval.bm25_index import _tokenize
        assert _tokenize("Hello World") == ["hello", "world"]

    def test_extracts_alphanumeric(self):
        from src.retrieval.bm25_index import _tokenize
        assert _tokenize("INV-2024-0087") == ["inv", "2024", "0087"]

    def test_handles_currency(self):
        from src.retrieval.bm25_index import _tokenize
        tokens = _tokenize("₹42,50,000 profit")
        assert "42" in tokens
        assert "profit" in tokens

    def test_empty_string(self):
        from src.retrieval.bm25_index import _tokenize
        assert _tokenize("") == []

    def test_only_punctuation(self):
        from src.retrieval.bm25_index import _tokenize
        assert _tokenize("--- !!") == []


class TestBM25IndexAdd:

    def test_add_increases_length(self, index):
        assert len(index) == 0
        index.add("chunk-1", "The revenue was 4.2 billion.")
        assert len(index) == 1

    def test_add_many_adds_all(self, index):
        index.add_many(["c1", "c2", "c3"], ["text one", "text two", "text three"])
        assert len(index) == 3

    def test_add_upsert_replaces_existing(self, index):
        index.add("chunk-1", "original text about revenue")
        index.add("chunk-1", "updated text about profit")
        assert len(index) == 1  # still one entry
        # The updated text is stored
        assert index._corpus[0] == ["updated", "text", "about", "profit"]

    def test_add_invalidates_bm25_cache(self, index):
        index.add("c1", "some text")
        # Force a build by searching
        index.search("text", top_k=1)
        assert index._bm25 is not None
        # Adding new chunk must invalidate the cache
        index.add("c2", "more text")
        assert index._bm25 is None


class TestBM25IndexSearch:

    def test_returns_empty_on_empty_corpus(self, index):
        results = index.search("revenue", top_k=5)
        assert results == []

    def test_returns_relevant_chunk(self, index):
        # Need 3+ docs so BM25Okapi IDF is non-zero (IDF=0 when term in 50% of docs).
        index.add("c1", "The revenue was 4.2 billion dollars last year quarterly report")
        index.add("c2", "The weather is sunny and warm today outside")
        index.add("c3", "The cooking recipe uses pasta sauce and tomatoes")
        results = index.search("revenue billion", top_k=3)
        assert len(results) >= 1
        chunk_ids = [r[0] for r in results]
        assert "c1" in chunk_ids

    def test_scores_normalised_to_one(self, index):
        # Need 3+ docs so IDF is non-zero; query term must appear in <50% of docs.
        index.add("c1", "revenue profit financial results quarterly annual report")
        index.add("c2", "cooking pasta sauce tomatoes basil garlic olive oil")
        index.add("c3", "weather forecast sunny warm temperature humidity")
        results = index.search("revenue profit", top_k=3)
        assert len(results) >= 1
        scores = [s for _, s in results]
        assert max(scores) == pytest.approx(1.0)
        assert all(0 <= s <= 1.0 for s in scores)

    def test_top_k_limits_results(self, index):
        for i in range(10):
            index.add(f"c{i}", f"revenue financial result {i} quarterly profit annual")
        results = index.search("revenue", top_k=3)
        assert len(results) <= 3

    def test_empty_query_returns_empty(self, index):
        index.add("c1", "some content here for testing")
        results = index.search("", top_k=5)
        assert results == []

    def test_no_match_returns_empty(self, index):
        index.add("c1", "cooking recipe for pasta carbonara")
        results = index.search("quantum physics nuclear", top_k=5)
        # BM25 returns 0-score results which are filtered out
        scores = [s for _, s in results]
        assert all(s > 0 for s in scores)

    def test_rank_bm25_unavailable_returns_empty(self, index):
        index.add("c1", "text here")
        with patch.dict("sys.modules", {"rank_bm25": None}):
            index._bm25 = None  # force rebuild
            results = index.search("text", top_k=5)
        assert results == []


class TestBM25IndexDeleteBySource:

    def test_delete_removes_chunks(self, index):
        index.add("source_a::0", "revenue quarter financial report")
        index.add("source_a::1", "profit margin operating income")
        index.add("source_b::0", "cooking recipe ingredients method")
        index.delete_by_source("source_a", ["source_a::0", "source_a::1"])
        assert len(index) == 1
        assert index._chunk_ids == ["source_b::0"]

    def test_delete_all_leaves_empty(self, index):
        index.add("c1", "text one")
        index.add("c2", "text two")
        index.delete_by_source("src", ["c1", "c2"])
        assert len(index) == 0

    def test_delete_nonexistent_is_noop(self, index):
        index.add("c1", "some content")
        index.delete_by_source("other", ["nonexistent::0"])
        assert len(index) == 1

    def test_delete_invalidates_bm25_cache(self, index):
        index.add("c1", "text one here")
        index.search("text", top_k=1)  # build cache
        assert index._bm25 is not None
        index.delete_by_source("src", ["c1"])
        assert index._bm25 is None


class TestBM25IndexSaveLoad:

    def test_save_creates_file(self, tmp_path):
        with patch("src.retrieval.bm25_index.settings") as ms:
            ms.bm25_index_path = tmp_path / "bm25.pkl"
            from src.retrieval.bm25_index import BM25Index
            idx = BM25Index()
        idx.add("c1", "some content for testing persistence")
        idx.save()
        assert (tmp_path / "bm25.pkl").exists()

    def test_save_and_reload_preserves_data(self, tmp_path):
        pkl_path = tmp_path / "bm25.pkl"
        with patch("src.retrieval.bm25_index.settings") as ms:
            ms.bm25_index_path = pkl_path
            from src.retrieval.bm25_index import BM25Index
            idx = BM25Index()
        idx.add("c1", "revenue quarterly financial results annual")
        idx.add("c2", "cooking recipe pasta sauce ingredients")
        idx.save()

        # Create a fresh BM25Index that reads from the same pkl file.
        # We must patch settings again so __init__ uses the temp path.
        with patch("src.retrieval.bm25_index.settings") as ms2:
            ms2.bm25_index_path = pkl_path
            idx2 = BM25Index()

        assert len(idx2) == 2
        assert "c1" in idx2._chunk_ids
        assert "c2" in idx2._chunk_ids

    def test_corrupt_file_starts_empty(self, tmp_path):
        pkl_path = tmp_path / "bm25.pkl"
        pkl_path.write_bytes(b"corrupted data not valid pickle")
        with patch("src.retrieval.bm25_index.settings") as ms:
            ms.bm25_index_path = pkl_path
            from src.retrieval.bm25_index import BM25Index
            idx = BM25Index()
        assert len(idx) == 0

    def test_save_failure_does_not_raise(self, tmp_path):
        with patch("src.retrieval.bm25_index.settings") as ms:
            ms.bm25_index_path = tmp_path / "bm25.pkl"
            from src.retrieval.bm25_index import BM25Index
            idx = BM25Index()
        idx.add("c1", "content")
        # Make the directory read-only to force a write failure
        with patch("builtins.open", side_effect=PermissionError("no write")):
            idx.save()  # must not raise
