"""tests/test_chunker.py —— 文档切分层单测."""
from __future__ import annotations

import pytest

from rag.chunker import (
    chunk_by_fixed_size,
    chunk_by_fixed_size_with_overlap,
    chunk_by_markdown_heading,
    markdown_chunks_to_texts,
)


class TestChunkByFixedSize:
    def test_exact_multiple(self):
        text = "a" * 1000
        chunks = chunk_by_fixed_size(text, chunk_size=500)
        assert len(chunks) == 2
        assert all(len(c) == 500 for c in chunks)

    def test_last_chunk_shorter(self):
        text = "a" * 750
        chunks = chunk_by_fixed_size(text, chunk_size=500)
        assert len(chunks) == 2
        assert len(chunks[1]) == 250

    def test_empty_text(self):
        assert chunk_by_fixed_size("", 500) == []


class TestChunkByFixedSizeWithOverlap:
    def test_step_math(self):
        text = "a" * 900
        chunks = chunk_by_fixed_size_with_overlap(text, chunk_size=500, overlap=100)
        # step = 400, 起点 0, 400, 800 → 3 chunks
        assert len(chunks) == 3

    def test_overlap_exceeds_chunk_raises(self):
        with pytest.raises(ValueError, match="overlap.*必须"):
            chunk_by_fixed_size_with_overlap("abc", chunk_size=10, overlap=10)


class TestChunkByMarkdownHeading:
    def test_basic_split(self):
        text = "## A\ncontent_a\n## B\ncontent_b"
        chunks = chunk_by_markdown_heading(text)
        assert len(chunks) == 2
        assert chunks[0] == {"heading": "A", "content": "content_a"}
        assert chunks[1] == {"heading": "B", "content": "content_b"}

    def test_skip_empty_sections(self):
        text = "## A\n\n\n## B\ncontent_b"
        chunks = chunk_by_markdown_heading(text)
        headings = [c["heading"] for c in chunks]
        assert "A" in headings
        assert "B" in headings

    def test_heading_only_no_content(self):
        text = "## Only Heading"
        chunks = chunk_by_markdown_heading(text)
        assert len(chunks) == 1
        assert chunks[0]["heading"] == "Only Heading"
        assert chunks[0]["content"] == ""


class TestMarkdownChunksToTexts:
    def test_join_heading_and_content(self):
        chunks = [{"heading": "A", "content": "text_a"}, {"heading": "B", "content": "text_b"}]
        texts = markdown_chunks_to_texts(chunks)
        assert texts == ["A\ntext_a", "B\ntext_b"]

    def test_missing_content_key(self):
        chunks = [{"heading": "A"}]
        texts = markdown_chunks_to_texts(chunks)
        assert texts == ["A\n"]
