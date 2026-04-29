"""Unit tests for the preprocessing module."""

from __future__ import annotations

import pytest

from preprocessing import (
    clean_text,
    extract_text,
    preprocess_for_model,
    tokenize_sentences,
    tokenize_words,
)


# ---------------------------------------------------------------------------
# clean_text
# ---------------------------------------------------------------------------


class TestCleanText:
    def test_strips_leading_trailing_whitespace(self):
        assert clean_text("  hello  ") == "hello"

    def test_collapses_multiple_blank_lines(self):
        text = "line1\n\n\n\nline2"
        result = clean_text(text)
        assert result == "line1\n\nline2"

    def test_normalizes_windows_line_endings(self):
        text = "line1\r\nline2\r\nline3"
        result = clean_text(text)
        assert "\r" not in result
        assert result == "line1\nline2\nline3"

    def test_strips_individual_lines(self):
        text = "  hello  \n  world  "
        result = clean_text(text)
        assert result == "hello\nworld"

    def test_preserves_content(self):
        text = "John Doe\nSoftware Engineer\n\nExperience: 5 years"
        result = clean_text(text)
        assert "John Doe" in result
        assert "Software Engineer" in result
        assert "Experience: 5 years" in result

    def test_removes_control_characters(self):
        text = "hello\x07world"
        result = clean_text(text)
        assert "\x07" not in result
        assert "hello" in result
        assert "world" in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_only_whitespace(self):
        assert clean_text("   \n  \t  ") == ""


# ---------------------------------------------------------------------------
# tokenize_sentences
# ---------------------------------------------------------------------------


class TestTokenizeSentences:
    def test_splits_on_period(self):
        text = "I am a developer. I work with Python."
        sents = tokenize_sentences(text)
        assert len(sents) == 2

    def test_splits_on_exclamation(self):
        text = "Excellent results! Awarded best employee."
        sents = tokenize_sentences(text)
        assert len(sents) == 2

    def test_empty_string(self):
        assert tokenize_sentences("") == []

    def test_no_sentence_boundary(self):
        text = "Just one long sentence without punctuation"
        sents = tokenize_sentences(text)
        assert sents == [text]

    def test_strips_whitespace_from_sentences(self):
        text = "First sentence.  Second sentence."
        sents = tokenize_sentences(text)
        for s in sents:
            assert s == s.strip()


# ---------------------------------------------------------------------------
# tokenize_words
# ---------------------------------------------------------------------------


class TestTokenizeWords:
    def test_basic(self):
        assert tokenize_words("Hello World") == ["hello", "world"]

    def test_filters_numbers(self):
        words = tokenize_words("I have 5 years experience")
        assert "5" not in words

    def test_empty(self):
        assert tokenize_words("") == []

    def test_punctuation_stripped(self):
        words = tokenize_words("skills: Python, Java, SQL.")
        assert "python" in words
        assert "java" in words
        assert "sql" in words

    def test_lowercase(self):
        words = tokenize_words("TensorFlow PyTorch")
        assert words == ["tensorflow", "pytorch"]


# ---------------------------------------------------------------------------
# preprocess_for_model
# ---------------------------------------------------------------------------


class TestPreprocessForModel:
    VOCAB = {"hello": 1, "world": 2, "python": 3}

    def test_output_shape(self):
        text = "Hello world. Python is great."
        result = preprocess_for_model(text, self.VOCAB, max_sentences=5, max_words=4)
        assert len(result) == 5
        assert all(len(row) == 4 for row in result)

    def test_unknown_words_padded_with_zero(self):
        text = "foobar baz qux."
        result = preprocess_for_model(text, self.VOCAB, max_sentences=2, max_words=4)
        assert result[0] == [0, 0, 0, 0]

    def test_known_words_mapped(self):
        text = "Hello world."
        result = preprocess_for_model(text, self.VOCAB, max_sentences=2, max_words=4)
        assert result[0][0] == 1  # 'hello'
        assert result[0][1] == 2  # 'world'

    def test_padding_sentences(self):
        text = "Hello."
        result = preprocess_for_model(text, self.VOCAB, max_sentences=3, max_words=4)
        assert len(result) == 3
        # Padded sentences should be all zeros
        assert result[1] == [0, 0, 0, 0]
        assert result[2] == [0, 0, 0, 0]

    def test_truncation(self):
        # 10 sentences in text but max_sentences=2
        text = " ".join(f"Sentence{i}." for i in range(10))
        result = preprocess_for_model(text, self.VOCAB, max_sentences=2, max_words=4)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# extract_text (unsupported format raises ValueError)
# ---------------------------------------------------------------------------


class TestExtractText:
    def test_unsupported_format_raises(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            extract_text(b"dummy content", "document.xyz")

    def test_unsupported_csv_raises(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            extract_text(b"a,b,c", "data.csv")
