"""Text extraction and preprocessing module.

Supports PDF, image (PNG/JPG/JPEG/TIFF/BMP), and DOCX files.
Images are processed with Tesseract OCR; PDFs are parsed with pdfminer;
DOCX files are read with python-docx.
"""

from __future__ import annotations

import io
import re
import unicodedata
from pathlib import Path
from typing import Union

from PIL import Image

# ---------------------------------------------------------------------------
# Optional heavy imports – only imported when actually needed so that the
# preprocessing module can be imported in test environments without every
# dependency being installed.
# ---------------------------------------------------------------------------

def _extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF bytes using pdfminer.six."""
    from pdfminer.high_level import extract_text as pdfminer_extract

    return pdfminer_extract(io.BytesIO(file_bytes))


def _extract_text_from_image(file_bytes: bytes) -> str:
    """Extract text from an image using Tesseract OCR."""
    import pytesseract

    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return pytesseract.image_to_string(image)


def _extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from a DOCX file using python-docx."""
    import docx

    doc = docx.Document(io.BytesIO(file_bytes))
    return "\n".join(paragraph.text for paragraph in doc.paragraphs)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".docx"}


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract raw text from *file_bytes* based on the file extension.

    Parameters
    ----------
    file_bytes:
        Raw bytes of the uploaded file.
    filename:
        Original filename (used to determine the file type).

    Returns
    -------
    str
        Extracted raw text.

    Raises
    ------
    ValueError
        If the file extension is not supported.
    """
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_text_from_pdf(file_bytes)
    if ext in {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}:
        return _extract_text_from_image(file_bytes)
    if ext == ".docx":
        return _extract_text_from_docx(file_bytes)
    raise ValueError(
        f"Unsupported file type '{ext}'. "
        f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def clean_text(text: str) -> str:
    """Normalize and clean extracted text.

    Steps applied:
    1. Unicode normalization (NFC).
    2. Replace Windows line endings.
    3. Collapse consecutive blank lines to a single blank line.
    4. Strip leading/trailing whitespace from every line.
    5. Remove non-printable control characters (except ``\\n``).
    6. Collapse runs of whitespace within each line to a single space.

    Parameters
    ----------
    text:
        Raw text returned by :func:`extract_text`.

    Returns
    -------
    str
        Cleaned text ready for model input.
    """
    # 1. Unicode normalize
    text = unicodedata.normalize("NFC", text)
    # 2. Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 3–4. Strip each line and collapse blank lines
    lines = [line.strip() for line in text.split("\n")]
    cleaned_lines: list[str] = []
    prev_blank = False
    for line in lines:
        is_blank = line == ""
        if is_blank and prev_blank:
            continue
        cleaned_lines.append(line)
        prev_blank = is_blank
    text = "\n".join(cleaned_lines)
    # 5. Remove control characters except newline
    text = re.sub(r"[^\S\n]+", " ", text)  # collapse whitespace within lines
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
    return text.strip()


def tokenize_sentences(text: str) -> list[str]:
    """Split *text* into sentences using simple punctuation heuristics.

    Parameters
    ----------
    text:
        Cleaned text.

    Returns
    -------
    list[str]
        List of non-empty sentence strings.
    """
    # Split on sentence-ending punctuation followed by whitespace or end-of-string
    raw_sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in raw_sentences if s.strip()]


def tokenize_words(sentence: str) -> list[str]:
    """Tokenize a sentence into lowercase word tokens.

    Parameters
    ----------
    sentence:
        A single sentence string.

    Returns
    -------
    list[str]
        List of lowercase word tokens (alphabetical only).
    """
    return re.findall(r"[a-z]+", sentence.lower())


def preprocess_for_model(
    text: str,
    vocab: dict[str, int],
    max_sentences: int = 30,
    max_words: int = 50,
    pad_idx: int = 0,
) -> list[list[int]]:
    """Convert cleaned text into a padded list-of-lists of token IDs.

    The outer list has length *max_sentences*; each inner list has length
    *max_words*.  Unknown words map to ``pad_idx``.

    Parameters
    ----------
    text:
        Cleaned resume text.
    vocab:
        Mapping from word string to integer token ID.
    max_sentences:
        Maximum number of sentences to include (truncated/padded).
    max_words:
        Maximum number of words per sentence (truncated/padded).
    pad_idx:
        Integer used for padding positions.

    Returns
    -------
    list[list[int]]
        2-D padded token-ID representation of the document.
    """
    sentences = tokenize_sentences(text)[:max_sentences]
    doc: list[list[int]] = []
    for sent in sentences:
        words = tokenize_words(sent)[:max_words]
        ids = [vocab.get(w, pad_idx) for w in words]
        # Pad to max_words
        ids += [pad_idx] * (max_words - len(ids))
        doc.append(ids)
    # Pad to max_sentences
    pad_sentence = [pad_idx] * max_words
    doc += [pad_sentence] * (max_sentences - len(doc))
    return doc
