"""Model inference pipeline.

This module exposes two main helpers:

* :func:`validate_resume` – decides whether a document is a resume using the
  BiLSTM model (or a keyword heuristic when no trained weights are present).
* :func:`classify_job_role` – predicts the job role using the HAN model (or a
  keyword heuristic fallback).

A :class:`ResumeClassifier` class wires both steps together and caches loaded
models so they are not reloaded on every call.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Job-role label set
# ---------------------------------------------------------------------------

JOB_ROLES: list[str] = [
    "Data Science / Machine Learning",
    "Software Development / Engineering",
    "Marketing / Sales",
    "Human Resources",
    "Finance / Accounting",
    "Healthcare / Medical",
    "Teaching / Education",
    "Graphic Design / Creative",
]

# ---------------------------------------------------------------------------
# Keyword maps used by the heuristic fallback classifiers
# ---------------------------------------------------------------------------

_RESUME_KEYWORDS: list[str] = [
    "experience", "education", "skills", "work", "employment",
    "objective", "summary", "profile", "certification", "internship",
    "projects", "achievements", "references", "career", "bachelor",
    "master", "degree", "university", "college", "gpa",
]

_ROLE_KEYWORDS: dict[str, list[str]] = {
    "Data Science / Machine Learning": [
        "machine learning", "deep learning", "tensorflow", "pytorch", "keras",
        "data science", "data analysis", "statistics", "neural network", "nlp",
        "computer vision", "pandas", "numpy", "sklearn", "scikit",
        "regression", "classification", "clustering", "feature engineering",
        "jupyter", "matplotlib", "seaborn", "xgboost", "lightgbm",
    ],
    "Software Development / Engineering": [
        "software engineer", "software developer", "java", "c++", "javascript",
        "typescript", "react", "angular", "vue", "node", "django", "flask",
        "spring", "microservices", "rest api", "graphql", "sql", "nosql",
        "mongodb", "postgresql", "redis", "docker", "kubernetes", "ci/cd",
        "git", "agile", "scrum", "backend", "frontend", "fullstack",
    ],
    "Marketing / Sales": [
        "marketing", "brand", "campaign", "social media", "seo", "sem",
        "content marketing", "advertising", "market research", "crm",
        "salesforce", "hubspot", "lead generation", "digital marketing",
        "email marketing", "ppc", "analytics", "google analytics", "sales",
        "revenue", "customer acquisition", "b2b", "b2c",
    ],
    "Human Resources": [
        "human resources", "hr", "recruitment", "talent acquisition",
        "onboarding", "employee relations", "payroll", "performance management",
        "training", "organizational development", "compensation", "benefits",
        "workforce", "hris", "succession planning", "diversity",
    ],
    "Finance / Accounting": [
        "finance", "accounting", "cpa", "financial analysis", "budget",
        "audit", "tax", "excel", "financial modeling", "gaap", "ifrs",
        "accounts payable", "accounts receivable", "balance sheet",
        "income statement", "cash flow", "investment", "portfolio",
        "valuation", "risk management", "compliance", "erp",
    ],
    "Healthcare / Medical": [
        "medical", "nursing", "clinical", "patient care", "hospital",
        "healthcare", "physician", "doctor", "surgery", "diagnosis",
        "ehr", "emr", "pharmacist", "pharmacy", "therapist", "radiology",
        "pathology", "pediatrics", "cardiology", "oncology", "hipaa",
    ],
    "Teaching / Education": [
        "teaching", "curriculum", "classroom", "lesson plan", "education",
        "students", "faculty", "professor", "instructor", "academic",
        "pedagogy", "training", "e-learning", "lms", "school",
        "university", "college", "tutoring", "coursework",
    ],
    "Graphic Design / Creative": [
        "photoshop", "illustrator", "indesign", "figma", "sketch",
        "graphic design", "ui/ux", "user interface", "user experience",
        "branding", "typography", "layout", "creative", "animation",
        "after effects", "premiere", "video editing", "logo", "vector",
        "motion graphics",
    ],
}


# ---------------------------------------------------------------------------
# Heuristic (keyword-based) classifiers
# ---------------------------------------------------------------------------

def _heuristic_validate(text: str) -> tuple[bool, float]:
    """Estimate whether *text* is a resume using keyword density."""
    lower = text.lower()
    hits = sum(1 for kw in _RESUME_KEYWORDS if kw in lower)
    score = min(hits / max(len(_RESUME_KEYWORDS) * 0.4, 1), 1.0)
    return score >= 0.5, score


def _heuristic_classify(text: str) -> tuple[str, float, dict[str, float]]:
    """Classify *text* into a job role using keyword density per role."""
    lower = text.lower()
    scores: dict[str, float] = {}
    for role, keywords in _ROLE_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in lower)
        scores[role] = hits / len(keywords)

    total = sum(scores.values()) or 1.0
    # Normalize to probabilities
    probs = {role: s / total for role, s in scores.items()}
    best_role = max(probs, key=lambda r: probs[r])
    return best_role, probs[best_role], probs


# ---------------------------------------------------------------------------
# PyTorch model wrappers (loaded lazily)
# ---------------------------------------------------------------------------

def _try_load_bilstm(weights_path: str, vocab_size: int = 10000) -> Optional[object]:
    """Attempt to load BiLSTM weights; return None if unavailable."""
    if not Path(weights_path).exists():
        return None
    try:
        from models.bilstm_validator import BiLSTMValidator
        return BiLSTMValidator.from_pretrained(weights_path, vocab_size=vocab_size)
    except Exception:
        return None


def _try_load_han(
    weights_path: str,
    num_classes: int = len(JOB_ROLES),
    vocab_size: int = 10000,
) -> Optional[object]:
    """Attempt to load HAN weights; return None if unavailable."""
    if not Path(weights_path).exists():
        return None
    try:
        from models.han_classifier import HANClassifier
        return HANClassifier.from_pretrained(
            weights_path, vocab_size=vocab_size, num_classes=num_classes
        )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Public classifier class
# ---------------------------------------------------------------------------

class ResumeClassifier:
    """End-to-end resume validation and job-role classification pipeline.

    Parameters
    ----------
    bilstm_weights:
        Path to a saved BiLSTM state dict (``.pt``).  If the file does not
        exist the validator falls back to keyword heuristics.
    han_weights:
        Path to a saved HAN state dict (``.pt``).  If the file does not
        exist the classifier falls back to keyword heuristics.
    vocab_path:
        Optional path to a vocabulary JSON file ``{word: id}``.  Required
        when loading the neural models.
    """

    def __init__(
        self,
        bilstm_weights: str = "weights/bilstm_validator.pt",
        han_weights: str = "weights/han_classifier.pt",
        vocab_path: str = "weights/vocab.json",
    ) -> None:
        self._bilstm = _try_load_bilstm(bilstm_weights)
        self._han = _try_load_han(han_weights)
        self._vocab: Optional[dict[str, int]] = None
        if Path(vocab_path).exists():
            import json
            with open(vocab_path) as f:
                self._vocab = json.load(f)
        self.using_neural = self._bilstm is not None and self._han is not None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _text_to_flat_ids(self, text: str, max_len: int = 512) -> "torch.Tensor":
        import torch
        from preprocessing import tokenize_words, clean_text
        vocab = self._vocab or {}
        words = tokenize_words(clean_text(text))[:max_len]
        ids = [vocab.get(w, 0) for w in words]
        ids += [0] * (max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

    def _text_to_doc_ids(
        self,
        text: str,
        max_sentences: int = 30,
        max_words: int = 50,
    ) -> "torch.Tensor":
        import torch
        from preprocessing import preprocess_for_model, clean_text
        vocab = self._vocab or {}
        doc = preprocess_for_model(
            clean_text(text), vocab, max_sentences=max_sentences, max_words=max_words
        )
        return torch.tensor(doc, dtype=torch.long).unsqueeze(0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self, text: str) -> tuple[bool, float]:
        """Decide whether *text* represents a resume.

        Returns
        -------
        tuple[bool, float]
            ``(is_resume, confidence)``
        """
        if self._bilstm is not None:
            token_ids = self._text_to_flat_ids(text)
            return self._bilstm.predict(token_ids)
        return _heuristic_validate(text)

    def classify(self, text: str) -> tuple[str, float, dict[str, float]]:
        """Classify *text* into a job role.

        Returns
        -------
        tuple[str, float, dict[str, float]]
            ``(role_label, confidence, all_role_scores)``
        """
        if self._han is not None:
            doc = self._text_to_doc_ids(text)
            return self._han.predict(doc, JOB_ROLES)
        return _heuristic_classify(text)

    def run(self, text: str) -> dict:
        """Full pipeline: validate then (optionally) classify.

        Parameters
        ----------
        text:
            Cleaned extracted text from the uploaded file.

        Returns
        -------
        dict with keys:
            * ``is_resume`` (bool)
            * ``validation_confidence`` (float, 0-1)
            * ``job_role`` (str or None)
            * ``classification_confidence`` (float or None)
            * ``all_role_scores`` (dict[str, float] or None)
            * ``mode`` ("neural" or "heuristic")
        """
        is_resume, val_conf = self.validate(text)
        result: dict = {
            "is_resume": is_resume,
            "validation_confidence": round(val_conf, 4),
            "job_role": None,
            "classification_confidence": None,
            "all_role_scores": None,
            "mode": "neural" if self.using_neural else "heuristic",
        }
        if is_resume:
            role, cls_conf, all_scores = self.classify(text)
            result["job_role"] = role
            result["classification_confidence"] = round(cls_conf, 4)
            result["all_role_scores"] = {
                k: round(v, 4) for k, v in all_scores.items()
            }
        return result
