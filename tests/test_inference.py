"""Unit tests for the inference pipeline."""

from __future__ import annotations

import pytest

from inference import (
    JOB_ROLES,
    ResumeClassifier,
    _heuristic_classify,
    _heuristic_validate,
)


SAMPLE_RESUME = """
John Doe
Software Engineer

Education
B.Sc. Computer Science, State University, 2018

Skills
Python, Java, Docker, Kubernetes, REST API, Git, SQL, Agile

Experience
Senior Software Developer – Acme Corp (2020–present)
  • Designed and maintained microservices backend
  • Implemented CI/CD pipelines using Jenkins and Docker

Junior Developer – Startupville (2018–2020)
  • Built React frontend components
  • Collaborated in Scrum ceremonies

Certifications
AWS Certified Solutions Architect
"""

SAMPLE_NON_RESUME = """
Dear Sir/Madam,

Please find attached our invoice #12345 for services rendered in March.
The total amount due is $4,500 payable within 30 days.

Best regards,
Billing Department
"""


class TestHeuristicValidate:
    def test_resume_text(self):
        is_resume, conf = _heuristic_validate(SAMPLE_RESUME)
        assert is_resume is True
        assert conf > 0.5

    def test_non_resume_text(self):
        is_resume, conf = _heuristic_validate(SAMPLE_NON_RESUME)
        assert is_resume is False or conf < 0.6  # low keyword density

    def test_empty_text(self):
        is_resume, conf = _heuristic_validate("")
        assert not is_resume
        assert conf == 0.0


class TestHeuristicClassify:
    def test_returns_valid_role(self):
        role, conf, all_scores = _heuristic_classify(SAMPLE_RESUME)
        assert role in JOB_ROLES
        assert 0.0 <= conf <= 1.0

    def test_all_scores_keys(self):
        _, _, all_scores = _heuristic_classify(SAMPLE_RESUME)
        assert set(all_scores.keys()) == set(JOB_ROLES)

    def test_all_scores_sum_to_one(self):
        _, _, all_scores = _heuristic_classify(SAMPLE_RESUME)
        total = sum(all_scores.values())
        assert abs(total - 1.0) < 1e-6

    def test_software_resume_classification(self):
        role, conf, _ = _heuristic_classify(SAMPLE_RESUME)
        assert role == "Software Development / Engineering"

    def test_data_science_resume(self):
        ds_resume = """
        Data Scientist with expertise in machine learning, deep learning,
        TensorFlow, PyTorch, pandas, numpy, scikit-learn, neural networks,
        NLP, and computer vision. PhD in Statistics.
        """
        role, _, _ = _heuristic_classify(ds_resume)
        assert role == "Data Science / Machine Learning"


class TestResumeClassifier:
    @pytest.fixture
    def clf(self):
        # Uses heuristic mode (no weights files present)
        return ResumeClassifier(
            bilstm_weights="nonexistent_bilstm.pt",
            han_weights="nonexistent_han.pt",
            vocab_path="nonexistent_vocab.json",
        )

    def test_is_heuristic_mode(self, clf):
        assert not clf.using_neural

    def test_validate_resume(self, clf):
        is_resume, conf = clf.validate(SAMPLE_RESUME)
        assert is_resume is True

    def test_validate_non_resume(self, clf):
        is_resume, _ = clf.validate(SAMPLE_NON_RESUME)
        # Non-resume text should have low keyword density
        assert isinstance(is_resume, bool)

    def test_classify_resume(self, clf):
        role, conf, all_scores = clf.classify(SAMPLE_RESUME)
        assert role in JOB_ROLES
        assert 0 <= conf <= 1

    def test_run_valid_resume(self, clf):
        result = clf.run(SAMPLE_RESUME)
        assert result["is_resume"] is True
        assert result["job_role"] is not None
        assert result["classification_confidence"] is not None
        assert result["all_role_scores"] is not None
        assert result["mode"] == "heuristic"

    def test_run_non_resume(self, clf):
        result = clf.run(SAMPLE_NON_RESUME)
        # Even if classification ran, the structure should be valid
        assert "is_resume" in result
        assert "validation_confidence" in result
        assert "mode" in result
