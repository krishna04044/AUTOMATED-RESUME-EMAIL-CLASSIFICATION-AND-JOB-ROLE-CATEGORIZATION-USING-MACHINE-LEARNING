"""Unit tests for model architectures (BiLSTMValidator and HANClassifier)."""

from __future__ import annotations

import pytest
import torch


class TestBiLSTMValidator:
    @pytest.fixture
    def model(self):
        from models.bilstm_validator import BiLSTMValidator

        return BiLSTMValidator(vocab_size=100, embed_dim=16, hidden_dim=16, num_layers=1)

    def test_output_shape_batch(self, model):
        x = torch.randint(0, 100, (4, 20))  # batch=4, seq_len=20
        out = model(x)
        assert out.shape == (4, 1)

    def test_output_in_range(self, model):
        x = torch.randint(0, 100, (2, 10))
        out = model(x)
        assert (out >= 0).all() and (out <= 1).all()

    def test_predict_single(self, model):
        x = torch.randint(0, 100, (1, 15))
        is_resume, conf = model.predict(x)
        assert isinstance(is_resume, bool)
        assert 0.0 <= conf <= 1.0

    def test_predict_1d_input(self, model):
        x = torch.randint(0, 100, (15,))
        is_resume, conf = model.predict(x)
        assert isinstance(is_resume, bool)

    def test_eval_mode_after_predict(self, model):
        model.train()
        x = torch.randint(0, 100, (1, 10))
        model.predict(x)
        assert not model.training


class TestHANClassifier:
    LABELS = [f"Role_{i}" for i in range(4)]

    @pytest.fixture
    def model(self):
        from models.han_classifier import HANClassifier

        return HANClassifier(
            vocab_size=100,
            num_classes=len(self.LABELS),
            embed_dim=16,
            word_hidden_dim=8,
            sent_hidden_dim=8,
        )

    def test_output_shape(self, model):
        doc = torch.randint(0, 100, (2, 5, 10))  # batch=2, sents=5, words=10
        out = model(doc)
        assert out.shape == (2, len(self.LABELS))

    def test_output_is_log_softmax(self, model):
        doc = torch.randint(0, 100, (1, 5, 10))
        out = model(doc)
        # log-softmax values should be <= 0
        assert (out <= 0).all()
        # exp(log_softmax) should sum to ~1
        probs = out.exp()
        assert abs(probs.sum().item() - 1.0) < 1e-5

    def test_predict(self, model):
        doc = torch.randint(0, 100, (1, 5, 10))
        label, conf, all_scores = model.predict(doc, self.LABELS)
        assert label in self.LABELS
        assert 0.0 <= conf <= 1.0
        assert set(all_scores.keys()) == set(self.LABELS)

    def test_predict_2d_input(self, model):
        doc = torch.randint(0, 100, (5, 10))
        label, conf, all_scores = model.predict(doc, self.LABELS)
        assert label in self.LABELS
