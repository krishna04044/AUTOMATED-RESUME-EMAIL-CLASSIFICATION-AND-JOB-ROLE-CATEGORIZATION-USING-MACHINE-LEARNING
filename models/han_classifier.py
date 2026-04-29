"""Hierarchical Attention Network (HAN) for job-role classification.

Architecture
------------
Word-level encoder
    Embedding → Dropout → BiGRU → Word-Attention → sentence vector

Sentence-level encoder
    sentence vectors → BiGRU → Sentence-Attention → document vector

Classifier
    document vector → Linear → Softmax over job-role classes

References
----------
Yang et al. (2016). "Hierarchical Attention Networks for Document Classification."
https://aclanthology.org/N16-1174
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Attention(nn.Module):
    """Additive (Bahdanau-style) attention over a sequence of hidden states."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_dim, hidden_dim)
        self.context = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Compute attention-weighted sum.

        Parameters
        ----------
        hidden:
            Tensor of shape ``(batch, seq, hidden_dim)``.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(batch, hidden_dim)``.
        """
        energy = torch.tanh(self.projection(hidden))  # (B, T, H)
        scores = self.context(energy).squeeze(-1)  # (B, T)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        return (hidden * weights).sum(dim=1)  # (B, H)


class _WordEncoder(nn.Module):
    """Encode a sentence (sequence of words) into a single sentence vector."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        dropout: float,
        pad_idx: int,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            embed_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.attention = _Attention(hidden_dim * 2)

    def forward(self, word_ids: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        word_ids:
            Long tensor ``(batch, max_words)``.

        Returns
        -------
        torch.Tensor
            Sentence vectors ``(batch, 2 * hidden_dim)``.
        """
        emb = self.dropout(self.embedding(word_ids))  # (B, W, E)
        out, _ = self.gru(emb)  # (B, W, 2H)
        return self.attention(out)  # (B, 2H)


class HANClassifier(nn.Module):
    """Hierarchical Attention Network for multi-class document classification.

    Parameters
    ----------
    vocab_size:
        Vocabulary size (including padding token).
    num_classes:
        Number of output job-role classes.
    embed_dim:
        Word embedding dimension.
    word_hidden_dim:
        Hidden dimension for the word-level BiGRU (output is ``2 × word_hidden_dim``).
    sent_hidden_dim:
        Hidden dimension for the sentence-level BiGRU (output is ``2 × sent_hidden_dim``).
    dropout:
        Dropout probability.
    pad_idx:
        Padding token index.
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 100,
        word_hidden_dim: int = 50,
        sent_hidden_dim: int = 50,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.word_encoder = _WordEncoder(
            vocab_size, embed_dim, word_hidden_dim, dropout, pad_idx
        )
        word_out_dim = word_hidden_dim * 2
        self.sent_gru = nn.GRU(
            word_out_dim, sent_hidden_dim, batch_first=True, bidirectional=True
        )
        self.sent_attention = _Attention(sent_hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(sent_hidden_dim * 2, num_classes)

    def forward(self, doc: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        doc:
            Long tensor ``(batch_size, max_sentences, max_words)``.

        Returns
        -------
        torch.Tensor
            Log-softmax scores ``(batch_size, num_classes)``.
        """
        batch_size, max_sents, max_words = doc.shape

        # Encode every sentence independently by flattening the batch and
        # sentence dimensions together.
        doc_flat = doc.view(batch_size * max_sents, max_words)  # (B*S, W)
        sent_vecs = self.word_encoder(doc_flat)  # (B*S, 2H_w)
        sent_vecs = sent_vecs.view(batch_size, max_sents, -1)  # (B, S, 2H_w)

        # Sentence-level encoding
        sent_out, _ = self.sent_gru(sent_vecs)  # (B, S, 2H_s)
        doc_vec = self.sent_attention(sent_out)  # (B, 2H_s)

        logits = self.classifier(self.dropout(doc_vec))  # (B, C)
        return F.log_softmax(logits, dim=-1)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, path: str, **kwargs: object) -> "HANClassifier":
        """Load a model from a saved state-dict checkpoint.

        Parameters
        ----------
        path:
            Path to the ``.pt`` file saved by ``torch.save(model.state_dict(), path)``.
        **kwargs:
            Constructor arguments forwarded to :class:`HANClassifier`.

        Returns
        -------
        HANClassifier
            Model in eval mode with weights restored from *path*.
        """
        model = cls(**kwargs)  # type: ignore[arg-type]
        state = torch.load(path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        return model

    def predict(self, doc: torch.Tensor, labels: list[str]) -> tuple[str, float, dict[str, float]]:
        """Run inference on a single document.

        Parameters
        ----------
        doc:
            Long tensor of shape ``(1, max_sentences, max_words)`` or
            ``(max_sentences, max_words)``.
        labels:
            Ordered list of class label strings.

        Returns
        -------
        tuple[str, float, dict[str, float]]
            ``(predicted_label, confidence, all_scores)`` where *confidence*
            is in [0, 1] and *all_scores* maps every label to its probability.
        """
        self.eval()
        with torch.no_grad():
            if doc.dim() == 2:
                doc = doc.unsqueeze(0)
            log_probs = self.forward(doc)  # (1, C)
            probs = log_probs.exp().squeeze(0)  # (C,)
        idx = int(probs.argmax().item())
        all_scores = {label: float(probs[i].item()) for i, label in enumerate(labels)}
        return labels[idx], float(probs[idx].item()), all_scores
