"""BiLSTM model for resume validation.

The :class:`BiLSTMValidator` model reads a flat sequence of token IDs and
outputs a single probability that the document is a *resume* (as opposed to
an email body, invoice, or other document).

Architecture
------------
Embedding → Dropout → BiLSTM → mean-pool hidden states → Linear → Sigmoid
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMValidator(nn.Module):
    """Bidirectional LSTM resume validator.

    Parameters
    ----------
    vocab_size:
        Size of the token vocabulary (including the padding index 0).
    embed_dim:
        Dimensionality of token embeddings.
    hidden_dim:
        Number of features in the hidden state of each LSTM direction.
        The concatenated bidirectional output has size ``2 * hidden_dim``.
    num_layers:
        Number of stacked LSTM layers.
    dropout:
        Dropout probability applied after the embedding layer and between
        stacked LSTM layers (only active when ``num_layers > 1``).
    pad_idx:
        Index used for padding; embeddings for this index are zeroed out and
        not updated during training.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=pad_idx
        )
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        token_ids:
            Long tensor of shape ``(batch_size, seq_len)``.

        Returns
        -------
        torch.Tensor
            Float tensor of shape ``(batch_size, 1)`` with values in (0, 1)
            representing the probability that each document is a resume.
        """
        embedded = self.dropout(self.embedding(token_ids))  # (B, T, E)
        outputs, _ = self.lstm(embedded)  # (B, T, 2H)
        # Mean-pool over the time dimension
        pooled = outputs.mean(dim=1)  # (B, 2H)
        logit = self.classifier(pooled)  # (B, 1)
        return torch.sigmoid(logit)

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, path: str, **kwargs: object) -> "BiLSTMValidator":
        """Load a model from a saved state-dict checkpoint.

        Parameters
        ----------
        path:
            Path to the ``.pt`` file saved by ``torch.save(model.state_dict(), path)``.
        **kwargs:
            Constructor arguments forwarded to :class:`BiLSTMValidator`.
            Must include at least ``vocab_size``.

        Returns
        -------
        BiLSTMValidator
            Model with weights loaded from *path*, placed in eval mode.
        """
        model = cls(**kwargs)  # type: ignore[arg-type]
        state = torch.load(path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        return model

    def predict(self, token_ids: torch.Tensor) -> tuple[bool, float]:
        """Run inference on a single document.

        Parameters
        ----------
        token_ids:
            Long tensor of shape ``(1, seq_len)`` or ``(seq_len,)``.

        Returns
        -------
        tuple[bool, float]
            ``(is_resume, confidence)`` where *confidence* ∈ [0, 1].
        """
        self.eval()
        with torch.no_grad():
            if token_ids.dim() == 1:
                token_ids = token_ids.unsqueeze(0)
            prob = self.forward(token_ids).item()
        return prob >= 0.5, float(prob)
