"""
BiLSTM Binary Classifier for Resume Detection (Stage 1)

A bidirectional LSTM model that classifies text as:
- 1: Resume
- 0: Non-resume
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTMBinaryClassifier(nn.Module):
    """
    Bidirectional LSTM for binary text classification.
    
    Architecture:
    - Embedding layer
    - Bidirectional LSTM
    - Attention mechanism (optional)
    - Fully connected layers
    - Sigmoid output
    """
    
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_size=128,
        num_layers=2,
        dropout=0.3,
        use_attention=True
    ):
        super(BiLSTMBinaryClassifier, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.use_attention = use_attention
        
        # Embedding layer
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention layer (optional)
        if use_attention:
            self.attention = nn.Linear(hidden_size * 2, 1)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.fc2 = nn.Linear(64, 1)
        
    def attention_mechanism(self, lstm_output, mask=None):
        """
        Apply attention mechanism to LSTM outputs.
        
        Args:
            lstm_output: (batch_size, seq_len, hidden_size * 2)
            mask: (batch_size, seq_len) - 1 for valid, 0 for padding
            
        Returns:
            context_vector: (batch_size, hidden_size * 2)
            attention_weights: (batch_size, seq_len)
        """
        # Calculate attention scores
        attention_scores = self.attention(lstm_output).squeeze(-1)
        # (batch_size, seq_len)
        
        # Apply mask (set padding positions to large negative value)
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        # Apply softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=1)
        # (batch_size, seq_len)
        
        # Apply attention weights to LSTM outputs
        context_vector = torch.bmm(
            attention_weights.unsqueeze(1),
            lstm_output
        ).squeeze(1)
        # (batch_size, hidden_size * 2)
        
        return context_vector, attention_weights
    
    def forward(self, input_ids, return_attention=False):
        """
        Forward pass.
        
        Args:
            input_ids: (batch_size, seq_len)
            return_attention: Whether to return attention weights
            
        Returns:
            logits: (batch_size, 1) - sigmoid output [0, 1]
            attention_weights: (batch_size, seq_len) if return_attention=True
        """
        # Embedding
        embedded = self.embedding(input_ids)
        # (batch_size, seq_len, embedding_dim)
        
        # LSTM
        lstm_output, (hidden, cell) = self.lstm(embedded)
        # lstm_output: (batch_size, seq_len, hidden_size * 2)
        # hidden: (num_layers * 2, batch_size, hidden_size)
        
        # Create mask for attention (non-zero positions)
        mask = (input_ids != 0).float()
        
        if self.use_attention:
            # Apply attention
            context_vector, attention_weights = self.attention_mechanism(
                lstm_output,
                mask
            )
            # context_vector: (batch_size, hidden_size * 2)
        else:
            # Use last hidden state (concatenate forward and backward)
            context_vector = torch.cat([
                hidden[-2, :, :],  # Forward LSTM last hidden
                hidden[-1, :, :]   # Backward LSTM last hidden
            ], dim=1)
            # (batch_size, hidden_size * 2)
            attention_weights = None
        
        # Apply dropout
        context_vector = self.dropout(context_vector)
        
        # Fully connected layers
        x = F.relu(self.fc1(context_vector))
        x = self.dropout(x)
        logits = torch.sigmoid(self.fc2(x))
        # (batch_size, 1)
        
        if return_attention and self.use_attention:
            return logits, attention_weights
        else:
            return logits


def count_parameters(model):
    """Count trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Test the model
if __name__ == "__main__":
    print("Testing BiLSTM Binary Classifier...")
    
    # Model parameters
    VOCAB_SIZE = 10000
    EMBEDDING_DIM = 128
    HIDDEN_SIZE = 128
    NUM_LAYERS = 2
    DROPOUT = 0.3
    
    # Create model
    model = BiLSTMBinaryClassifier(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        use_attention=True
    )
    
    print(f"\n✓ Model created")
    print(f"  Parameters: {count_parameters(model):,}")
    
    # Test forward pass
    batch_size = 4
    seq_len = 100
    dummy_input = torch.randint(1, VOCAB_SIZE, (batch_size, seq_len))
    
    # Without attention weights
    output = model(dummy_input)
    print(f"\n✓ Forward pass successful")
    print(f"  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output range: [{output.min():.4f}, {output.max():.4f}]")
    
    # With attention weights
    output, attention_weights = model(dummy_input, return_attention=True)
    print(f"\n✓ Forward pass with attention successful")
    print(f"  Attention weights shape: {attention_weights.shape}")
    print(f"  Attention sum: {attention_weights.sum(dim=1)}")
    
    print("\n✓ All tests passed!")
