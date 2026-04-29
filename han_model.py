"""
Hierarchical Attention Network (HAN) for Resume Classification
Implements word-level and sentence-level attention mechanisms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class WordAttention(nn.Module):
    """Word-level attention layer"""
    
    def __init__(self, hidden_size):
        super(WordAttention, self).__init__()
        self.hidden_size = hidden_size
        
        # Word-level attention
        self.word_weight = nn.Linear(hidden_size * 2, hidden_size * 2)
        self.word_context = nn.Linear(hidden_size * 2, 1, bias=False)
        
    def forward(self, word_embeddings, mask=None):
        """
        Args:
            word_embeddings: (batch_size, seq_len, hidden_size * 2)
            mask: (batch_size, seq_len) - 1 for valid tokens, 0 for padding
        Returns:
            sentence_vector: (batch_size, hidden_size * 2)
            attention_weights: (batch_size, seq_len)
        """
        # Apply attention
        u = torch.tanh(self.word_weight(word_embeddings))  # (batch, seq_len, hidden*2)
        att_scores = self.word_context(u).squeeze(-1)  # (batch, seq_len)
        
        # Apply mask if provided
        if mask is not None:
            att_scores = att_scores.masked_fill(mask == 0, -1e9)
        
        # Compute attention weights
        att_weights = F.softmax(att_scores, dim=1)  # (batch, seq_len)
        
        # Weighted sum
        sentence_vector = torch.bmm(att_weights.unsqueeze(1), word_embeddings).squeeze(1)
        
        return sentence_vector, att_weights


class SentenceAttention(nn.Module):
    """Sentence-level attention layer"""
    
    def __init__(self, hidden_size):
        super(SentenceAttention, self).__init__()
        self.hidden_size = hidden_size
        
        # Sentence-level attention
        self.sentence_weight = nn.Linear(hidden_size * 2, hidden_size * 2)
        self.sentence_context = nn.Linear(hidden_size * 2, 1, bias=False)
        
    def forward(self, sentence_embeddings, mask=None):
        """
        Args:
            sentence_embeddings: (batch_size, num_sentences, hidden_size * 2)
            mask: (batch_size, num_sentences) - 1 for valid sentences, 0 for padding
        Returns:
            document_vector: (batch_size, hidden_size * 2)
            attention_weights: (batch_size, num_sentences)
        """
        # Apply attention
        u = torch.tanh(self.sentence_weight(sentence_embeddings))
        att_scores = self.sentence_context(u).squeeze(-1)
        
        # Apply mask if provided
        if mask is not None:
            att_scores = att_scores.masked_fill(mask == 0, -1e9)
        
        # Compute attention weights
        att_weights = F.softmax(att_scores, dim=1)
        
        # Weighted sum
        document_vector = torch.bmm(att_weights.unsqueeze(1), sentence_embeddings).squeeze(1)
        
        return document_vector, att_weights


class HAN(nn.Module):
    """
    Hierarchical Attention Network for Document Classification
    
    Architecture:
    1. Word Encoder (Bi-GRU) + Word Attention → Sentence vectors
    2. Sentence Encoder (Bi-GRU) + Sentence Attention → Document vector
    3. Classification layer
    """
    
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_classes, 
                 max_sentences=50, max_words=100, dropout=0.3, pretrained_embeddings=None):
        super(HAN, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.max_sentences = max_sentences
        self.max_words = max_words
        
        # Word embedding layer
        if pretrained_embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(
                torch.FloatTensor(pretrained_embeddings), 
                freeze=False
            )
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Word-level encoder (Bi-GRU) - 2 layers for better representation
        self.word_encoder = nn.GRU(
            embedding_dim, 
            hidden_size, 
            num_layers=2,
            bidirectional=True, 
            batch_first=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        # Layer normalization for word encoder output
        self.word_layer_norm = nn.LayerNorm(hidden_size * 2)
        
        # Word-level attention
        self.word_attention = WordAttention(hidden_size)
        
        # Sentence-level encoder (Bi-GRU) - 2 layers for better representation
        self.sentence_encoder = nn.GRU(
            hidden_size * 2, 
            hidden_size, 
            num_layers=2,
            bidirectional=True, 
            batch_first=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        # Layer normalization for sentence encoder output
        self.sentence_layer_norm = nn.LayerNorm(hidden_size * 2)
        
        # Sentence-level attention
        self.sentence_attention = SentenceAttention(hidden_size)
        
        # Classification layer
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        
    def forward(self, documents, word_masks=None, sentence_masks=None, return_attention=False):
        """
        Args:
            documents: (batch_size, num_sentences, num_words) - word indices
            word_masks: (batch_size, num_sentences, num_words) - word masks
            sentence_masks: (batch_size, num_sentences) - sentence masks
            return_attention: whether to return attention weights
            
        Returns:
            logits: (batch_size, num_classes)
            (optional) word_attentions, sentence_attentions
        """
        batch_size, num_sentences, num_words = documents.size()
        
        # Reshape for word-level processing
        documents = documents.view(batch_size * num_sentences, num_words)
        if word_masks is not None:
            word_masks = word_masks.view(batch_size * num_sentences, num_words)
        
        # Word embeddings
        word_embedded = self.embedding(documents)  # (batch*sentences, words, embedding_dim)
        
        # Word-level encoding
        word_encoded, _ = self.word_encoder(word_embedded)  # (batch*sentences, words, hidden*2)
        word_encoded = self.word_layer_norm(word_encoded)  # Apply layer normalization
        
        # Word-level attention
        sentence_vectors, word_att_weights = self.word_attention(word_encoded, word_masks)
        # sentence_vectors: (batch*sentences, hidden*2)
        
        # Reshape back to sentence level
        sentence_vectors = sentence_vectors.view(batch_size, num_sentences, -1)
        word_att_weights = word_att_weights.view(batch_size, num_sentences, num_words)
        
        # Sentence-level encoding
        sentence_encoded, _ = self.sentence_encoder(sentence_vectors)  # (batch, sentences, hidden*2)
        sentence_encoded = self.sentence_layer_norm(sentence_encoded)  # Apply layer normalization
        
        # Sentence-level attention
        document_vector, sent_att_weights = self.sentence_attention(sentence_encoded, sentence_masks)
        # document_vector: (batch, hidden*2)
        
        # Classification
        document_vector = self.dropout(document_vector)
        logits = self.fc(document_vector)  # (batch, num_classes)
        
        if return_attention:
            return logits, word_att_weights, sent_att_weights
        
        return logits
    
    def get_attention_weights(self, documents, word_masks=None, sentence_masks=None):
        """Get attention weights for visualization"""
        with torch.no_grad():
            logits, word_att, sent_att = self.forward(
                documents, word_masks, sentence_masks, return_attention=True
            )
        return word_att, sent_att
    

def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    print("Testing HAN Model...")
    
    # Hyperparameters
    vocab_size = 10000
    embedding_dim = 100
    hidden_size = 50
    num_classes = 37
    batch_size = 4
    max_sentences = 30
    max_words = 50
    
    # Create model
    model = HAN(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_size=hidden_size,
        num_classes=num_classes,
        max_sentences=max_sentences,
        max_words=max_words
    )
    
    print(f"Model Parameters: {count_parameters(model):,}")
    
    # Create dummy input
    documents = torch.randint(0, vocab_size, (batch_size, max_sentences, max_words))
    word_masks = torch.ones(batch_size, max_sentences, max_words)
    sentence_masks = torch.ones(batch_size, max_sentences)
    
    # Forward pass
    logits = model(documents, word_masks, sentence_masks)
    print(f"Output shape: {logits.shape}")
    
    # Test attention retrieval
    word_att, sent_att = model.get_attention_weights(documents, word_masks, sentence_masks)
    print(f"Word attention shape: {word_att.shape}")
    print(f"Sentence attention shape: {sent_att.shape}")
    
    print("\n✓ HAN model test passed!")
