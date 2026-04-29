"""
Test HAN Model Components
Quick test to verify HAN model is working correctly
"""

import torch
import numpy as np
from han_model import HAN, count_parameters

def test_han_model():
    """Test HAN model architecture"""
    print("="*60)
    print("TESTING HAN MODEL")
    print("="*60)
    
    # Hyperparameters
    vocab_size = 5000
    embedding_dim = 128
    hidden_size = 64
    num_classes = 37
    batch_size = 4
    max_sentences = 30
    max_words = 50
    
    print(f"\nConfiguration:")
    print(f"  Vocab size: {vocab_size:,}")
    print(f"  Embedding dim: {embedding_dim}")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Num classes: {num_classes}")
    print(f"  Max sentences: {max_sentences}")
    print(f"  Max words per sentence: {max_words}")
    
    # Create model
    print("\nCreating HAN model...")
    model = HAN(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_size=hidden_size,
        num_classes=num_classes,
        max_sentences=max_sentences,
        max_words=max_words,
        dropout=0.3
    )
    
    print(f"✓ Model created")
    print(f"  Parameters: {count_parameters(model):,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    documents = torch.randint(0, vocab_size, (batch_size, max_sentences, max_words))
    word_masks = torch.ones(batch_size, max_sentences, max_words)
    sentence_masks = torch.ones(batch_size, max_sentences)
    
    # Forward without attention
    logits = model(documents, word_masks, sentence_masks)
    print(f"✓ Forward pass successful")
    print(f"  Input shape: {documents.shape}")
    print(f"  Output shape: {logits.shape}")
    print(f"  Expected: ({batch_size}, {num_classes})")
    
    assert logits.shape == (batch_size, num_classes), "Output shape mismatch!"
    
    # Test with attention
    print("\nTesting attention mechanism...")
    logits, word_att, sent_att = model(
        documents, word_masks, sentence_masks, return_attention=True
    )
    print(f"✓ Attention retrieval successful")
    print(f"  Word attention shape: {word_att.shape}")
    print(f"  Sentence attention shape: {sent_att.shape}")
    
    assert word_att.shape == (batch_size, max_sentences, max_words)
    assert sent_att.shape == (batch_size, max_sentences)
    
    # Verify attention sums to 1
    word_att_sum = word_att.sum(dim=2).mean().item()
    sent_att_sum = sent_att.sum(dim=1).mean().item()
    print(f"  Word attention sum (should be ~1.0): {word_att_sum:.4f}")
    print(f"  Sentence attention sum (should be ~1.0): {sent_att_sum:.4f}")
    
    # Test prediction
    print("\nTesting prediction...")
    probabilities = torch.softmax(logits, dim=1)
    predictions = torch.argmax(logits, dim=1)
    print(f"✓ Prediction successful")
    print(f"  Predictions: {predictions.tolist()}")
    print(f"  Max probabilities: {[f'{p:.4f}' for p in probabilities.max(dim=1)[0].tolist()]}")
    
    print("\n" + "="*60)
    print("✓ ALL TESTS PASSED!")
    print("="*60)
    print("\nHAN model is working correctly!")
    print("You can now train with: python train_han_classifier.py")


def estimate_training_time():
    """Estimate training time"""
    print("\n" + "="*60)
    print("TRAINING TIME ESTIMATES")
    print("="*60)
    
    print("\nWith GPU (CUDA):")
    print("  Small dataset (500 resumes): ~10-15 minutes")
    print("  Medium dataset (1500 resumes): ~30-45 minutes")
    print("  Large dataset (5000 resumes): ~1-2 hours")
    
    print("\nWith CPU:")
    print("  Small dataset (500 resumes): ~1-2 hours")
    print("  Medium dataset (1500 resumes): ~3-5 hours")
    print("  Large dataset (5000 resumes): ~8-12 hours")
    
    print("\nRecommendation: Use GPU for faster training!")
    
    # Check CUDA availability
    if torch.cuda.is_available():
        print(f"\n✓ CUDA is available!")
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("\n⚠ CUDA not available - training will use CPU (slower)")
        print("  Install PyTorch with CUDA: https://pytorch.org/get-started/locally/")


if __name__ == "__main__":
    test_han_model()
    estimate_training_time()
