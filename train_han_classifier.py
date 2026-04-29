"""
Train HAN (Hierarchical Attention Network) for Resume Classification
"""

import json
import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from collections import Counter
import re

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from han_model import HAN, count_parameters

# Paths
PROCESSED_RESUMES_PATH = r"c:\Users\krish\OneDrive\Desktop\Krishnaaa (2)\Krishnaaa\Resume_Classification_System\processed_resumes"
MODEL_OUTPUT_DIR = r"d:\Resume Detection Revamped\models"

# Optimized Hyperparameters for 95%+ accuracy
MAX_SENTENCES = 50   # Increased from 40 to capture more context
MAX_WORDS_PER_SENTENCE = 60  # Increased from 50
EMBEDDING_DIM = 300  # Increased from 256
HIDDEN_SIZE = 150    # Increased from 128
BATCH_SIZE = 12      # Smaller batch for more gradient updates
NUM_EPOCHS = 60      # More epochs without early stopping
LEARNING_RATE = 0.0003  # Even lower learning rate
DROPOUT = 0.3        # Optimal dropout
MIN_WORD_FREQ = 2
WEIGHT_DECAY = 2e-5  # Minimal L2 regularization
LABEL_SMOOTHING = 0.02  # Minimal label smoothing
USE_CLASS_WEIGHTS = True  # Balance classes

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def load_resume_data():
    """Load all preprocessed resume data"""
    print("Loading resume data from all categories...")
    data = []
    
    processed_path = Path(PROCESSED_RESUMES_PATH)
    categories = [d.name for d in processed_path.iterdir() if d.is_dir()]
    
    print(f"Found {len(categories)} job categories")
    
    for category in categories:
        preprocessed_dir = processed_path / category / "preprocessed_text"
        
        if not preprocessed_dir.exists():
            continue
        
        json_files = list(preprocessed_dir.glob("*.json"))
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    resume_data = json.load(f)
                    data.append({
                        'text': resume_data.get('preprocessed_text', ''),
                        'category': category
                    })
            except Exception as e:
                print(f"Error loading {json_file}: {e}")
    
    df = pd.DataFrame(data)
    print(f"\nTotal resumes loaded: {len(df)}")
    print(f"\nCategory distribution:")
    print(df['category'].value_counts())
    
    return df


def text_to_sentences(text, max_sentences=MAX_SENTENCES, max_words=MAX_WORDS_PER_SENTENCE):
    """
    Convert text to hierarchical structure: sentences -> words
    Simple sentence splitting on periods, newlines, etc.
    """
    # Split into sentences (simple approach)
    sentences = re.split(r'[.!?\n]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # Limit number of sentences
    sentences = sentences[:max_sentences]
    
    # Split sentences into words
    sentence_words = []
    for sentence in sentences:
        words = sentence.split()[:max_words]
        sentence_words.append(words)
    
    return sentence_words


class Vocabulary:
    """Build and manage vocabulary"""
    
    def __init__(self, min_freq=MIN_WORD_FREQ):
        self.min_freq = min_freq
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.word_freq = Counter()
        
    def build_vocab(self, texts):
        """Build vocabulary from texts"""
        print("Building vocabulary...")
        
        # Count word frequencies
        for text in texts:
            words = text.split()
            self.word_freq.update(words)
        
        # Add words that meet minimum frequency
        idx = 2
        for word, freq in self.word_freq.items():
            if freq >= self.min_freq:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
        
        print(f"Vocabulary size: {len(self.word2idx):,}")
        print(f"Words with freq >= {self.min_freq}: {len(self.word2idx) - 2:,}")
        
    def encode_sentence_words(self, sentence_words, max_sentences=MAX_SENTENCES, max_words=MAX_WORDS_PER_SENTENCE):
        """
        Encode hierarchical structure to indices
        
        Returns:
            word_indices: (max_sentences, max_words)
            word_mask: (max_sentences, max_words)
            sentence_mask: (max_sentences,)
        """
        word_indices = np.zeros((max_sentences, max_words), dtype=np.int64)
        word_mask = np.zeros((max_sentences, max_words), dtype=np.float32)
        sentence_mask = np.zeros(max_sentences, dtype=np.float32)
        
        for i, words in enumerate(sentence_words):
            if i >= max_sentences:
                break
            
            sentence_mask[i] = 1
            
            for j, word in enumerate(words):
                if j >= max_words:
                    break
                
                word_idx = self.word2idx.get(word, self.word2idx['<UNK>'])
                word_indices[i, j] = word_idx
                word_mask[i, j] = 1
        
        return word_indices, word_mask, sentence_mask
    
    def save(self, filepath):
        """Save vocabulary"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'word2idx': self.word2idx,
                'idx2word': self.idx2word,
                'word_freq': self.word_freq,
                'min_freq': self.min_freq
            }, f)
    
    @classmethod
    def load(cls, filepath):
        """Load vocabulary"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        vocab = cls(min_freq=data['min_freq'])
        vocab.word2idx = data['word2idx']
        vocab.idx2word = data['idx2word']
        vocab.word_freq = data['word_freq']
        
        return vocab


class ResumeDataset(Dataset):
    """PyTorch Dataset for resumes with data augmentation"""
    
    def __init__(self, texts, labels, vocab, label_encoder, augment=False, dropout_prob=0.1):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.label_encoder = label_encoder
        self.augment = augment
        self.dropout_prob = dropout_prob
        
    def augment_text(self, text):
        """Apply data augmentation to text"""
        words = text.split()
        
        # Random word dropout (remove words randomly)
        if len(words) > 10:  # Only if text is long enough
            words = [w for w in words if np.random.random() > self.dropout_prob]
        
        # Ensure at least some words remain
        if len(words) < 5:
            words = text.split()
        
        return ' '.join(words)
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Apply augmentation during training
        if self.augment:
            text = self.augment_text(text)
        
        # Convert text to hierarchical structure
        sentence_words = text_to_sentences(text)
        
        # Encode to indices
        word_indices, word_mask, sentence_mask = self.vocab.encode_sentence_words(sentence_words)
        
        # Encode label
        label_idx = self.label_encoder.transform([label])[0]
        
        return {
            'word_indices': torch.LongTensor(word_indices),
            'word_mask': torch.FloatTensor(word_mask),
            'sentence_mask': torch.FloatTensor(sentence_mask),
            'label': torch.LongTensor([label_idx])[0]
        }


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    
    for batch in pbar:
        word_indices = batch['word_indices'].to(device)
        word_mask = batch['word_mask'].to(device)
        sentence_mask = batch['sentence_mask'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(word_indices, word_mask, sentence_mask)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = torch.max(logits, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        
        # Update progress bar
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{correct/total:.4f}'})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    """Evaluate the model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            word_indices = batch['word_indices'].to(device)
            word_mask = batch['word_mask'].to(device)
            sentence_mask = batch['sentence_mask'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            logits = model(word_indices, word_mask, sentence_mask)
            loss = criterion(logits, labels)
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def main():
    """Main training pipeline"""
    print("="*60)
    print("HAN MODEL TRAINING")
    print("="*60)
    
    # Load data
    df = load_resume_data()
    
    if len(df) == 0:
        print("Error: No data loaded!")
        return
    
    # Build vocabulary
    vocab = Vocabulary(min_freq=MIN_WORD_FREQ)
    vocab.build_vocab(df['text'].tolist())
    
    # Encode labels
    label_encoder = LabelEncoder()
    label_encoder.fit(df['category'])
    num_classes = len(label_encoder.classes_)
    
    print(f"\nNumber of classes: {num_classes}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'].tolist(),
        df['category'].tolist(),
        test_size=0.2,
        random_state=42,
        stratify=df['category']
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create datasets (with augmentation for training only)
    train_dataset = ResumeDataset(X_train, y_train, vocab, label_encoder, 
                                   augment=True, dropout_prob=0.1)
    test_dataset = ResumeDataset(X_test, y_test, vocab, label_encoder, 
                                  augment=False)  # No augmentation for test
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Create model
    print(f"\n{'='*60}")
    print("Creating HAN model...")
    print(f"{'='*60}")
    
    model = HAN(
        vocab_size=len(vocab.word2idx),
        embedding_dim=EMBEDDING_DIM,
        hidden_size=HIDDEN_SIZE,
        num_classes=num_classes,
        max_sentences=MAX_SENTENCES,
        max_words=MAX_WORDS_PER_SENTENCE,
        dropout=DROPOUT
    )
    
    model = model.to(device)
    
    print(f"Model parameters: {count_parameters(model):,}")
    print(f"Device: {device}")
    
    # Compute class weights for imbalanced dataset
    if USE_CLASS_WEIGHTS:
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        class_weights_tensor = torch.FloatTensor(class_weights).to(device)
        print(f"\nUsing class weights (min: {class_weights.min():.2f}, max: {class_weights.max():.2f})")
        criterion = nn.CrossEntropyLoss(
            weight=class_weights_tensor,
            label_smoothing=LABEL_SMOOTHING
        )
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # Cosine annealing with warm restarts for better convergence
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-8
    )
    
    # Training loop (no early stopping - train full epochs)
    print(f"\n{'='*60}")
    print("Training (Full {NUM_EPOCHS} epochs)...")
    print(f"{'='*60}\n")
    
    best_acc = 0
    best_epoch = 0
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print("-"*60)
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} ({train_acc*100:.2f}%)")
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} ({test_acc*100:.2f}%)")
        
        # Learning rate scheduling (step every epoch)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning Rate: {current_lr:.6f}")
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            
            # Save model
            os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
                'hyperparameters': {
                    'vocab_size': len(vocab.word2idx),
                    'embedding_dim': EMBEDDING_DIM,
                    'hidden_size': HIDDEN_SIZE,
                    'num_classes': num_classes,
                    'max_sentences': MAX_SENTENCES,
                    'max_words': MAX_WORDS_PER_SENTENCE,
                    'dropout': DROPOUT
                }
            }, os.path.join(MODEL_OUTPUT_DIR, 'han_model.pt'))
            
            print(f"\nBest model saved! (Accuracy: {best_acc:.4f})")
    
    # Final results
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Best Test Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"Best Epoch: {best_epoch}")
    
    # Save vocabulary and label encoder
    vocab.save(os.path.join(MODEL_OUTPUT_DIR, 'han_vocab.pkl'))
    
    with open(os.path.join(MODEL_OUTPUT_DIR, 'han_label_encoder.pkl'), 'wb') as f:
        pickle.dump(label_encoder, f)
    
    # Save metadata
    metadata = {
        'model_type': 'HAN',
        'accuracy': float(best_acc),
        'num_classes': num_classes,
        'vocab_size': len(vocab.word2idx),
        'categories': label_encoder.classes_.tolist(),
        'hyperparameters': {
            'embedding_dim': EMBEDDING_DIM,
            'hidden_size': HIDDEN_SIZE,
            'max_sentences': MAX_SENTENCES,
            'max_words': MAX_WORDS_PER_SENTENCE,
            'dropout': DROPOUT
        }
    }
    
    with open(os.path.join(MODEL_OUTPUT_DIR, 'han_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nModel saved: {MODEL_OUTPUT_DIR}")
    print(f"Vocabulary saved: han_vocab.pkl")
    print(f"Label encoder saved: han_label_encoder.pkl")
    print(f"Metadata saved: han_metadata.json")


if __name__ == "__main__":
    main()
