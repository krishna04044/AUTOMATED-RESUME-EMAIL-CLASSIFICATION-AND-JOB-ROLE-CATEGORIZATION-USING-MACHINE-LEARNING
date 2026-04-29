"""
Train BiLSTM Binary Classifier for Resume Detection

Trains a binary classifier to distinguish resumes from non-resumes.
"""

import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import pickle
from collections import Counter
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from bilstm_binary_classifier import BiLSTMBinaryClassifier, count_parameters


# Configuration
MAX_SEQ_LENGTH = 500
EMBEDDING_DIM = 128
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
MIN_WORD_FREQ = 2

# Paths
PROCESSED_RESUMES_PATH = r"c:\Users\krish\OneDrive\Desktop\Krishnaaa (2)\Krishnaaa\Resume_Classification_System\processed_resumes"
SYNTHETIC_NEGATIVES_PATH = r"d:\Resume Detection Revamped\synthetic_negatives"
MODEL_SAVE_DIR = Path(r"d:\Resume Detection Revamped\models")

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class Vocabulary:
    """Vocabulary for word-to-index mapping."""
    
    def __init__(self, min_freq=2):
        self.min_freq = min_freq
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.word_freq = Counter()
        
    def build_vocab(self, texts):
        """Build vocabulary from texts."""
        # Count word frequencies
        for text in texts:
            words = text.lower().split()
            self.word_freq.update(words)
        
        # Add words that meet minimum frequency
        idx = 2
        for word, freq in self.word_freq.items():
            if freq >= self.min_freq:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
        
        print(f"Vocabulary size: {len(self.word2idx):,} words (min_freq={self.min_freq})")
        
    def encode(self, text, max_length):
        """Convert text to indices."""
        words = text.lower().split()[:max_length]
        indices = [self.word2idx.get(word, 1) for word in words]  # 1 = <UNK>
        
        # Pad to max_length
        if len(indices) < max_length:
            indices += [0] * (max_length - len(indices))  # 0 = <PAD>
        
        return indices


class BinaryResumeDataset(Dataset):
    """Dataset for binary resume classification."""
    
    def __init__(self, texts, labels, vocab, max_length):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Encode text
        input_ids = self.vocab.encode(text, self.max_length)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.float)
        }


def load_resume_data(processed_resumes_path):
    """Load positive examples (resumes)."""
    texts = []
    
    print("Loading positive examples (resumes)...")
    for category_folder in Path(processed_resumes_path).iterdir():
        if not category_folder.is_dir():
            continue
            
        preprocessed_path = category_folder / "preprocessed_text"
        if not preprocessed_path.exists():
            continue
        
        for json_file in preprocessed_path.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    text = data.get('preprocessed_text', '')
                    if text and len(text) > 50:  # Minimum length
                        texts.append(text)
            except Exception as e:
                continue
    
    print(f"✓ Loaded {len(texts)} positive examples (resumes)")
    return texts


def load_negative_data(synthetic_negatives_path):
    """Load negative examples (non-resumes)."""
    texts = []
    
    print("Loading negative examples (non-resumes)...")
    for json_file in Path(synthetic_negatives_path).glob("*.json"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                text = data.get('text', '')
                if text:
                    texts.append(text)
        except Exception as e:
            continue
    
    print(f"✓ Loaded {len(texts)} negative examples (non-resumes)")
    return texts


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    progress_bar = tqdm(dataloader, desc="Training")
    for batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(input_ids).squeeze()
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Track metrics
        total_loss += loss.item()
        predictions = (outputs > 0.5).float()
        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_predictions)
    
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Evaluating")
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            outputs = model(input_ids).squeeze()
            loss = criterion(outputs, labels)
            
            # Track metrics
            total_loss += loss.item()
            predictions = (outputs > 0.5).float()
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average='binary', zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm
    }


def main():
    print("=" * 60)
    print("BILSTM BINARY CLASSIFIER TRAINING")
    print("=" * 60)
    
    # Create model directory
    MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("\nStep 1: Loading data...")
    positive_texts = load_resume_data(PROCESSED_RESUMES_PATH)
    negative_texts = load_negative_data(SYNTHETIC_NEGATIVES_PATH)
    
    # Balance dataset (use equal number of positives and negatives)
    min_samples = min(len(positive_texts), len(negative_texts))
    positive_texts = positive_texts[:min_samples]
    negative_texts = negative_texts[:min_samples]
    
    print(f"\n✓ Dataset balanced: {min_samples} positive, {min_samples} negative")
    
    # Combine data
    all_texts = positive_texts + negative_texts
    all_labels = [1] * len(positive_texts) + [0] * len(negative_texts)
    
    # Split data
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        all_texts, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )
    
    print(f"✓ Train set: {len(train_texts)} samples")
    print(f"✓ Test set: {len(test_texts)} samples")
    
    # Build vocabulary
    print("\nStep 2: Building vocabulary...")
    vocab = Vocabulary(min_freq=MIN_WORD_FREQ)
    vocab.build_vocab(train_texts)
    
    # Create datasets
    print("\nStep 3: Creating datasets...")
    train_dataset = BinaryResumeDataset(train_texts, train_labels, vocab, MAX_SEQ_LENGTH)
    test_dataset = BinaryResumeDataset(test_texts, test_labels, vocab, MAX_SEQ_LENGTH)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"✓ Train batches: {len(train_loader)}")
    print(f"✓ Test batches: {len(test_loader)}")
    
    # Create model
    print("\nStep 4: Creating model...")
    model = BiLSTMBinaryClassifier(
        vocab_size=len(vocab.word2idx),
        embedding_dim=EMBEDDING_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        use_attention=True
    ).to(device)
    
    print(f"✓ Model created")
    print(f"  Parameters: {count_parameters(model):,}")
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )
    
    # Training loop
    print("\nStep 5: Training model...")
    best_accuracy = 0
    
    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print(f"{'='*60}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"\nTrain - Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
        
        # Evaluate
        eval_results = evaluate(model, test_loader, criterion, device)
        print(f"\nTest - Loss: {eval_results['loss']:.4f}, Accuracy: {eval_results['accuracy']:.4f}")
        print(f"Precision: {eval_results['precision']:.4f}, Recall: {eval_results['recall']:.4f}, F1: {eval_results['f1']:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"  TN: {eval_results['confusion_matrix'][0, 0]}, FP: {eval_results['confusion_matrix'][0, 1]}")
        print(f"  FN: {eval_results['confusion_matrix'][1, 0]}, TP: {eval_results['confusion_matrix'][1, 1]}")
        
        # Learning rate scheduling
        scheduler.step(eval_results['loss'])
        
        # Save best model
        if eval_results['accuracy'] > best_accuracy:
            best_accuracy = eval_results['accuracy']
            torch.save(model.state_dict(), MODEL_SAVE_DIR / "bilstm_binary_classifier.pt")
            print(f"\n✓ Best model saved (accuracy: {best_accuracy:.4f})")
    
    # Save vocabulary and metadata
    print("\nStep 6: Saving vocabulary and metadata...")
    with open(MODEL_SAVE_DIR / "bilstm_vocab.pkl", 'wb') as f:
        pickle.dump(vocab, f)
    
    metadata = {
        'vocab_size': len(vocab.word2idx),
        'max_seq_length': MAX_SEQ_LENGTH,
        'embedding_dim': EMBEDDING_DIM,
        'hidden_size': HIDDEN_SIZE,
        'num_layers': NUM_LAYERS,
        'dropout': DROPOUT,
        'best_accuracy': best_accuracy,
        'num_train_samples': len(train_texts),
        'num_test_samples': len(test_texts)
    }
    
    with open(MODEL_SAVE_DIR / "bilstm_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\n✓ Best test accuracy: {best_accuracy:.4f}")
    print(f"✓ Model saved to: {MODEL_SAVE_DIR / 'bilstm_binary_classifier.pt'}")
    print(f"✓ Vocabulary saved to: {MODEL_SAVE_DIR / 'bilstm_vocab.pkl'}")
    print(f"✓ Metadata saved to: {MODEL_SAVE_DIR / 'bilstm_metadata.json'}")


if __name__ == "__main__":
    main()
