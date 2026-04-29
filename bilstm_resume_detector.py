"""
BiLSTM Binary Resume Detector
Replaces rule-based detection with trained BiLSTM classifier
"""

import torch
import pickle
import json
import sys
from pathlib import Path

from bilstm_binary_classifier import BiLSTMBinaryClassifier
# Import Vocabulary only when needed to avoid conflicts


class BiLSTMResumeDetector:
    """
    BiLSTM-based resume detector for Stage 1 classification.
    Provides same interface as rule-based ResumeDetector.
    """
    
    def __init__(self, model_path=None, vocab_path=None, metadata_path=None, threshold=0.75, use_hybrid=True):
        """
        Initialize BiLSTM resume detector.
        
        Args:
            model_path: Path to trained BiLSTM model
            vocab_path: Path to vocabulary pickle
            metadata_path: Path to metadata JSON
            threshold: Confidence threshold (default: 0.75, increased for better precision)
            use_hybrid: Use hybrid approach (BiLSTM + keyword validation) for safety
        """
        self.use_hybrid = use_hybrid
        # Default paths
        base_dir = Path(__file__).resolve().parent / "models"
        if model_path is None:
            model_path = base_dir / "bilstm_binary_classifier.pt"
        if vocab_path is None:
            vocab_path = base_dir / "bilstm_vocab.pkl"
        if metadata_path is None:
            metadata_path = base_dir / "bilstm_metadata.json"
        
        # Check files exist
        if not model_path.exists():
            raise FileNotFoundError(f"BiLSTM model not found at {model_path}")
        if not vocab_path.exists():
            raise FileNotFoundError(f"Vocabulary not found at {vocab_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found at {metadata_path}")
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        # Load vocabulary with correct class resolution
        # Use a custom unpickler to ensure the correct Vocabulary class is used
        import train_bilstm_binary
        
        class VocabularyUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                # Override to use train_bilstm_binary.Vocabulary
                if name == 'Vocabulary':
                    return train_bilstm_binary.Vocabulary
                return super().find_class(module, name)
        
        with open(vocab_path, 'rb') as f:
            self.vocab = VocabularyUnpickler(f).load()
        
        # Verify vocabulary has encode method
        if not hasattr(self.vocab, 'encode'):
            raise AttributeError(f"Loaded vocabulary object does not have 'encode' method. Type: {type(self.vocab)}")
        
        # Create model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = BiLSTMBinaryClassifier(
            vocab_size=self.metadata['vocab_size'],
            embedding_dim=self.metadata['embedding_dim'],
            hidden_size=self.metadata['hidden_size'],
            num_layers=self.metadata['num_layers'],
            dropout=self.metadata['dropout'],
            use_attention=True
        ).to(self.device)
        
        # Load weights
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
        self.threshold = threshold
        self.max_seq_length = self.metadata['max_seq_length']
        
        # Resume keywords for hybrid validation
        self.resume_keywords = {
            'experience', 'education', 'skills', 'work', 'employment', 'university',
            'degree', 'bachelor', 'master', 'phd', 'graduated', 'certificate',
            'objective', 'summary', 'cv', 'resume', 'curriculum', 'vitae',
            'professional', 'profile', 'career', 'qualification', 'accomplishment',
            'achievement', 'project', 'internship', 'training', 'expertise',
            'responsibilities', 'duties', 'position', 'role', 'job', 'company',
            'employed', 'worked', 'developed', 'managed', 'led', 'supervised'
        }
        
        print(f"✓ BiLSTM Resume Detector loaded")
        print(f"  Accuracy: {self.metadata['best_accuracy']:.4f} ({self.metadata['best_accuracy']*100:.2f}%)")
        print(f"  Threshold: {threshold} (increased for better precision)")
        print(f"  Hybrid Mode: {'Enabled' if use_hybrid else 'Disabled'}")
        print(f"  Device: {self.device}")
    
    def predict_proba(self, text):
        """
        Get resume probability for a text.
        
        Args:
            text: Input text (preprocessed or raw)
            
        Returns:
            float: Probability that text is a resume (0-1)
        """
        # Encode text
        input_ids = self.vocab.encode(text, self.max_seq_length)
        input_tensor = torch.tensor([input_ids], dtype=torch.long).to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(input_tensor)
            probability = output.squeeze().item()
        
        return probability
    
    def check_resume_keywords(self, text):
        """Check if text contains resume-related keywords."""
        text_lower = text.lower()
        words = set(text_lower.split())
        
        # Count keyword matches
        keyword_matches = len(words.intersection(self.resume_keywords))
        
        # Calculate keyword density
        total_words = len(text.split())
        keyword_density = keyword_matches / total_words if total_words > 0 else 0
        
        return keyword_matches, keyword_density
    
    def is_resume(self, text, return_details=False):
        """
        Check if text is a resume with hybrid validation (BiLSTM + keywords).
        
        Args:
            text: Input text
            return_details: Whether to return detailed analysis
            
        Returns:
            If return_details=False:
                bool: True if resume, False otherwise
            If return_details=True:
                tuple: (is_resume, details_dict)
        """
        # Handle empty text
        if not text or len(text.strip()) < 10:
            if return_details:
                return False, {
                    'is_resume': False,
                    'confidence': 0.0,
                    'score': '0/2',
                    'reasons': ['Text too short or empty'],
                    'features': {}
                }
            return False
        
        # Get BiLSTM prediction
        probability = self.predict_proba(text)
        bilstm_pass = probability >= self.threshold
        
        # Hybrid validation: Check keywords as safety net
        keyword_matches, keyword_density = self.check_resume_keywords(text)
        keyword_pass = keyword_matches >= 3  # At least 3 resume keywords
        
        # Determine final result
        if self.use_hybrid:
            # Both checks must pass (more strict)
            is_resume = bilstm_pass and keyword_pass
            checks_passed = sum([bilstm_pass, keyword_pass])
            score = f"{checks_passed}/2"
        else:
            # Only BiLSTM
            is_resume = bilstm_pass
            score = '1/1' if is_resume else '0/1'
        
        # Build result
        if return_details:
            reasons = self._generate_reasons_hybrid(
                probability, bilstm_pass, keyword_matches, 
                keyword_density, keyword_pass, is_resume
            )
            
            details = {
                'is_resume': is_resume,
                'confidence': float(probability),
                'score': score,
                'reasons': reasons,
                'features': {
                    'probability': float(probability),
                    'threshold': self.threshold,
                    'text_length': len(text),
                    'keyword_matches': keyword_matches,
                    'keyword_density': float(keyword_density),
                    'bilstm_pass': bilstm_pass,
                    'keyword_pass': keyword_pass
                }
            }
            return is_resume, details
        
        return is_resume
    
    def _generate_reasons(self, probability, is_resume):
        """Generate human-readable reasons for the decision (legacy method)."""
        reasons = []
        
        if is_resume:
            reasons.append(f"BiLSTM model predicts RESUME with {probability:.1%} confidence")
            if probability >= 0.9:
                reasons.append("Very high confidence (≥90%)")
            elif probability >= 0.7:
                reasons.append("High confidence (≥70%)")
            else:
                reasons.append(f"Moderate confidence ({self.threshold:.0%}-70%)")
        else:
            reasons.append(f"BiLSTM model predicts NON-RESUME with {(1-probability):.1%} confidence")
            if probability < 0.1:
                reasons.append("Very low resume probability (<10%)")
            elif probability < 0.3:
                reasons.append("Low resume probability (<30%)")
            else:
                reasons.append(f"Below threshold (probability: {probability:.1%} < {self.threshold:.0%})")
        
        return reasons
    
    def _generate_reasons_hybrid(self, probability, bilstm_pass, keyword_matches, 
                                 keyword_density, keyword_pass, is_resume):
        """Generate reasons for hybrid validation."""
        reasons = []
        
        # BiLSTM check
        if bilstm_pass:
            reasons.append(f"✓ BiLSTM: RESUME ({probability:.1%} ≥ {self.threshold:.0%})")
        else:
            reasons.append(f"✗ BiLSTM: NON-RESUME ({probability:.1%} < {self.threshold:.0%})")
        
        # Keyword check
        if keyword_pass:
            reasons.append(f"✓ Keywords: {keyword_matches} resume-related terms found ({keyword_density:.1%} density)")
        else:
            reasons.append(f"✗ Keywords: Only {keyword_matches} resume terms found (need ≥3)")
        
        # Final verdict
        if is_resume:
            reasons.append("Both checks passed - LIKELY A RESUME")
        else:
            if not bilstm_pass and not keyword_pass:
                reasons.append("Both checks failed - NOT A RESUME")
            else:
                reasons.append("One or more checks failed - REJECTED for safety")
        
        return reasons


# Test the detector
if __name__ == "__main__":
    print("Testing BiLSTM Resume Detector...")
    
    # Initialize detector
    detector = BiLSTMResumeDetector(threshold=0.5)
    
    # Test with sample texts
    resume_text = """
    john doe
    software engineer
    email john.doe@example.com
    phone 123-456-7890
    
    experience
    senior software engineer at abc company
    developed web applications using python and javascript
    led team of 5 developers
    
    education
    bachelor of science in computer science
    xyz university 2015
    
    skills
    python java javascript sql docker kubernetes
    """
    
    non_resume_text = """
    the weather is nice today
    I went to the store
    bought some groceries
    had lunch with friends
    watched a movie in the evening
    """
    
    print("\n" + "="*60)
    print("Test 1: Resume text")
    print("="*60)
    is_resume, details = detector.is_resume(resume_text, return_details=True)
    print(f"Result: {'RESUME' if is_resume else 'NOT A RESUME'}")
    print(f"Confidence: {details['confidence']:.4f}")
    print(f"Score: {details['score']}")
    print("Reasons:")
    for reason in details['reasons']:
        print(f"  • {reason}")
    
    print("\n" + "="*60)
    print("Test 2: Non-resume text")
    print("="*60)
    is_resume, details = detector.is_resume(non_resume_text, return_details=True)
    print(f"Result: {'RESUME' if is_resume else 'NOT A RESUME'}")
    print(f"Confidence: {details['confidence']:.4f}")
    print(f"Score: {details['score']}")
    print("Reasons:")
    for reason in details['reasons']:
        print(f"  • {reason}")
    
    print("\n✓ All tests completed!")
