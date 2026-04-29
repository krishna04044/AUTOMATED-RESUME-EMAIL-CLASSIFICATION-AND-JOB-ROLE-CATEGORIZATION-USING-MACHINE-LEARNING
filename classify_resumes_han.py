"""
Resume Classification using HAN (Hierarchical Attention Network)
Inference pipeline with attention visualization
"""

import os
import json
import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from han_model import HAN
from train_han_classifier import text_to_sentences, Vocabulary, MAX_SENTENCES, MAX_WORDS_PER_SENTENCE
from resume_preprocessor import process_resume, batch_process_resumes
from bilstm_resume_detector import BiLSTMResumeDetector

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploaded_resumes')
RESULTS_DIR = os.path.join(BASE_DIR, 'classification_results')

# Confidence threshold for resume detection
# If confidence < threshold, flag as "NOT A RESUME"
CONFIDENCE_THRESHOLD = 0.30  # Adjust this value (0.20-0.40 recommended)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class HANResumeClassifier:
    """HAN-based Resume Classifier with Attention"""
    
    def __init__(self, model_path=None):
        """Load trained HAN model"""
        if model_path is None:
            model_path = os.path.join(MODEL_DIR, 'han_model.pt')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"HAN model not found at {model_path}. Please train the model first.")
        
        print("Loading HAN model...")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device)
        self.hyperparameters = checkpoint['hyperparameters']
        
        # Load vocabulary
        vocab_path = os.path.join(MODEL_DIR, 'han_vocab.pkl')
        self.vocab = Vocabulary.load(vocab_path)
        
        # Load label encoder
        label_encoder_path = os.path.join(MODEL_DIR, 'han_label_encoder.pkl')
        with open(label_encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        # Create model
        self.model = HAN(
            vocab_size=self.hyperparameters['vocab_size'],
            embedding_dim=self.hyperparameters['embedding_dim'],
            hidden_size=self.hyperparameters['hidden_size'],
            num_classes=self.hyperparameters['num_classes'],
            max_sentences=self.hyperparameters['max_sentences'],
            max_words=self.hyperparameters['max_words'],
            dropout=self.hyperparameters['dropout']
        )
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(device)
        self.model.eval()
        
        print(f"✓ HAN model loaded")
        print(f"✓ Test accuracy: {checkpoint['test_acc']:.4f} ({checkpoint['test_acc']*100:.2f}%)")
        print(f"✓ Device: {device}")
        
        # Initialize Stage 1: BiLSTM Binary Resume Detector with hybrid validation
        self.resume_detector = BiLSTMResumeDetector(threshold=0.75, use_hybrid=True)
        print(f"✓ Stage 1: BiLSTM Resume Detector initialized (Hybrid Mode)")
    
    def predict(self, text, return_attention=False):
        """
        Predict category for a resume text
        
        Args:
            text: Preprocessed resume text
            return_attention: Whether to return attention weights
            
        Returns:
            dict with 'category', 'confidence', 'top_3_predictions'
            (optional) 'word_attention', 'sentence_attention'
        """
        # Convert text to hierarchical structure
        sentence_words = text_to_sentences(
            text,
            max_sentences=self.hyperparameters['max_sentences'],
            max_words=self.hyperparameters['max_words']
        )
        
        # Encode to indices
        word_indices, word_mask, sentence_mask = self.vocab.encode_sentence_words(
            sentence_words,
            max_sentences=self.hyperparameters['max_sentences'],
            max_words=self.hyperparameters['max_words']
        )
        
        # Convert to tensors
        word_indices = torch.LongTensor(word_indices).unsqueeze(0).to(device)
        word_mask = torch.FloatTensor(word_mask).unsqueeze(0).to(device)
        sentence_mask = torch.FloatTensor(sentence_mask).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            if return_attention:
                logits, word_att, sent_att = self.model(
                    word_indices, word_mask, sentence_mask, return_attention=True
                )
            else:
                logits = self.model(word_indices, word_mask, sentence_mask)
            
            # Get probabilities
            probabilities = F.softmax(logits, dim=1)[0].cpu().numpy()
        
        # Get predictions
        top_3_indices = np.argsort(probabilities)[-3:][::-1]
        
        predicted_category = self.label_encoder.classes_[top_3_indices[0]]
        confidence = float(probabilities[top_3_indices[0]])
        
        top_3_predictions = [
            {
                'category': self.label_encoder.classes_[idx],
                'confidence': float(probabilities[idx])
            }
            for idx in top_3_indices
        ]
        
        result = {
            'category': predicted_category,
            'confidence': confidence,
            'top_3_predictions': top_3_predictions
        }
        
        if return_attention:
            # Convert attention to numpy
            word_att = word_att[0].cpu().numpy()  # (num_sentences, num_words)
            sent_att = sent_att[0].cpu().numpy()  # (num_sentences,)
            
            result['attention'] = {
                'word_attention': word_att.tolist(),
                'sentence_attention': sent_att.tolist(),
                'sentences': sentence_words
            }
        
        return result
    
    def classify_resume(self, resume_data, return_attention=False, use_stage1=True):
        """
        Classify a resume from preprocessed data with 2-stage pipeline
        
        Stage 1: Detect if document is a resume
        Stage 2: If yes, classify into job category
        
        Args:
            resume_data: dict with 'filename', 'preprocessed_text', etc.
            return_attention: Whether to include attention weights
            use_stage1: Use Stage 1 resume detection
            
        Returns:
            dict with classification results
        """
        detection_details = None
        
        # Stage 1: Resume Detection
        if use_stage1:
            # Use both extracted and preprocessed text for detection
            text_to_check = resume_data.get('extracted_text', resume_data['preprocessed_text'])
            is_resume, detection_details = self.resume_detector.is_resume(
                text_to_check, 
                return_details=True
            )
            
            if not is_resume:
                # Not a resume - reject before HAN classification
                return {
                    'filename': resume_data['filename'],
                    'predicted_category': 'NOT_A_RESUME',
                    'confidence': 0.0,
                    'is_likely_resume': False,
                    'stage1_detection': {
                        'verdict': 'NOT A RESUME',
                        'confidence': detection_details.get('confidence', 0.0),
                        'score': detection_details.get('score', '0/6'),
                        'reasons': detection_details.get('reasons', []),
                        'features': detection_details.get('features', {})
                    },
                    'warning': f"Stage 1 Rejected: Not a resume (confidence: {detection_details.get('confidence', 0):.2%})",
                    'top_3_predictions': [],
                    'extracted_text': resume_data.get('extracted_text', '')[:500] + '...'
                }
        
        # Stage 2: HAN Classification (only if passed Stage 1)
        prediction = self.predict(resume_data['preprocessed_text'], return_attention=return_attention)
        
        # Build stage1_detection dict for passed resumes
        stage1_info = None
        if use_stage1 and detection_details:
            stage1_info = {
                'verdict': 'RESUME',
                'confidence': detection_details.get('confidence', 0.0),
                'score': detection_details.get('score', 'N/A'),
                'reasons': detection_details.get('reasons', []),
                'features': detection_details.get('features', {})
            }
        
        result = {
            'filename': resume_data['filename'],
            'predicted_category': prediction['category'],
            'confidence': prediction['confidence'],
            'is_likely_resume': True,
            'stage1_detection': stage1_info,
            'warning': None,
            'top_3_predictions': prediction['top_3_predictions'],
            'extracted_text': resume_data.get('extracted_text', '')[:500] + '...'
        }
        
        if return_attention:
            result['attention'] = prediction['attention']
        
        return result


def visualize_attention(result, output_file=None):
    """
    Create a text visualization of attention weights
    
    Args:
        result: Classification result with attention weights
        output_file: Optional file to save visualization
    """
    if 'attention' not in result:
        print("No attention data available")
        return
    
    attention = result['attention']
    sentences = attention['sentences']
    sent_att = attention['sentence_attention']
    word_att = attention['word_attention']
    
    viz_lines = []
    viz_lines.append("="*80)
    viz_lines.append(f"ATTENTION VISUALIZATION: {result['filename']}")
    viz_lines.append("="*80)
    viz_lines.append(f"Predicted: {result['predicted_category']} (Confidence: {result['confidence']:.4f})")
    viz_lines.append("")
    viz_lines.append("Sentence Attention (top 5 most important sentences):")
    viz_lines.append("-"*80)
    
    # Get top sentences by attention
    sent_attention_pairs = [(i, att, sent) for i, (att, sent) in enumerate(zip(sent_att, sentences)) if sent]
    sent_attention_pairs.sort(key=lambda x: x[1], reverse=True)
    
    for rank, (sent_idx, sent_weight, sent_words) in enumerate(sent_attention_pairs[:5], 1):
        viz_lines.append(f"\n{rank}. Sentence {sent_idx+1} [Attention: {sent_weight:.4f}]")
        
        # Show words with their attention
        word_weights = word_att[sent_idx][:len(sent_words)]
        word_att_pairs = list(zip(sent_words, word_weights))
        word_att_pairs.sort(key=lambda x: x[1], reverse=True)
        
        # Show sentence with highlighted important words
        sentence_text = " ".join(sent_words)
        viz_lines.append(f"   Text: {sentence_text[:100]}...")
        
        # Show top 5 words
        viz_lines.append(f"   Top words:")
        for word, weight in word_att_pairs[:5]:
            viz_lines.append(f"      - {word}: {weight:.4f}")
    
    viz_text = "\n".join(viz_lines)
    
    # Print to console
    print(viz_text)
    
    # Save to file if requested
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(viz_text)
        print(f"\n✓ Attention visualization saved: {output_file}")
    
    return viz_text


def classify_uploaded_resumes_han(upload_folder, save_results=True, visualize_att=True):
    """
    Main function to classify uploaded resumes using HAN
    
    Args:
        upload_folder: Folder containing resume images
        save_results: Whether to save results to file
        visualize_att: Whether to generate attention visualizations
    """
    upload_folder = Path(upload_folder)
    
    if not upload_folder.exists():
        print(f"Error: Upload folder not found: {upload_folder}")
        return []
    
    print("="*60)
    print("HAN RESUME CLASSIFICATION PIPELINE")
    print("="*60)
    
    # Step 1: OCR and Preprocessing
    print("\nStep 1: Extracting and preprocessing resumes...")
    print("-"*60)
    processed_resumes = batch_process_resumes(upload_folder)
    
    if not processed_resumes:
        print("No resumes found to classify!")
        return []
    
    # Step 2: Load HAN classifier
    print("\nStep 2: Loading HAN model...")
    print("-"*60)
    classifier = HANResumeClassifier()
    
    # Step 3: Classify each resume
    print("\nStep 3: 2-Stage Classification (Stage 1: Resume Detection → Stage 2: Job Category)")
    print("-"*60)
    results = []
    
    for resume in processed_resumes:
        print(f"\nClassifying: {resume['filename']}")
        result = classifier.classify_resume(resume, return_attention=visualize_att)
        results.append(result)
        
        # Display Stage 1 detection
        if result.get('stage1_detection'):
            stage1 = result['stage1_detection']
            print(f"\n  📋 Stage 1: Resume Detection")
            print(f"     Verdict: {stage1['verdict']}")
            print(f"     Confidence: {stage1['confidence']:.2%} ({stage1['score']})")
            if stage1.get('reasons'):
                print(f"     Analysis:")
                for reason in stage1['reasons'][:5]:  # Show up to 5 reasons
                    print(f"       • {reason}")
            else:
                print(f"     Analysis: No detailed reasons available")
        
        # Display result
        if not result['is_likely_resume']:
            print(f"\n  ❌ REJECTED: {result['warning']}")
            print(f"  → Final Category: {result['predicted_category']}")
        else:
            print(f"\n  ✅ Stage 2: Job Category Classification")
            print(f"  → Predicted Category: {result['predicted_category']}")
            print(f"  → Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
            print(f"  → Top 3 Predictions:")
            for i, pred in enumerate(result['top_3_predictions'], 1):
                print(f"       {i}. {pred['category']}: {pred['confidence']:.4f}")
    
    # Step 4: Save results and visualizations
    if save_results:
        print("\nStep 4: Saving results...")
        print("-"*60)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        
        # Save detailed results (without attention for JSON readability)
        results_json = []
        for result in results:
            result_copy = result.copy()
            if 'attention' in result_copy:
                del result_copy['attention']  # Too large for JSON
            results_json.append(result_copy)
        
        results_file = os.path.join(RESULTS_DIR, "han_classification_results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results_json, f, indent=2, ensure_ascii=False)
        
        # Save summary
        summary_file = os.path.join(RESULTS_DIR, "han_classification_summary.txt")
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("HAN RESUME CLASSIFICATION SUMMARY\n")
            f.write("="*60 + "\n\n")
            
            for i, result in enumerate(results, 1):
                f.write(f"{i}. {result['filename']}\n")
                f.write(f"   Category: {result['predicted_category']}\n")
                f.write(f"   Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)\n")
                f.write(f"   Top 3:\n")
                for j, pred in enumerate(result['top_3_predictions'], 1):
                    f.write(f"      {j}. {pred['category']}: {pred['confidence']:.4f}\n")
                f.write("\n")
        
        print(f"✓ Results saved: {results_file}")
        print(f"✓ Summary saved: {summary_file}")
        
        # Save attention visualizations
        if visualize_att:
            att_dir = os.path.join(RESULTS_DIR, "attention_visualizations")
            os.makedirs(att_dir, exist_ok=True)
            
            for result in results:
                if 'attention' in result:
                    att_file = os.path.join(att_dir, f"{Path(result['filename']).stem}_attention.txt")
                    visualize_attention(result, att_file)
    
    # Final summary
    print("\n" + "="*60)
    print("2-STAGE CLASSIFICATION COMPLETE")
    print("="*60)
    print(f"\nTotal files processed: {len(results)}")
    
    # Count valid resumes vs non-resumes
    valid_resumes = [r for r in results if r['is_likely_resume']]
    non_resumes = [r for r in results if not r['is_likely_resume']]
    
    print(f"\n📊 Stage 1 Results (Resume Detection):")
    print(f"  ✅ Passed (Valid Resumes): {len(valid_resumes)}")
    print(f"  ❌ Rejected (Not Resumes): {len(non_resumes)}")
    
    if non_resumes:
        print(f"\n  Rejected Files:")
        for nr in non_resumes:
            stage1 = nr.get('stage1_detection', {})
            print(f"      • {nr['filename']}")
            print(f"        Reason: {stage1.get('verdict', 'Unknown')} (Score: {stage1.get('score', 'N/A')})")
    
    if valid_resumes:
        print(f"\n📊 Stage 2 Results (Job Category Classification):")
        print(f"\n  Category Distribution:")
        valid_categories = [r['predicted_category'] for r in valid_resumes]
        for category in sorted(set(valid_categories)):
            count = valid_categories.count(category)
            print(f"    • {category}: {count}")
        
        avg_confidence = np.mean([r['confidence'] for r in valid_resumes])
        print(f"\n  Average Classification Confidence: {avg_confidence:.4f} ({avg_confidence*100:.2f}%)")
    
    return results


def main():
    """Main entry point"""
    import sys
    
    if len(sys.argv) > 1:
        upload_folder = sys.argv[1]
    else:
        upload_folder = UPLOAD_DIR
    
    results = classify_uploaded_resumes_han(upload_folder)
    
    print("\n✓ Done!")


if __name__ == "__main__":
    main()
