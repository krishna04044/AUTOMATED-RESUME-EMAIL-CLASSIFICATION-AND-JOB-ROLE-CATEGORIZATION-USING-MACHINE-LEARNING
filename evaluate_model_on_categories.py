"""
Evaluate HAN Model on Resume Categories
Takes 5 resumes from each category, runs through the pipeline, and computes metrics
"""

import os
import json
from pathlib import Path
import random
from collections import defaultdict
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

from classify_resumes_han import HANResumeClassifier
from resume_preprocessor import process_resume

# Configuration
PROCESSED_RESUMES_PATH = r"c:\Users\krish\OneDrive\Desktop\Krishnaaa (2)\Krishnaaa\Resume_Classification_System\processed_resumes"
OUTPUT_DIR = Path(r"d:\Resume Detection Revamped\evaluation_results")
NUM_SAMPLES_PER_CATEGORY = 5
RANDOM_SEED = 42

# Set random seed
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def collect_resume_samples(processed_resumes_path, num_samples=5):
    """
    Collect sample resumes from each category.
    
    Returns:
        dict: {category: [list of file paths]}
    """
    print("Collecting resume samples from each category...")
    processed_path = Path(processed_resumes_path)
    samples = {}
    
    for category_folder in sorted(processed_path.iterdir()):
        if not category_folder.is_dir():
            continue
        
        category_name = category_folder.name
        preprocessed_dir = category_folder / "preprocessed_text"
        
        if not preprocessed_dir.exists():
            print(f"  ⚠ Skipping {category_name}: preprocessed_text folder not found")
            continue
        
        # Get all JSON files
        json_files = list(preprocessed_dir.glob("*.json"))
        
        if len(json_files) == 0:
            print(f"  ⚠ Skipping {category_name}: no JSON files found")
            continue
        
        # Sample randomly
        sample_size = min(num_samples, len(json_files))
        sampled_files = random.sample(json_files, sample_size)
        samples[category_name] = sampled_files
        
        print(f"  ✓ {category_name}: {sample_size} samples")
    
    total_samples = sum(len(files) for files in samples.values())
    print(f"\nTotal samples collected: {total_samples} from {len(samples)} categories")
    
    return samples


def load_preprocessed_resume(json_path):
    """Load a preprocessed resume JSON file."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def evaluate_model(samples, classifier):
    """
    Evaluate model on sampled resumes.
    
    Returns:
        tuple: (results_list, y_true, y_pred)
    """
    print("\n" + "="*60)
    print("EVALUATING MODEL ON SAMPLED RESUMES")
    print("="*60)
    
    results = []
    y_true = []  # Ground truth labels
    y_pred = []  # Predicted labels
    
    total_files = sum(len(files) for files in samples.values())
    processed_count = 0
    
    for category, file_paths in sorted(samples.items()):
        print(f"\nCategory: {category} ({len(file_paths)} samples)")
        
        for file_path in file_paths:
            processed_count += 1
            print(f"  [{processed_count}/{total_files}] Processing: {file_path.name}")
            
            try:
                # Load preprocessed resume
                resume_data = load_preprocessed_resume(file_path)
                resume_data['filename'] = file_path.name
                
                # Classify using HAN
                result = classifier.classify_resume(resume_data, return_attention=False, use_stage1=False)
                
                # Store results
                ground_truth = category
                predicted = result['predicted_category']
                confidence = result['confidence']
                
                is_correct = (ground_truth == predicted)
                
                results.append({
                    'filename': file_path.name,
                    'ground_truth': ground_truth,
                    'predicted': predicted,
                    'confidence': confidence,
                    'correct': is_correct,
                    'top_3_predictions': result['top_3_predictions']
                })
                
                y_true.append(ground_truth)
                y_pred.append(predicted)
                
                # Print result
                status = "✓" if is_correct else "✗"
                print(f"    {status} GT: {ground_truth} | Pred: {predicted} ({confidence:.4f})")
                
            except Exception as e:
                print(f"    ✗ Error: {e}")
                continue
    
    return results, y_true, y_pred


def compute_metrics(y_true, y_pred, categories):
    """Compute evaluation metrics."""
    print("\n" + "="*60)
    print("COMPUTING METRICS")
    print("="*60)
    
    metrics = {}
    
    # Overall accuracy
    accuracy = accuracy_score(y_true, y_pred)
    metrics['accuracy'] = accuracy
    print(f"\n✓ Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Precision, Recall, F1
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    metrics['precision'] = precision
    metrics['recall'] = recall
    metrics['f1'] = f1
    
    print(f"✓ Weighted Precision: {precision:.4f}")
    print(f"✓ Weighted Recall: {recall:.4f}")
    print(f"✓ Weighted F1-Score: {f1:.4f}")
    
    # Macro averages
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    
    metrics['precision_macro'] = precision_macro
    metrics['recall_macro'] = recall_macro
    metrics['f1_macro'] = f1_macro
    
    print(f"\n✓ Macro Precision: {precision_macro:.4f}")
    print(f"✓ Macro Recall: {recall_macro:.4f}")
    print(f"✓ Macro F1-Score: {f1_macro:.4f}")
    
    # Per-category metrics
    print("\n" + "-"*60)
    print("Per-Category Metrics")
    print("-"*60)
    
    category_report = classification_report(
        y_true, y_pred, 
        labels=categories,
        target_names=categories,
        zero_division=0,
        output_dict=True
    )
    
    metrics['category_report'] = category_report
    
    # Print top 10 best and worst categories
    category_f1 = {cat: category_report[cat]['f1-score'] 
                   for cat in categories if cat in category_report}
    
    sorted_f1 = sorted(category_f1.items(), key=lambda x: x[1], reverse=True)
    
    print("\nTop 10 Best Performing Categories:")
    for cat, f1_score in sorted_f1[:10]:
        print(f"  {cat:30s} F1: {f1_score:.4f}")
    
    print("\nTop 10 Worst Performing Categories:")
    for cat, f1_score in sorted_f1[-10:]:
        print(f"  {cat:30s} F1: {f1_score:.4f}")
    
    # Confusion matrix
    conf_matrix = confusion_matrix(y_true, y_pred, labels=categories)
    metrics['confusion_matrix'] = conf_matrix
    
    return metrics


def save_results(results, metrics, y_true, y_pred, output_dir):
    """Save evaluation results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    
    # Save detailed results as JSON
    results_file = output_dir / "detailed_results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"✓ Detailed results: {results_file}")
    
    # Save results as CSV
    results_df = pd.DataFrame(results)
    csv_file = output_dir / "detailed_results.csv"
    results_df.to_csv(csv_file, index=False)
    print(f"✓ CSV results: {csv_file}")
    
    # Save metrics
    metrics_file = output_dir / "metrics.json"
    # Convert numpy arrays to lists for JSON serialization
    metrics_json = {
        'accuracy': float(metrics['accuracy']),
        'precision': float(metrics['precision']),
        'recall': float(metrics['recall']),
        'f1': float(metrics['f1']),
        'precision_macro': float(metrics['precision_macro']),
        'recall_macro': float(metrics['recall_macro']),
        'f1_macro': float(metrics['f1_macro']),
        'category_report': metrics['category_report']
    }
    
    with open(metrics_file, 'w') as f:
        json.dump(metrics_json, f, indent=2)
    print(f"✓ Metrics: {metrics_file}")
    
    # Save confusion matrix heatmap
    try:
        categories = sorted(list(set(y_true + y_pred)))
        conf_matrix = metrics['confusion_matrix']
        
        plt.figure(figsize=(20, 18))
        sns.heatmap(
            conf_matrix, 
            annot=False,  # Too many categories to annotate
            fmt='d',
            cmap='Blues',
            xticklabels=categories,
            yticklabels=categories,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix - Resume Classification', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Category', fontsize=12)
        plt.ylabel('True Category', fontsize=12)
        plt.xticks(rotation=90, ha='right', fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        plt.tight_layout()
        
        heatmap_file = output_dir / "confusion_matrix.png"
        plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Confusion matrix heatmap: {heatmap_file}")
    except Exception as e:
        print(f"⚠ Could not generate confusion matrix heatmap: {e}")
    
    # Generate summary report
    summary_file = output_dir / "evaluation_summary.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("HAN MODEL EVALUATION SUMMARY\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Total Samples: {len(results)}\n")
        f.write(f"Categories: {len(set(y_true))}\n")
        f.write(f"Samples per Category: {NUM_SAMPLES_PER_CATEGORY}\n\n")
        
        f.write("-"*60 + "\n")
        f.write("OVERALL METRICS\n")
        f.write("-"*60 + "\n")
        f.write(f"Accuracy:          {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)\n")
        f.write(f"Weighted Precision: {metrics['precision']:.4f}\n")
        f.write(f"Weighted Recall:    {metrics['recall']:.4f}\n")
        f.write(f"Weighted F1-Score:  {metrics['f1']:.4f}\n\n")
        f.write(f"Macro Precision:    {metrics['precision_macro']:.4f}\n")
        f.write(f"Macro Recall:       {metrics['recall_macro']:.4f}\n")
        f.write(f"Macro F1-Score:     {metrics['f1_macro']:.4f}\n\n")
        
        # Correct vs incorrect
        correct = sum(1 for r in results if r['correct'])
        incorrect = len(results) - correct
        f.write(f"Correct Predictions:   {correct} ({correct/len(results)*100:.2f}%)\n")
        f.write(f"Incorrect Predictions: {incorrect} ({incorrect/len(results)*100:.2f}%)\n\n")
        
        # Average confidence
        avg_confidence = np.mean([r['confidence'] for r in results])
        f.write(f"Average Confidence: {avg_confidence:.4f} ({avg_confidence*100:.2f}%)\n\n")
        
        # Per-category breakdown
        f.write("-"*60 + "\n")
        f.write("PER-CATEGORY METRICS\n")
        f.write("-"*60 + "\n\n")
        
        category_report = metrics['category_report']
        categories = sorted([cat for cat in category_report.keys() 
                           if cat not in ['accuracy', 'macro avg', 'weighted avg']])
        
        f.write(f"{'Category':<30} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}\n")
        f.write("-"*80 + "\n")
        
        for cat in categories:
            if cat in category_report:
                report = category_report[cat]
                f.write(f"{cat:<30} {report['precision']:<12.4f} {report['recall']:<12.4f} "
                       f"{report['f1-score']:<12.4f} {int(report['support']):<10}\n")
    
    print(f"✓ Summary report: {summary_file}")


def main():
    print("="*60)
    print("HAN MODEL EVALUATION ON RESUME CATEGORIES")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Samples per category: {NUM_SAMPLES_PER_CATEGORY}")
    print(f"  Random seed: {RANDOM_SEED}")
    print(f"  Dataset path: {PROCESSED_RESUMES_PATH}")
    print(f"  Output directory: {OUTPUT_DIR}")
    
    # Step 1: Collect samples
    samples = collect_resume_samples(PROCESSED_RESUMES_PATH, NUM_SAMPLES_PER_CATEGORY)
    
    if not samples:
        print("\n✗ No samples collected. Exiting.")
        return
    
    # Step 2: Load HAN classifier
    print("\n" + "="*60)
    print("LOADING HAN CLASSIFIER")
    print("="*60)
    classifier = HANResumeClassifier()
    
    # Step 3: Evaluate model
    results, y_true, y_pred = evaluate_model(samples, classifier)
    
    if not results:
        print("\n✗ No results to evaluate. Exiting.")
        return
    
    # Step 4: Compute metrics
    categories = sorted(list(samples.keys()))
    metrics = compute_metrics(y_true, y_pred, categories)
    
    # Step 5: Save results
    save_results(results, metrics, y_true, y_pred, OUTPUT_DIR)
    
    # Final summary
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print(f"\n✓ Total samples evaluated: {len(results)}")
    print(f"✓ Overall accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"✓ Results saved to: {OUTPUT_DIR}")
    print("\n✓ Done!")


if __name__ == "__main__":
    main()
