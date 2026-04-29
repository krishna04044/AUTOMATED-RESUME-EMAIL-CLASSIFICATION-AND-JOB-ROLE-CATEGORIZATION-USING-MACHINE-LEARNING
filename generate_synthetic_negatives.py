"""
Generate synthetic negative examples (non-resumes) for binary classification.

Strategies:
1. Random word sequences
2. Shuffled resume text (destroys structure)
3. Short texts (fragments)
4. Repeated patterns
5. Technical jargon without resume structure
"""

import json
import random
import os
from pathlib import Path

# Common words for random text generation
COMMON_WORDS = [
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "I",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "what", "so", "up", "out", "if", "about", "who", "get", "which", "go",
    "when", "make", "can", "like", "time", "no", "just", "him", "know",
    "take", "people", "into", "year", "your", "good", "some", "could", "them",
    "see", "other", "than", "then", "now", "look", "only", "come", "its",
    "over", "think", "also", "back", "after", "use", "two", "how", "our",
    "work", "first", "well", "way", "even", "new", "want", "because", "any",
    "these", "give", "day", "most", "us", "is", "was", "are", "been", "has"
]

RANDOM_TOPICS = [
    "weather", "food", "travel", "sports", "music", "movies", "books",
    "science", "history", "art", "nature", "technology", "politics",
    "economy", "health", "education", "entertainment", "fashion", "games"
]

TECHNICAL_WORDS = [
    "system", "process", "data", "analysis", "report", "document", "file",
    "information", "research", "study", "project", "program", "application",
    "development", "management", "design", "implementation", "solution",
    "framework", "architecture", "database", "server", "client", "network"
]


def generate_random_text(min_words=20, max_words=100):
    """Generate random text with no meaningful structure."""
    num_words = random.randint(min_words, max_words)
    words = random.choices(COMMON_WORDS, k=num_words)
    return " ".join(words)


def generate_shuffled_resume_text(resume_text):
    """Shuffle words in resume to destroy structure while keeping vocabulary."""
    words = resume_text.split()
    random.shuffle(words)
    # Take a random subset
    subset_size = random.randint(len(words) // 2, len(words))
    return " ".join(words[:subset_size])


def generate_short_fragment(min_words=5, max_words=30):
    """Generate very short text fragments."""
    num_words = random.randint(min_words, max_words)
    words = random.choices(COMMON_WORDS + TECHNICAL_WORDS, k=num_words)
    return " ".join(words)


def generate_repeated_pattern():
    """Generate text with repeated patterns."""
    patterns = [
        "test " * random.randint(10, 30),
        "hello world " * random.randint(10, 25),
        "sample text example " * random.randint(8, 20),
        "data information system " * random.randint(10, 25),
        " ".join([random.choice(TECHNICAL_WORDS)] * random.randint(15, 40))
    ]
    return random.choice(patterns)


def generate_topic_text(num_sentences=5):
    """Generate text about random topics (mimics articles/documents)."""
    sentences = []
    topic = random.choice(RANDOM_TOPICS)
    
    for _ in range(num_sentences):
        sentence_length = random.randint(8, 20)
        words = [topic] + random.choices(COMMON_WORDS, k=sentence_length)
        random.shuffle(words)
        sentences.append(" ".join(words) + ".")
    
    return " ".join(sentences)


def generate_form_like_text():
    """Generate text that looks like a form or document."""
    fields = [
        "name", "date", "reference", "subject", "description",
        "notes", "comments", "remarks", "details", "observations"
    ]
    
    lines = []
    for _ in range(random.randint(3, 8)):
        field = random.choice(fields)
        value = " ".join(random.choices(COMMON_WORDS, k=random.randint(3, 10)))
        lines.append(f"{field} {value}")
    
    return " ".join(lines)


def load_resume_texts(processed_resumes_path, max_resumes=500):
    """Load resume texts for shuffling."""
    resume_texts = []
    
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
                    if text and len(text) > 100:
                        resume_texts.append(text)
                        
                if len(resume_texts) >= max_resumes:
                    break
            except Exception as e:
                continue
        
        if len(resume_texts) >= max_resumes:
            break
    
    return resume_texts


def generate_synthetic_negatives(
    processed_resumes_path,
    output_dir,
    num_negatives=2000
):
    """
    Generate synthetic negative examples.
    
    Strategy distribution:
    - 30% random text
    - 25% shuffled resumes
    - 15% short fragments
    - 10% repeated patterns
    - 10% topic text
    - 10% form-like text
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading resume texts for shuffling...")
    resume_texts = load_resume_texts(processed_resumes_path, max_resumes=500)
    print(f"Loaded {len(resume_texts)} resume texts")
    
    print(f"\nGenerating {num_negatives} synthetic negative examples...")
    
    generated = 0
    strategies = {
        'random_text': int(num_negatives * 0.30),
        'shuffled_resume': int(num_negatives * 0.25),
        'short_fragment': int(num_negatives * 0.15),
        'repeated_pattern': int(num_negatives * 0.10),
        'topic_text': int(num_negatives * 0.10),
        'form_like': int(num_negatives * 0.10)
    }
    
    for strategy, count in strategies.items():
        print(f"Generating {count} examples using '{strategy}'...")
        
        for i in range(count):
            if strategy == 'random_text':
                text = generate_random_text(min_words=30, max_words=150)
            elif strategy == 'shuffled_resume':
                if resume_texts:
                    resume = random.choice(resume_texts)
                    text = generate_shuffled_resume_text(resume)
                else:
                    text = generate_random_text(min_words=30, max_words=150)
            elif strategy == 'short_fragment':
                text = generate_short_fragment(min_words=10, max_words=40)
            elif strategy == 'repeated_pattern':
                text = generate_repeated_pattern()
            elif strategy == 'topic_text':
                text = generate_topic_text(num_sentences=random.randint(3, 8))
            elif strategy == 'form_like':
                text = generate_form_like_text()
            
            # Save as JSON
            data = {
                'text': text,
                'label': 'non_resume',
                'strategy': strategy
            }
            
            output_file = output_dir / f"negative_{generated:04d}.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            generated += 1
    
    print(f"\n✓ Generated {generated} synthetic negative examples")
    print(f"✓ Saved to: {output_dir}")
    
    return generated


if __name__ == "__main__":
    # Paths
    PROCESSED_RESUMES_PATH = r"c:\Users\krish\OneDrive\Desktop\Krishnaaa (2)\Krishnaaa\Resume_Classification_System\processed_resumes"
    OUTPUT_DIR = Path(r"d:\Resume Detection Revamped\synthetic_negatives")
    
    # Generate 2000 negative examples (matching your 2005 positive examples)
    generate_synthetic_negatives(
        processed_resumes_path=PROCESSED_RESUMES_PATH,
        output_dir=OUTPUT_DIR,
        num_negatives=2000
    )
