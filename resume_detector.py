"""
Stage 1: Resume vs Non-Resume Classifier
Binary classifier to detect if an image contains a resume
"""

import re
from collections import Counter
import numpy as np

class ResumeDetector:
    """
    Detect if a document is a resume using multiple heuristics:
    1. Resume-specific keywords
    2. Text length and structure
    3. Section headers
    4. Contact information patterns
    """
    
    # Resume-specific keywords (commonly found in resumes)
    RESUME_KEYWORDS = {
        'education', 'experience', 'skills', 'qualification', 'employment',
        'work', 'university', 'college', 'degree', 'bachelor', 'master',
        'phd', 'certification', 'certificate', 'project', 'projects',
        'responsibilities', 'achievements', 'objective', 'summary',
        'profile', 'career', 'professional', 'technical', 'internship',
        'training', 'awarded', 'graduated', 'gpa', 'cgpa', 'resume',
        'curriculum', 'vitae', 'cv', 'portfolio', 'languages', 'references',
        'volunteer', 'leadership', 'extracurricular', 'activities',
        'programming', 'software', 'developer', 'engineer', 'manager',
        'analyst', 'consultant', 'specialist', 'coordinator', 'director',
        'executive', 'senior', 'junior', 'associate', 'intern'
    }
    
    # Section headers commonly in resumes
    SECTION_HEADERS = {
        'education', 'experience', 'skills', 'work experience',
        'professional experience', 'employment history', 'qualifications',
        'technical skills', 'certifications', 'projects', 'achievements',
        'objective', 'summary', 'profile', 'career objective',
        'professional summary', 'contact', 'references', 'interests',
        'hobbies', 'languages', 'publications', 'awards', 'honors'
    }
    
    # Contact patterns (email, phone)
    EMAIL_PATTERN = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    PHONE_PATTERN = r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b|\b\d{10}\b|\+\d{1,3}[\s-]?\d{3,4}[\s-]?\d{3,4}[\s-]?\d{3,4}\b'
    
    # Date patterns (employment dates)
    DATE_PATTERN = r'\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[\s-]?\d{2,4}\b|\b\d{4}\s*[-–]\s*(?:\d{4}|present)\b'
    
    def __init__(self, 
                 min_words=50,
                 min_keyword_score=3,
                 min_section_score=1,
                 require_contact_info=False):
        """
        Initialize resume detector
        
        Args:
            min_words: Minimum word count for resume
            min_keyword_score: Minimum resume keywords required
            min_section_score: Minimum section headers required
            require_contact_info: Whether to require email/phone
        """
        self.min_words = min_words
        self.min_keyword_score = min_keyword_score
        self.min_section_score = min_section_score
        self.require_contact_info = require_contact_info
    
    def extract_features(self, text):
        """Extract features from text for resume detection"""
        text_lower = text.lower()
        words = text_lower.split()
        
        features = {
            'word_count': len(words),
            'char_count': len(text),
            'unique_words': len(set(words)),
            'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
        }
        
        # Keyword matching
        keyword_matches = sum(1 for keyword in self.RESUME_KEYWORDS if keyword in text_lower)
        features['keyword_score'] = keyword_matches
        features['keyword_density'] = keyword_matches / len(words) if words else 0
        
        # Section header matching
        section_matches = sum(1 for section in self.SECTION_HEADERS if section in text_lower)
        features['section_score'] = section_matches
        
        # Contact information
        features['has_email'] = bool(re.search(self.EMAIL_PATTERN, text, re.IGNORECASE))
        features['has_phone'] = bool(re.search(self.PHONE_PATTERN, text))
        features['has_contact'] = features['has_email'] or features['has_phone']
        
        # Date patterns (employment dates)
        date_matches = len(re.findall(self.DATE_PATTERN, text_lower))
        features['date_count'] = date_matches
        features['has_dates'] = date_matches >= 2  # At least 2 dates (typical for work exp)
        
        # Structural features
        lines = text.split('\n')
        features['line_count'] = len(lines)
        features['non_empty_lines'] = sum(1 for line in lines if line.strip())
        
        return features
    
    def is_resume(self, text, return_details=False):
        """
        Determine if text is from a resume
        
        Args:
            text: Preprocessed or raw text
            return_details: If True, return detailed analysis
            
        Returns:
            bool: True if likely a resume, False otherwise
            (optional) dict: Detailed analysis if return_details=True
        """
        # Handle empty or very short text
        if not text or len(text.strip()) < 20:
            if return_details:
                return False, {
                    'is_resume': False,
                    'confidence': 0.0,
                    'score': '0/6',
                    'reasons': ['Text too short or empty (less than 20 characters)'],
                    'features': {}
                }
            return False
        
        # Extract features
        features = self.extract_features(text)
        
        # Rule-based scoring
        score = 0
        max_score = 6
        reasons = []
        
        # 1. Word count check
        if features['word_count'] >= self.min_words:
            score += 1
        else:
            reasons.append(f"Too few words ({features['word_count']} < {self.min_words})")
        
        # 2. Keyword score
        if features['keyword_score'] >= self.min_keyword_score:
            score += 2  # Keywords are important
            reasons.append(f"Good keyword match ({features['keyword_score']} keywords)")
        else:
            reasons.append(f"Few resume keywords ({features['keyword_score']} < {self.min_keyword_score})")
        
        # 3. Section headers
        if features['section_score'] >= self.min_section_score:
            score += 1
            reasons.append(f"Has section headers ({features['section_score']})")
        else:
            reasons.append(f"Missing section headers ({features['section_score']} < {self.min_section_score})")
        
        # 4. Contact information
        if features['has_contact']:
            score += 1
            reasons.append("Has contact information")
        elif self.require_contact_info:
            reasons.append("Missing contact information (required)")
        
        # 5. Date patterns (employment dates)
        if features['has_dates']:
            score += 1
            reasons.append(f"Has date patterns ({features['date_count']})")
        
        # Calculate confidence
        confidence = score / max_score
        
        # Decision threshold - need at least 50% score
        is_resume = confidence >= 0.5
        
        if return_details:
            return is_resume, {
                'is_resume': is_resume,
                'confidence': confidence,
                'score': f"{score}/{max_score}",
                'reasons': reasons,
                'features': features
            }
        
        return is_resume
    
    def analyze_text(self, text):
        """
        Full analysis of text with detailed report
        
        Returns:
            dict: Comprehensive analysis
        """
        is_resume, details = self.is_resume(text, return_details=True)
        
        return {
            'verdict': 'RESUME' if is_resume else 'NOT A RESUME',
            'confidence': details['confidence'],
            'score': details['score'],
            'reasons': details['reasons'],
            'features': {
                'Word Count': details['features']['word_count'],
                'Resume Keywords Found': details['features']['keyword_score'],
                'Section Headers Found': details['features']['section_score'],
                'Has Email': details['features']['has_email'],
                'Has Phone': details['features']['has_phone'],
                'Date Patterns': details['features']['date_count']
            }
        }


def test_resume_detector():
    """Test the resume detector"""
    detector = ResumeDetector()
    
    # Test case 1: Obvious resume text
    resume_text = """
    john doe software engineer
    email johndoe email com phone 123 456 7890
    
    objective seeking position software development
    
    education
    bachelor science computer science university 2020
    
    experience
    software developer abc company 2020 2023
    developed applications using python java
    
    skills
    python java javascript react sql
    """
    
    print("Test 1: Resume Text")
    is_resume, details = detector.is_resume(resume_text, return_details=True)
    print(f"Is Resume: {is_resume}")
    print(f"Confidence: {details['confidence']:.2%}")
    print(f"Score: {details['score']}")
    print(f"Reasons: {details['reasons']}")
    print()
    
    # Test case 2: Non-resume text (random conversation)
    non_resume_text = """
    hello how are you today
    weather nice outside
    going shopping later
    """
    
    print("Test 2: Non-Resume Text")
    is_resume, details = detector.is_resume(non_resume_text, return_details=True)
    print(f"Is Resume: {is_resume}")
    print(f"Confidence: {details['confidence']:.2%}")
    print(f"Score: {details['score']}")
    print(f"Reasons: {details['reasons']}")
    print()


if __name__ == "__main__":
    test_resume_detector()
