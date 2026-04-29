# Automated Resume Classification & Job-Role Categorization

A machine-learning system that validates resumes from uploaded files and
classifies them into job-role categories.  It uses OCR for image-based
resumes, a **BiLSTM** model for resume validation, and a **Hierarchical
Attention Network (HAN)** for job-role classification — all exposed through
a **Streamlit** web interface.

---

## Project structure

```
.
├── app.py                   # Streamlit web interface
├── preprocessing.py         # Text extraction (OCR / PDF / DOCX) & cleaning
├── inference.py             # End-to-end pipeline (validate → classify)
├── models/
│   ├── __init__.py
│   ├── bilstm_validator.py  # BiLSTM resume-validator architecture (PyTorch)
│   └── han_classifier.py    # Hierarchical Attention Network (PyTorch)
├── tests/
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_inference.py
└── requirements.txt
```

---

## Features

| Feature | Detail |
|---|---|
| **File formats** | PDF, PNG, JPG, JPEG, TIFF, BMP, DOCX |
| **OCR** | Tesseract (via `pytesseract`) for image files |
| **Resume validation** | BiLSTM binary classifier; falls back to keyword heuristics in demo mode |
| **Job-role classification** | Hierarchical Attention Network (word + sentence attention); same heuristic fallback |
| **Job roles** | Data Science/ML · Software Engineering · Marketing/Sales · HR · Finance · Healthcare · Teaching · Graphic Design |
| **UI** | Streamlit — multi-file upload, confidence bar charts, CSV & JSON download |

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **System dependency:** Tesseract OCR must be installed for image files.
> ```bash
> # Ubuntu/Debian
> sudo apt-get install tesseract-ocr
> # macOS
> brew install tesseract
> ```

### 2. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## Using pre-trained weights (optional)

Place the following files in a `weights/` directory at the project root:

| File | Description |
|---|---|
| `weights/bilstm_validator.pt` | `torch.save(model.state_dict(), ...)` of a trained `BiLSTMValidator` |
| `weights/han_classifier.pt` | `torch.save(model.state_dict(), ...)` of a trained `HANClassifier` |
| `weights/vocab.json` | JSON object mapping word → integer token ID |

Without these files the system automatically runs in **heuristic (keyword-based) demo mode**, which is shown in the sidebar.

---

## Running tests

```bash
pytest tests/ -v
```

All 48 tests cover:
- Text extraction & cleaning (`test_preprocessing.py`)
- BiLSTM and HAN model forward passes & inference helpers (`test_models.py`)
- Full pipeline validation and classification (`test_inference.py`)

---

## Architecture overview

### BiLSTM Validator (`models/bilstm_validator.py`)

```
Input token IDs  →  Embedding  →  Dropout
                 →  BiLSTM (2 layers)
                 →  Mean-pool hidden states
                 →  Linear(2H → 1)  →  Sigmoid
```

Outputs a probability ∈ (0, 1) that the document is a resume.

### Hierarchical Attention Network (`models/han_classifier.py`)

```
Word level:
  token IDs  →  Embedding  →  Dropout  →  BiGRU  →  Word-Attention  →  sentence vector

Sentence level:
  sentence vectors  →  BiGRU  →  Sentence-Attention  →  document vector
  document vector   →  Linear  →  LogSoftmax over job roles
```

Captures both local (word) and global (sentence) context for accurate classification.
