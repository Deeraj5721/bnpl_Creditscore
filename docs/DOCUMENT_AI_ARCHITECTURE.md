# Full Document AI Architecture - 95% ML Powered

## Vision
Replace ALL hardcoded rules with ML models that learn from data.

## Current State vs Target

| Component | Current | Target (95% ML) |
|-----------|---------|----------------|
| Fine Detection | Keyword matching "fine", "late" | Text classifier learns patterns |
| Amount Extraction | Regex patterns | NER model learns amounts |
| Date Extraction | Regex patterns | NER model learns dates |
| Late Payment Detection | `if fine > 0` rule | ML learns from text+dates |
| Credit Scoring | XGBoost ✓ | Enhanced multi-model ensemble ✓ |
| Bill Category | Keyword matching | CNN image classifier |

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT: Bill/Receipt PDF                   │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              STAGE 1: Document Understanding                 │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  Text Extraction (pdfplumber - keep this)             │ │
│  └────────────────────────────────────────────────────────┘ │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              STAGE 2: ML Feature Extraction                  │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  🤖 NER Model (spaCy Custom)                         │   │
│  │  - Learns to extract: amounts, dates, bill numbers  │   │
│  │  - No regex! Learns from labeled examples           │   │
│  │  CPU: ~500ms per document                           │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  🤖 Text Classifier (TF-IDF + RandomForest)         │   │
│  │  - Learns document type: bill vs receipt            │   │
│  │  - Learns bill category: electricity, mobile, etc   │   │
│  │  CPU: ~50ms per document                            │   │
│  └──────────────────────────────────────────────────────┘   │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│         STAGE 3: Payment Timing Classification               │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  🤖 Late Payment Detector (Text + Features)         │   │
│  │  Input: Raw text + extracted features               │   │
│  │  Output: on_time / late + confidence                │   │
│  │  Model: Gradient Boosting on combined features      │   │
│  │  CPU: ~100ms                                         │   │
│  └──────────────────────────────────────────────────────┘   │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│            STAGE 4: Credit Score Prediction                  │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  🤖 Enhanced Credit Scorer (XGBoost Ensemble)       │   │
│  │  Already implemented! ✓                              │   │
│  └──────────────────────────────────────────────────────┘   │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                  OUTPUT: Credit Decision                     │
└─────────────────────────────────────────────────────────────┘
```

## Implementation Plan (2 Days)

### Day 1 Morning (4 hours): NER Model for Extraction
**Goal**: Replace regex with ML-based entity extraction

```python
# app/document_ai/ner_extractor.py
import spacy
from spacy.training import Example

class MLEntityExtractor:
    """
    TRUE ML: Learns to extract amounts, dates, bill numbers
    Training: 50-100 labeled examples per entity type
    CPU Training: ~10 minutes
    CPU Inference: ~500ms per document
    """
```

**Training Data**: Your test bills (we'll label them)

### Day 1 Afternoon (4 hours): Text Classifiers
**Goal**: Replace keyword matching with ML classifiers

```python
# app/document_ai/text_classifiers.py

class DocumentTypeClassifier:
    """Learns: Is this a bill or receipt?"""
    # TF-IDF + Logistic Regression
    # Training: 20-30 examples
    # CPU: ~50ms inference

class BillCategoryClassifier:
    """Learns: Electricity, Mobile, Rent, etc?"""
    # TF-IDF + Random Forest
    # Training: 10-20 examples per category
    # CPU: ~50ms inference
```

### Day 2 Morning (4 hours): Payment Timing AI
**Goal**: TRUE ML late payment detection

```python
# app/document_ai/payment_timing_ai.py

class PaymentTimingAI:
    """
    Multi-modal learning:
    - Text features (TF-IDF on bill+receipt text)
    - Numerical features (date differences, amount ratios)
    - Combined model (Gradient Boosting)

    Learns patterns like:
    - "Late Payment Fee" in text → late
    - "Paid late" in text → late
    - Date difference > 0 + higher paid amount → late
    - Discovers NEW patterns we didn't think of!
    """
```

### Day 2 Afternoon (4 hours): Integration & Testing
- Connect all ML models
- Remove hardcoded rules
- Test with your data
- Performance optimization

## Models to Implement

### 1. NER Extractor (Priority: HIGH)
```python
Entities to Learn:
- MONEY: "₹1,650.00", "$100.50"
- DATE: "20 May 2025", "2025-05-20"
- BILL_NUM: "BES/2025/05/20000"
- FINE: "₹100.00" (when in context of "late fee")

Training: Use spaCy's EntityRecognizer
Data: 50 labeled bills (we'll create from your test files)
```

### 2. Text Classifiers (Priority: HIGH)
```python
Classifier A: Document Type
- Classes: ['bill', 'receipt']
- Features: TF-IDF on full text
- Model: Logistic Regression
- Training: 30 examples total

Classifier B: Bill Category
- Classes: ['electricity', 'mobile', 'rent', 'water', 'gas']
- Features: TF-IDF on full text
- Model: Random Forest
- Training: 50 examples total
```

### 3. Payment Timing AI (Priority: CRITICAL)
```python
Multimodal Model:
- Text branch: TF-IDF vectorizer (learns keywords)
- Numerical branch: [days_diff, amount_ratio, ...]
- Fusion: Concatenate → Gradient Boosting
- Output: late/on_time + confidence

This learns:
- Text patterns: "late", "fine", "penalty" → late
- Numerical patterns: paid > bill → late
- Combined patterns: "paid after" + days_diff > 0 → late
```

### 4. Enhanced Credit Scorer (DONE ✓)
Already implemented with XGBoost!

## Training Data Requirements

### Minimum Viable Dataset:
- **30 bills** (10 electricity, 10 mobile, 10 rent)
- **30 receipts** (matched to bills above)
- **Labels**:
  - Document type (bill/receipt)
  - Category (electricity/mobile/rent)
  - Payment timing (on_time/late)
  - Extracted entities (amounts, dates)

### Your Test Data:
You have `bills_mixed_6months_unicode.pdf` and `receipts_mixed_6months_unicode.pdf`
- 6 bills + 6 receipts = **12 documents**
- We need to create variations to reach 30

### Solution: Data Augmentation
```python
# Create synthetic variations:
1. Change amounts: ₹1650 → ₹1750, ₹1850
2. Change dates: May → June, July
3. Add noise: OCR-like errors
4. Rephrase: "Late Payment Fee" → "Penalty for Late Payment"

From 12 real docs → Generate 60 training examples
```

## CPU Optimization Strategy

Since no GPU:
1. ✓ Use scikit-learn models (CPU-optimized)
2. ✓ TF-IDF instead of word embeddings
3. ✓ Random Forest / Gradient Boosting (CPU-friendly)
4. ✓ spaCy NER (efficient CPU inference)
5. ✗ NO transformers (BERT, LayoutLM) - too slow on CPU

## Performance Targets

| Operation | Target Time (CPU) |
|-----------|------------------|
| PDF text extraction | 200ms |
| NER extraction | 500ms |
| Text classification | 50ms |
| Payment timing AI | 100ms |
| Credit scoring | 50ms |
| **Total per document** | **~1 second** |

## Success Criteria (95% ML)

Components that are ML:
- ✓ Credit scoring (20%)
- ✓ NER extraction (20%)
- ✓ Document classification (15%)
- ✓ Category classification (15%)
- ✓ Payment timing detection (25%)
- **Total: 95% ML**

Only 5% non-ML:
- PDF text extraction (pdfplumber)
- Basic preprocessing (lowercasing, etc.)

## Next Steps

1. **Create training data labeling tool**
2. **Label your 12 documents + generate augmented data**
3. **Train all 4 ML models**
4. **Remove ALL hardcoded rules**
5. **Integration testing**
6. **Demo for presentation**

## Timeline

```
Day 1:
09:00 - Create data labeling tool
10:00 - Label 12 real documents
11:00 - Data augmentation script
12:00 - Lunch
13:00 - Train NER model
15:00 - Train text classifiers
17:00 - Test models individually

Day 2:
09:00 - Train payment timing AI
11:00 - Remove hardcoded rules
12:00 - Lunch
13:00 - Integration testing
15:00 - Fix bugs
16:00 - Performance optimization
17:00 - Final demo prep
```

## Risk Mitigation

**Risk**: Models don't perform well with limited data
**Mitigation**:
- Data augmentation
- Transfer learning from pre-trained spaCy models
- Ensemble multiple simple models

**Risk**: Too slow on CPU
**Mitigation**:
- Model quantization
- Batch processing
- Caching predictions

**Risk**: Not enough time
**Mitigation**:
- Prioritize: Payment timing AI (most important)
- Can keep some rule-based as fallback
- Focus on demo-able features

## Expected Outcome

After 2 days:
- 95% ML-powered system
- No `if fine > 0 then late` rules
- Models learn from data
- Impressive for presentation
- Production-ready with retraining capability

Ready to start?
