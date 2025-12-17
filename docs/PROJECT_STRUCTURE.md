# BNPL Microservice - Organized Project Structure

## Current Structure (Organized)

```
bnpl_microservice/
│
├── app/                          # Main application code
│   ├── __init__.py
│   ├── main.py                   # FastAPI endpoints ⭐ MAIN ENTRY
│   ├── utils.py                  # Core utility functions
│   ├── rules.py                  # Rules engine
│   ├── hybrid_scorer.py          # Hybrid scoring system
│   ├── ml_model.py               # ML models (credit scoring, payment timing)
│   ├── enhanced_ml_scorer.py     # Enhanced XGBoost credit scorer ⭐ ML
│   ├── unified_extractor.py      # Unified document extractor
│   ├── currency_detector.py      # Currency detection
│   │
│   └── document_ai/              # 🆕 Document AI components (TRUE ML)
│       ├── __init__.py
│       └── text_ml_classifier.py # Text-based ML classifier ⭐ TRUE ML
│
├── config/                       # Configuration files
│   └── rules.json                # Business rules configuration
│
├── data/                         # Data storage
│   ├── ml_learning.json          # ML learning data
│   ├── learned_bill_patterns.json
│   ├── learning/
│   │   └── interactions.json
│   └── labeled_docs/             # 🆕 Labeled training data
│       └── labeled_data.json     # Training examples for ML
│
├── models/                       # ML models (trained)
│   ├── credit_model.pkl          # Legacy credit model
│   ├── enhanced_credit_model.pkl # Enhanced XGBoost model ⭐
│   ├── payment_timing_classifier.pkl  # Payment timing classifier
│   └── payment_timing_ai.pkl     # 🆕 TRUE ML payment timing model ⭐
│
├── tools/                        # 🆕 Development & training tools
│   ├── label_documents.py        # Data labeling tool
│   └── train_payment_ai.py       # Train payment timing AI
│
├── scripts/                      # 🆕 Utility scripts
│   └── (training and deployment scripts)
│
├── docs/                         # 🆕 Documentation
│   ├── ARCHITECTURE.md           # System architecture
│   ├── DOCUMENT_AI_ARCHITECTURE.md  # Document AI design
│   ├── PRODUCTION_ML_STRATEGY.md    # Production ML strategy
│   ├── IMPLEMENTATION_SUMMARY.md
│   └── MIGRATION_COMPLETE.md
│
├── Testing Files/                # Test data (bills, receipts)
│   ├── bills_mixed_6months_unicode.pdf
│   └── receipts_mixed_6months_unicode.pdf
│
├── launcher.py                   # Server launcher ⭐ START HERE
├── requirements.txt              # Python dependencies
├── README.md                     # Project overview
└── PROJECT_STRUCTURE.md          # This file

```

## File Categories

### 🚀 Core Application (Start Here)
- `launcher.py` - Start the server
- `app/main.py` - API endpoints
- `config/rules.json` - Business rules

### 🤖 ML Models (Machine Learning)
- `app/enhanced_ml_scorer.py` - XGBoost credit scoring ✓ Working
- `app/ml_model.py` - ML utilities and legacy models
- `app/document_ai/text_ml_classifier.py` - TRUE ML text classifier 🆕

### 🔧 Tools (Development)
- `tools/label_documents.py` - Label training data
- `tools/train_payment_ai.py` - Train ML models 🆕

### 📊 Data
- `data/labeled_docs/` - Training data for ML
- `models/` - Trained ML model files

### 📚 Documentation
- `README.md` - Overview and usage
- `docs/DOCUMENT_AI_ARCHITECTURE.md` - AI system design
- `docs/PRODUCTION_ML_STRATEGY.md` - Production strategy

### 🧪 Testing
- `Testing Files/` - Test bills and receipts

---

## Quick Start Guide

### 1. Start the Server
```bash
py launcher.py
```

### 2. Train ML Models
```bash
# Label training data
py tools/label_documents.py

# Train payment timing AI
py tools/train_payment_ai.py
```

### 3. Test API
- Open: http://localhost:8000/docs
- Upload: Testing Files/bills_mixed_6months_unicode.pdf

---

## What Each Component Does

### Main Application (`app/`)
| File | Purpose | Status |
|------|---------|--------|
| `main.py` | API endpoints | ✅ Working |
| `utils.py` | Extraction utilities | ✅ Working |
| `enhanced_ml_scorer.py` | XGBoost credit scoring | ✅ Working |
| `unified_extractor.py` | Document extraction | ✅ Working |
| `ml_model.py` | ML utilities | ✅ Working |

### Document AI (`app/document_ai/`)
| File | Purpose | Status |
|------|---------|--------|
| `text_ml_classifier.py` | TRUE ML text classifier | 🆕 New |

### Tools (`tools/`)
| File | Purpose | Status |
|------|---------|--------|
| `label_documents.py` | Create training data | ✅ Working |
| `train_payment_ai.py` | Train ML models | 🆕 New |

### Models (`models/`)
| File | Purpose | Status |
|------|---------|--------|
| `enhanced_credit_model.pkl` | XGBoost credit model | ✅ Trained |
| `payment_timing_ai.pkl` | TRUE ML payment timing | 🔄 Training |

---

## Cleanup Recommendations

### Files to Keep
✅ All files in the structure above

### Files to Archive (Optional)
These are old/backup files you might want to move:
- `train_payment_timing_model.py` (root) → Move to `tools/`
- `apply_bulletproof_fix.py` → Archive (old patch)
- `build_exe.py` → Move to `scripts/`
- `BNPL_Microservice.spec` → Move to `scripts/`

### Folders Structure Summary
```
📁 app/               → Core application code
📁 app/document_ai/   → TRUE ML models (NEW)
📁 config/            → Configuration
📁 data/              → Training & learning data
📁 models/            → Trained ML models
📁 tools/             → Development tools (NEW)
📁 docs/              → Documentation (NEW)
📁 Testing Files/     → Test data
```

---

## Next Steps

1. ✅ Structure is now organized
2. 🔄 Train the payment timing AI model
3. 🔄 Integrate into main system
4. 🔄 Test with real bills

---

## For Your Presentation

**Focus on these files:**
1. `launcher.py` - "Start the system"
2. `app/enhanced_ml_scorer.py` - "XGBoost credit scoring"
3. `app/document_ai/text_ml_classifier.py` - "TRUE ML payment detection"
4. `models/payment_timing_ai.pkl` - "Trained ML model"

**Show this flow:**
```
Customer uploads bill
    ↓
Document AI extracts features (TRUE ML)
    ↓
Payment Timing AI predicts late/on-time (TRUE ML)
    ↓
Credit Scorer calculates risk (XGBoost ML)
    ↓
Decision: Approved/Rejected
```
