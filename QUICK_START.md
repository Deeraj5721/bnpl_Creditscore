# BNPL Microservice - Quick Start Guide

## 📁 Organized Project Structure

```
bnpl_microservice/
├── 🚀 launcher.py              # START HERE - Run the server
├── 📖 README.md                # Project overview
├── 📖 QUICK_START.md           # This file
│
├── app/                        # Core application
│   ├── main.py                 # API endpoints
│   ├── enhanced_ml_scorer.py   # XGBoost ML ⭐
│   ├── ml_model.py             # ML utilities
│   ├── unified_extractor.py    # Document extraction
│   └── document_ai/            # TRUE ML models 🆕
│       └── text_ml_classifier.py
│
├── tools/                      # Development tools 🆕
│   ├── label_documents.py      # Label training data
│   └── train_payment_ai.py     # Train ML models
│
├── docs/                       # Documentation 🆕
│   ├── PROJECT_STRUCTURE.md    # Full structure
│   ├── DOCUMENT_AI_ARCHITECTURE.md
│   └── PRODUCTION_ML_STRATEGY.md
│
├── config/                     # Configuration
│   └── rules.json
│
├── data/                       # Data
│   └── labeled_docs/           # Training data
│
└── models/                     # Trained ML models
    ├── enhanced_credit_model.pkl
    └── payment_timing_ai.pkl
```

---

## 🚀 Quick Commands

### 1. Start the Server
```bash
py launcher.py
```
Then open: http://localhost:8000/docs

### 2. Train ML Models
```bash
# Step 1: Label training data
py tools/label_documents.py

# Step 2: Train payment timing AI
py tools/train_payment_ai.py
```

### 3. Test the API
Upload files at: http://localhost:8000/docs
- Use: `Testing Files/bills_mixed_6months_unicode.pdf`
- Use: `Testing Files/receipts_mixed_6months_unicode.pdf`

---

## 📚 Key Files for Your Presentation

| File | What It Does | Show This |
|------|--------------|-----------|
| `launcher.py` | Start server | "This starts the system" |
| `app/enhanced_ml_scorer.py` | XGBoost credit scoring | "XGBoost ML model" |
| `tools/train_payment_ai.py` | Train ML model | "TRUE ML training" |
| `models/payment_timing_ai.pkl` | Trained model | "Learned from data" |

---

## 🎯 Current Progress

### ✅ Completed
- [x] Project structure organized
- [x] XGBoost credit scorer working
- [x] Data labeling tool created
- [x] Training data labeled (6 examples)

### 🔄 In Progress
- [ ] Train payment timing AI model
- [ ] Integrate into main system
- [ ] Test with real bills

### ⏳ Next Steps
1. Run: `py tools/train_payment_ai.py`
2. Integrate the trained model
3. Test the full system
4. Prepare demo

---

## 📝 Development Workflow

```
1. Label data          → py tools/label_documents.py
2. Train model         → py tools/train_payment_ai.py
3. Test locally        → py launcher.py
4. Deploy to prod      → (future)
```

---

## 🆘 Need Help?

- **Structure confusion?** → Read `docs/PROJECT_STRUCTURE.md`
- **ML architecture?** → Read `docs/DOCUMENT_AI_ARCHITECTURE.md`
- **Production plan?** → Read `docs/PRODUCTION_ML_STRATEGY.md`

---

## 🎬 Ready for Presentation

**Demo Flow:**
1. Show organized structure
2. Explain ML architecture
3. Show training process: `py tools/train_payment_ai.py`
4. Start server: `py launcher.py`
5. Upload test bill → Show ML prediction
6. Explain continuous learning strategy

**Key Talking Points:**
- ✅ TRUE ML - learns from data
- ✅ XGBoost for credit scoring
- ✅ Text-based payment timing detection
- ✅ Continuous learning capability
- ✅ Production-ready architecture
