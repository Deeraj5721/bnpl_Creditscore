# BNPL Microservice - Current Architecture

## Project Goal
**Dynamic ML-based API to check eligibility and give credit scores based on bill/receipt analysis**

---

## Current System Components

### 1. **API Layer** (`app/main.py` - 39KB)
- **FastAPI endpoints:**
  - `/bank_statement_check/` - Traditional credit scoring (300-850 range)
  - `/alternative_credit_check/` - Bill-based credit scoring (300-700 range)
- **Flow:**
  1. Receives uploaded files (PDFs/images)
  2. Extracts text from documents
  3. Categorizes as bills/receipts
  4. Processes and scores
  5. Returns eligibility + credit score

### 2. **Extraction Layer** (`app/unified_extractor.py` - 33KB)
- **Classes:**
  - `UnifiedExtractor` - Main extraction engine
  - `ExtractedReceipt` - Receipt data structure
- **Functions:** 26 total
- **Current Method:** Pattern-based extraction with keyword scoring
- **Extracts:**
  - Dates (bill date, due date, payment date)
  - Amounts (bill amount, paid amount, original amount, fines)
  - Vendor info
  - Payment methods
  - Categories

**⚠️ LIMITATION:** Uses hardcoded keywords - NOT truly dynamic

### 3. **ML Scoring Layer** (`app/ml_model.py` - 28KB)
- **Model:** Random Forest Regressor (150 trees)
- **Functions:** 12 total including:
  - `predict_credit_score()` - Main prediction
  - `adaptive_train_model()` - Model retraining
  - `retrain_with_recent_data()` - Incremental learning
  - `check_retrain_needed()` - Checks if retraining needed
- **Features Used:**
  - total_amount, overdue_count, avg_monthly, income
  - primary_balance, balance_confidence
  - has_valid_date, date_score_adjustment
  - payment_consistency, has_late_fees, receipt_match_confidence
- **Training:**
  - Automatic every 50 API calls
  - Every 30 days
  - When rules change
  - When 100+ new samples accumulated

### 4. **Rules Engine** (`app/rules.py` - 17KB)
- **Configuration:** `config/rules.json` (21KB)
- **Functions:** 10 total
- **Rules:**
  - Eligibility criteria (income, credit score thresholds)
  - Balance-based eligibility (4 tiers: basic, silver, gold, platinum)
  - Payment behavior scoring
  - Late payment penalties (MAX 1 late payment allowed)
  - BNPL amount calculation

### 5. **Hybrid Scoring** (`app/hybrid_scorer.py` - 20KB)
- **Class:** `HybridScorer`
- **Combines:**
  - ML predictions (40% weight)
  - Rule-based scores (60% weight)
- **Receipt verification bonuses**
- **Payment behavior analysis**

### 6. **Utilities** (`app/utils.py` - 71KB)
- **Functions:** 37 total
- **Includes:**
  - File processing
  - Date/amount extraction helpers
  - Payment status detection
  - Bill validation
  - Learning data storage

### 7. **Data Storage**
- **Training data:** `data/training_data.csv`, `data/enhanced_bills_dataset.csv`
- **Learning data:** `data/learning/interactions.json` (auto-saved)
- **Model:** `data/credit_score_model.pkl`
- **Patterns:** `data/learned_bill_patterns.json`

---

## Current Data Flow

```
User Upload → FastAPI Endpoint
    ↓
PDF/Image Processing (pdfplumber)
    ↓
Text Extraction
    ↓
Document Classification (Bill vs Receipt)
    ↓
┌─────────────────┐         ┌──────────────────┐
│ Bill Extraction │         │ Receipt Extraction│
│ (unified_extractor)       │ (unified_extractor)
└────────┬────────┘         └────────┬─────────┘
         │                           │
         └───────────┬───────────────┘
                     ↓
           Bill-Receipt Matching
                     ↓
           Payment Behavior Analysis
                     ↓
         ┌───────────┴────────────┐
         │                        │
    ML Scoring              Rules Scoring
    (ml_model.py)          (rules.py)
         │                        │
         └───────────┬────────────┘
                     ↓
           Hybrid Scoring Combination
                     ↓
         Eligibility Check + BNPL Amount
                     ↓
              JSON Response
```

---

## Current Limitations

### ❌ **Not Truly Dynamic:**
1. **Hardcoded Keywords:** Uses fixed list of keywords for extraction
   - Example: "bill date", "due date", "total amount"
   - Fails on: "Invoice Date", "Payment Deadline", "Payable Sum"

2. **Regex-Based Patterns:** Date/amount extraction relies on regex
   - Fails on unusual formats or typos

3. **No Semantic Understanding:**
   - Doesn't understand "Amount to Pay" ≈ "Total Payable"
   - Doesn't understand "Receipt Date" ≈ "Payment Date"

4. **No Visual Layout Understanding:**
   - Can't handle scanned/OCR documents with poor text quality
   - Doesn't use visual position of fields

### ✅ **What Works Well:**
1. ML model trains automatically
2. Hybrid scoring combines ML + Rules effectively
3. Receipt verification and payment timing detection
4. Late payment tracking and rejection logic
5. Multi-format PDF handling (to some extent)

---

## Required Enhancements for TRUE Dynamic ML

### **Phase 1: Semantic Extraction Layer**
- Add sentence-transformers for semantic keyword matching
- Replace hardcoded keywords with learned embeddings
- Semantic similarity matching (0.7+ threshold)

### **Phase 2: NER-Based Entity Extraction**
- Add spaCy NER model
- Auto-detect DATE and MONEY entities
- No keyword lists needed

### **Phase 3: Active Learning**
- Log extraction failures
- Retrain extraction models from failures
- Improve patterns automatically

### **Phase 4: Visual Understanding (Optional)**
- LayoutLM for document layout understanding
- OCR-independent extraction
- Handles scanned/photographed bills

---

## Success Metrics

### Current:
- ✅ Standard Indian bills: 90% success
- ⚠️  New formats: 60-70% success
- ❌ Unusual formats: 30-40% success

### Target (After Enhancement):
- ✅ Standard bills: 98% success
- ✅ New formats: 90% success
- ✅ Unusual formats: 80% success
- ✅ OCR/Scanned: 70% success

---

## Files to Modify for TRUE Dynamic ML

1. **app/unified_extractor.py** - Add semantic matching + NER
2. **app/utils.py** - Update helper functions
3. **app/ml_model.py** - Add extraction failure tracking
4. **NEW: app/semantic_extractor.py** - Semantic ML extraction
5. **NEW: app/ner_extractor.py** - NER-based extraction
6. **config/extraction_config.json** - Store learned patterns

---

## Next Steps
1. ✅ Map complete architecture (DONE)
2. ⏳ Install ML libraries (sentence-transformers, spaCy)
3. ⏳ Implement semantic extraction layer
4. ⏳ Implement NER fallback
5. ⏳ Add active learning loop
6. ⏳ Test with all format variations
