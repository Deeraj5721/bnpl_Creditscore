# BNPL Eligibility AI Microservice v2.1

## Overview
A production-ready FastAPI microservice that uses AI and ML to determine Buy Now Pay Later (BNPL) eligibility by intelligently analyzing financial documents. **Now supports alternative credit scoring for users without bank statements and UNLIMITED bill types with auto-learning capabilities!**

## Key Features

### 🏦 Traditional Banking Path
- **🧠 AI-Powered Document Processing**: Extracts data from ANY file format (PDF, Excel, Images, CSV)
- **💰 Smart Balance-Based Approval**: Instant approval for customers with sufficient bank balance
- **📅 Secure Date Validation**: Rejects stale documents (admin-configurable age limits)
- **🤖 Hybrid AI Scoring**: Combines ML predictions with business rules intelligently

### 💡 Alternative Credit Path (ENHANCED!)
- **📄 Bill-Based Credit Scoring**: For users without bank statements
- **🔍 Content-Based Bill Detection**: Analyzes content, not filenames
- **🌟 UNLIMITED Bill Type Support**: ANY bill type (electricity, mobile, gas, water, internet, rent, etc.)
- **🎯 Dynamic Bill Detection**: Admin can add new bill types via JSON config
- **🧠 Auto-Learning System**: Learns patterns from uploaded bills automatically
- **📊 Rule + ML Hybrid**: 60% Rules + 40% ML scoring
- **📅 Multi-File Processing**: Accepts 3-6 months of same-type bills
- **🎯 Smart Validation**: Same-category enforcement, date validation
- **📈 Continuous Learning**: ML model learns from every interaction WITHOUT retraining

### 🛠️ Admin Controls
- **⚙️ Dynamic Configuration**: All business rules configurable via JSON
- **🔄 Auto-Retraining**: ML model adapts when business rules change
- **📋 Feedback System**: Manual corrections improve ML accuracy
- **📊 Learning Analytics**: Track ML improvement over time

## Quick Start

```bash
# 1. Setup
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# 2. Run
python app/main.py
# Server: http://localhost:8000
# Docs: http://localhost:8000/docs
```

## API Endpoints

### 🏦 Traditional Banking: `/check_eligibility/`
Upload bank statements and financial documents for traditional credit scoring.

**Score Range**: 550-850
**BNPL Limits**: ₹10K-₹1L

**Example Response:**
```json
{
  "eligibility_status": "eligible",
  "credit_score": {
    "final_score": 750,
    "credit_category": "Excellent"
  },
  "recommendations": {
    "bnpl_amount": 100000
  },
  "ai_features": {
    "primary_balance": 591800,
    "balance_confidence": 0.98,
    "has_valid_date": true
  }
}
```

### 💡 Alternative Credit: `/alternative_credit_check/` (NEW!)
Upload bills for alternative credit scoring (users without bank statements).

**Score Range**: 300-700
**BNPL Limits**: ₹500-₹15K
**Requirements**: 3-6 months of same-type bills

**Example Response:**
```json
{
  "status": "success",
  "user_type": "alternative_credit",
  "bill_category": "electricity_bill",
  "bills_processed": 4,

  "bills_analyzed": [
    {
      "bill_number": 1,
      "filename": "electric_june.pdf",
      "detected_type": "electricity_bill",
      "bill_date": "2024-06-15",
      "amount": 2500,
      "payment_status": "on_time"
    }
  ],

  "credit_assessment": {
    "alternative_credit_score": 520,
    "score_range": "300-700",
    "risk_category": "Low Risk",
    "score_breakdown": {
      "rule_based": {"value": 312, "weight": "60%"},
      "ml_based": {"value": 208, "weight": "40%"}
    }
  },

  "bnpl_decision": {
    "eligible": true,
    "approved_amount": 5100,
    "calculation_method": "average_bill_multiplier"
  }
}
```

### 📊 Learning & Analytics:
- `/learning_status` - Check ML learning progress and statistics (NEW!)
- `/feedback` - Provide corrections for ML improvement (NEW!)
- `/health` - System status and model retraining
- `/docs` - Interactive API documentation

## AI System Architecture

### 🏦 Traditional Banking Path
#### 4-Layer AI Extraction
1. **DataFrame Analysis** - Direct Excel processing (95% accuracy)
2. **Pattern Recognition** - Enhanced regex with Indian number formats
3. **ML-Style Analysis** - Smart number scoring and validation
4. **Contextual AI** - Document structure understanding

#### Balance-Based Tiers
- **Basic**: ₹50K+ → ₹10K BNPL limit
- **Silver**: ₹1L+ → ₹25K BNPL limit
- **Gold**: ₹2L+ → ₹50K BNPL limit
- **Platinum**: ₹5L+ → ₹1L BNPL limit

### 💡 Alternative Credit Path (ENHANCED!)
#### Unlimited Bill Type Support
1. **Multi-Layer Detection System**:
   - **Pre-configured**: Electricity, Mobile, Water, Gas bills
   - **Dynamic Types**: Admin-defined via JSON config
   - **Auto-Learned**: System learns from uploaded bills
   - **Generic Bills**: Handles ANY bill with amount/date/payment info

2. **Smart Processing Pipeline**:
   - **Content Detection** - Ignores filenames, analyzes content
   - **Pattern Recognition** - Learns from bill structure
   - **Data Extraction** - Date, amount, payment status, provider
   - **Timeline Validation** - Chronological ordering, gap detection

#### Hybrid Scoring System
- **Rule-Based (60%)**: Payment consistency, amount stability, base points
- **ML-Based (40%)**: Pattern recognition, anomaly detection, peer comparison
- **Continuous Learning**: Model improves with every interaction WITHOUT retraining

#### Supported Bill Categories (UNLIMITED!)
- **✅ Pre-configured**: Electricity, Mobile, Water, Gas, Internet
- **✅ Dynamic Addition**: ANY bill type via config
- **✅ Auto-Learning**: System learns new patterns automatically
- **✅ Generic Support**: Unknown bills with standard structure
- **✅ Examples**: Rent, Cable, Insurance, Subscription services, etc.

### 📅 Date Validation Security
- **Bank Statements**: Max 90 days old
- **Bills**: 30-45 days old (configurable per type)
- **Min Requirements**: 3-6 months (testing), scalable to 12+ months
- **No Date Found**: Immediate rejection

## File Structure

```
bnpl_microservice/
├── app/
│   ├── main.py                 # FastAPI app with dual-path processing
│   ├── utils.py                # Enhanced AI processing + Bill functions
│   ├── intelligent_extractor.py # Universal bill detection (enhanced)
│   ├── dynamic_trainer.py      # Dynamic ML training system
│   ├── rules.py                # Business rules with date validation
│   ├── ml_model.py             # ML training with AI features
│   ├── hybrid_scorer.py        # ML + Rules intelligent combination
│   ├── currency_detector.py    # Currency detection and normalization
│   └── date_service.py         # Current date with admin override
├── config/
│   └── rules.json              # All business rules + Dynamic bill config
├── data/ (ENHANCED!)
│   ├── ml_learning.json        # Continuous learning data
│   ├── learned_bill_patterns.json # Auto-learned bill patterns
│   └── feedback_corrections.json  # Manual feedback storage
├── models/
│   ├── credit_model.pkl        # Trained ML model
│   └── training_log.json       # Training history and metadata
└── Testing files/
    ├── test file 1.xlsx        # Bank statement (no dates) → REJECTED
    └── test file 1.5.xlsx      # Bank statement (with dates) → ELIGIBLE
```

## Configuration (config/rules.json)

### 🏦 Traditional Banking Configuration
#### Balance Tiers
```json
"balance_based_eligibility": {
  "min_balance_thresholds": {
    "platinum": {"balance": 500000, "bnpl_limit": 100000},
    "gold": {"balance": 200000, "bnpl_limit": 50000}
  }
}
```

### 💡 Alternative Credit Configuration (NEW!)
```json
"alternative_credit_system": {
  "enabled": true,
  "score_range": {"min": 300, "max": 700},

  "enabled_bill_categories": {
    "electricity_bill": {
      "enabled": true,
      "date_requirements": {
        "min_months_required": 3,
        "max_age_days": 45,
        "reject_if_no_date": true
      },
      "rule_scoring": {
        "base_points": 180,
        "payment_on_time_bonus": 20,
        "max_rule_points": 420
      },
      "bnpl_calculation": {
        "method": "average_bill_multiplier",
        "multipliers_by_score": {
          "300-350": 0.5,
          "550-700": 3.0
        }
      }
    }
  }
}
```

### 📅 Date Validation
```json
"date_validation_rules": {
  "enable_date_checks": true,
  "reject_if_no_date": true,
  "document_type_age_limits": {
    "bank_statement": {"max_balance_age_days": 90}
  }
}
```

## 🌟 Adding New Bill Types (Admin Guide)

### Method 1: Dynamic Configuration
Add any new bill type without code changes by editing `config/rules.json`:

```json
"dynamic_bill_types": {
  "gas_bill": {
    "enabled": true,
    "keywords": ["gas", "lpg", "cylinder", "cooking gas", "gas company"],
    "amount_patterns": ["total amount", "bill amount", "amount due"],
    "date_patterns": ["bill date", "due date", "statement date"],
    "provider_patterns": ["gas corporation", "gas company"]
  },
  "rent_receipt": {
    "enabled": true,
    "keywords": ["rent", "house rent", "monthly rent", "accommodation"],
    "amount_patterns": ["rent amount", "monthly rent", "amount paid"],
    "date_patterns": ["payment date", "receipt date"],
    "provider_patterns": ["landlord", "property"]
  }
}
```

### Method 2: Auto-Learning
1. **Upload Sample Bills**: Upload 5-10 bills of any new type
2. **System Detection**: Bills detected as "generic_bill"
3. **Pattern Learning**: System automatically learns patterns
4. **Future Recognition**: New bills of same type detected accurately

### Method 3: Generic Bill Support
- **ANY bill** with amount, date, and payment info is supported
- System intelligently extracts data from unknown bill types
- Uses fallback scoring rules for generic bills

### Supported Configurations
- **Scoring Rules**: Payment bonuses, penalties, thresholds
- **Date Validation**: Age limits, format requirements
- **BNPL Calculation**: Score-based multipliers, limits
- **Business Rules**: Late payment tolerance, minimum requirements

## Test Results

### 🏦 Traditional Banking Tests
#### Test File 1.xlsx (No Dates)
- **Balance**: ₹591,800 (PLATINUM tier)
- **Result**: ❌ **REJECTED**
- **Reason**: "Date validation failed - no date found"
- **Security**: System enforces date requirements regardless of balance

#### Test File 1.5.xlsx (With Dates)
- **Balance**: ₹591,800 (PLATINUM tier)
- **Date**: Recent (5 days old)
- **Result**: ✅ **ELIGIBLE**
- **BNPL Amount**: ₹100,000
- **ML Score**: 680+ (AI-enhanced)

### 💡 Alternative Credit Tests (NEW!)
#### 3 Electricity Bills (₹2500 avg)
- **Result**: ✅ **ELIGIBLE**
- **Score**: 520/700 (Rule: 312 + ML: 208)
- **BNPL Amount**: ₹5,100
- **Learning**: Data saved for model improvement

#### 4 Mobile Bills (Mixed dates)
- **Result**: ❌ **REJECTED**
- **Reason**: "Gap of 3 months found. Maximum allowed: 1"
- **Suggestion**: Upload consecutive months only

## System Intelligence

### Smart Extraction
- Handles Indian number formats (5,91,800)
- Works with ANY Excel structure, even "Unnamed" columns
- OCR support for images and PDFs
- Auto-detects document types with confidence scoring

### Security Features
- Rejects documents without valid dates
- Admin-configurable age limits per document type
- Balance confidence scoring prevents false extractions
- Multi-layer validation before approval

### ML Integration
- Model auto-retrains when business rules change
- Uses AI features: balance_confidence, has_valid_date, date_score_adjustment
- R² accuracy: 97.6%
- Hybrid scoring balances ML predictions with business logic

## Production Ready
- ✅ Clean, efficient architecture
- ✅ Comprehensive error handling
- ✅ Configurable business rules
- ✅ Security-first approach
- ✅ Auto-scaling ML model
- ✅ Full API documentation

## 🛠️ Admin Controls

### System Health & Learning
```bash
# Check system health
GET /health

# Check ML learning progress (NEW!)
GET /learning_status

# Force model retraining
GET /health?retrain=true
```

### Configuration Management
```bash
# Update business rules
# Edit config/rules.json → Auto-reload

# Override current date (testing)
# Set "admin_override_date" in rules.json
```

### 📋 Feedback System (NEW!)
```bash
# Provide manual corrections for ML improvement
POST /feedback
{
  "original_score": 450,
  "corrected_score": 500,
  "correction_reason": "Amount consistency was better",
  "bill_category": "electricity_bill",
  "adjustments": {
    "payment_consistency": "increase_weight",
    "amount_stability": "good_as_is"
  }
}
```

### 📊 Learning Analytics
- **Continuous Learning**: Model learns from every test interaction
- **Feedback Integration**: Manual corrections immediately improve scoring
- **Adaptive Weights**: ML weights adjust based on patterns and feedback
- **Progress Tracking**: Monitor learning improvements over time

---

## 🚀 Version 2.1 Features Summary

✅ **Dual-Path Processing**: Traditional banking + Alternative credit
✅ **UNLIMITED Bill Type Support**: ANY bill type (electricity, mobile, gas, water, rent, etc.)
✅ **Dynamic Bill Detection**: Admin can add new bill types via JSON config
✅ **Auto-Learning System**: Learns patterns from uploaded bills automatically
✅ **Multi-File Intelligence**: Single/multiple files, multi-page PDFs supported
✅ **Continuous Learning**: ML improves with every interaction WITHOUT retraining
✅ **Manual Feedback**: Correct and improve ML responses
✅ **Smart Validation**: Content-based detection, date validation
✅ **Admin Flexibility**: All rules configurable via JSON
✅ **Learning Analytics**: Track ML improvement progress
✅ **Generic Bill Support**: Handles unknown bill types intelligently

**The system now serves BOTH banked and unbanked populations with UNLIMITED bill type support and intelligent, adaptive credit assessment for ANY document type.**

## 🎯 Key Improvements in v2.1
- **🌟 Universal Bill Support**: From electricity-only to ANY bill type
- **🧠 Smart Learning**: System learns new bill patterns automatically
- **⚙️ Zero-Code Configuration**: Add new bill types via JSON only
- **🔄 No-Retrain Learning**: ML adapts without full model retraining
- **📁 Enhanced Multi-File**: Better handling of mixed document scenarios

