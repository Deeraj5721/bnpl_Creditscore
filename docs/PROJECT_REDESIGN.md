# 🏗️ BNPL Microservice - Complete Redesign (ML-Powered)

## Project Vision
A **fully ML-powered** credit assessment system that:
- Uses deep learning for ALL document understanding
- Continuously learns from every transaction
- Maintains backward compatibility with existing alternative credit endpoint
- Provides admin flexibility through configurable rules
- Handles ANY document format intelligently

---

## 📁 New Project Structure

```
bnpl_microservice/
│
├── app/
│   ├── main.py                          # FastAPI app (enhanced)
│   │
│   ├── api/                             # API layer (NEW)
│   │   ├── __init__.py
│   │   ├── v1/                          # API v1 (backward compatible)
│   │   │   ├── __init__.py
│   │   │   └── endpoints/
│   │   │       ├── __init__.py
│   │   │       ├── credit_check.py      # /alternative_credit_check (existing)
│   │   │       └── health.py            # Health check endpoint
│   │   │
│   │   ├── v2/                          # API v2 (NEW ML-powered)
│   │   │   ├── __init__.py
│   │   │   └── endpoints/
│   │   │       ├── __init__.py
│   │   │       ├── ml_credit_check.py   # NEW: Fully ML-powered endpoint
│   │   │       ├── admin.py             # Admin rule management
│   │   │       ├── training.py          # Model training management
│   │   │       └── analytics.py         # Model performance analytics
│   │   │
│   │   └── middleware/                  # API middleware
│   │       ├── __init__.py
│   │       ├── auth.py                  # Authentication
│   │       ├── rate_limit.py            # Rate limiting
│   │       └── logging.py               # Request logging
│   │
│   ├── ml/                              # ML Core (NEW)
│   │   ├── __init__.py
│   │   │
│   │   ├── extractors/                  # Document extraction models
│   │   │   ├── __init__.py
│   │   │   ├── base_extractor.py        # Base class
│   │   │   ├── layout_model.py          # LayoutLM-based extractor
│   │   │   ├── donut_extractor.py       # Donut model extractor
│   │   │   ├── legacy_extractor.py      # Current unified_extractor (wrapped)
│   │   │   └── ensemble_extractor.py    # Combines multiple extractors
│   │   │
│   │   ├── models/                      # ML models
│   │   │   ├── __init__.py
│   │   │   ├── credit_scorer.py         # Deep learning credit model
│   │   │   ├── matcher.py               # Neural bill-receipt matcher
│   │   │   ├── payment_classifier.py    # Payment timing classifier (enhanced)
│   │   │   ├── anomaly_detector.py      # Fraud/anomaly detection
│   │   │   └── category_classifier.py   # Bill category classifier
│   │   │
│   │   ├── training/                    # Training pipeline
│   │   │   ├── __init__.py
│   │   │   ├── trainer.py               # Main training orchestrator
│   │   │   ├── data_loader.py           # Data loading & augmentation
│   │   │   ├── validator.py             # Model validation
│   │   │   ├── scheduler.py             # Training scheduler
│   │   │   └── continuous_learner.py    # Online learning system
│   │   │
│   │   ├── monitoring/                  # Model monitoring
│   │   │   ├── __init__.py
│   │   │   ├── performance_tracker.py   # Track model metrics
│   │   │   ├── drift_detector.py        # Detect model drift
│   │   │   └── alerting.py              # Alert system
│   │   │
│   │   └── inference/                   # Model serving
│   │       ├── __init__.py
│   │       ├── predictor.py             # Prediction service
│   │       ├── model_registry.py        # Model versioning
│   │       └── cache.py                 # Prediction caching
│   │
│   ├── rules/                           # Rules engine (ENHANCED)
│   │   ├── __init__.py
│   │   ├── engine.py                    # Dynamic rule engine
│   │   ├── compiler.py                  # Rule compilation
│   │   ├── executor.py                  # Rule execution
│   │   ├── validator.py                 # Rule validation
│   │   ├── templates.py                 # Pre-built templates
│   │   └── legacy_rules.py              # Current rules.py (wrapped)
│   │
│   ├── data/                            # Data handling (NEW)
│   │   ├── __init__.py
│   │   ├── collectors/                  # Data collection
│   │   │   ├── __init__.py
│   │   │   ├── document_collector.py
│   │   │   ├── feedback_collector.py
│   │   │   └── outcome_collector.py
│   │   │
│   │   ├── processors/                  # Data processing
│   │   │   ├── __init__.py
│   │   │   ├── universal_handler.py     # Universal format handler
│   │   │   ├── pdf_processor.py
│   │   │   ├── image_processor.py
│   │   │   ├── excel_processor.py
│   │   │   └── text_processor.py
│   │   │
│   │   └── storage/                     # Data storage
│   │       ├── __init__.py
│   │       ├── document_store.py        # Document storage
│   │       ├── training_store.py        # Training data storage
│   │       └── prediction_store.py      # Prediction history
│   │
│   ├── core/                            # Core utilities (REFACTORED)
│   │   ├── __init__.py
│   │   ├── config.py                    # Configuration management
│   │   ├── logging.py                   # Enhanced logging
│   │   ├── exceptions.py                # Custom exceptions
│   │   └── utils.py                     # General utilities (from current utils.py)
│   │
│   ├── schemas/                         # Pydantic schemas (NEW)
│   │   ├── __init__.py
│   │   ├── requests.py                  # API request schemas
│   │   ├── responses.py                 # API response schemas
│   │   ├── models.py                    # ML model schemas
│   │   └── rules.py                     # Rule schemas
│   │
│   └── services/                        # Business logic (NEW)
│       ├── __init__.py
│       ├── credit_service.py            # Credit assessment service
│       ├── document_service.py          # Document processing service
│       ├── training_service.py          # Training management service
│       └── admin_service.py             # Admin operations service
│
├── config/                              # Configuration
│   ├── rules.json                       # Current rules (kept for v1)
│   ├── rules_v2.json                    # NEW: Enhanced rules for v2
│   ├── ml_config.yaml                   # ML model configurations
│   ├── training_config.yaml             # Training configurations
│   └── api_config.yaml                  # API configurations
│
├── data/                                # Data storage
│   ├── raw/                             # Raw uploaded documents
│   ├── processed/                       # Processed data
│   ├── training/                        # Training datasets
│   │   ├── documents/                   # Document training data
│   │   ├── credit_scores/               # Credit scoring training data
│   │   ├── matches/                     # Bill-receipt matches
│   │   └── augmented/                   # Augmented data
│   ├── feedback/                        # User feedback & corrections
│   └── outcomes/                        # Actual outcomes (for learning)
│
├── models/                              # Model storage
│   ├── extractors/                      # Document extraction models
│   │   ├── layout_model_v1.pt
│   │   ├── donut_model_v1.pt
│   │   └── legacy_extractor.pkl
│   ├── credit_models/                   # Credit scoring models
│   │   ├── credit_net_v1.pt
│   │   ├── credit_net_v2.pt
│   │   └── credit_model.pkl             # Current model (kept)
│   ├── matchers/                        # Matching models
│   │   ├── siamese_matcher_v1.pt
│   │   └── payment_timing_classifier.pkl # Current model (kept)
│   ├── metadata/                        # Model metadata
│   │   ├── model_registry.json
│   │   └── performance_history.json
│   └── checkpoints/                     # Training checkpoints
│
├── logs/                                # Application logs
│   ├── app/                             # Application logs
│   ├── training/                        # Training logs
│   ├── predictions/                     # Prediction logs
│   └── monitoring/                      # Monitoring logs
│
├── tests/                               # Test suite
│   ├── unit/                            # Unit tests
│   │   ├── test_extractors.py
│   │   ├── test_models.py
│   │   ├── test_rules.py
│   │   └── test_services.py
│   ├── integration/                     # Integration tests
│   │   ├── test_api.py
│   │   ├── test_training.py
│   │   └── test_end_to_end.py
│   └── fixtures/                        # Test data
│       ├── sample_bills/
│       └── sample_receipts/
│
├── scripts/                             # Utility scripts
│   ├── migrate_v1_to_v2.py             # Migration script
│   ├── train_model.py                   # Manual training script
│   ├── evaluate_model.py                # Model evaluation script
│   ├── deploy_model.py                  # Model deployment script
│   └── generate_synthetic_data.py       # Data generation
│
├── docker/                              # Docker configurations
│   ├── Dockerfile                       # Main dockerfile
│   ├── Dockerfile.training              # Training dockerfile
│   ├── docker-compose.yml               # Docker compose
│   └── docker-compose.dev.yml           # Development compose
│
├── docs/                                # Documentation
│   ├── API_v1.md                        # API v1 docs
│   ├── API_v2.md                        # API v2 docs
│   ├── ML_MODELS.md                     # ML models documentation
│   ├── TRAINING_GUIDE.md                # Training guide
│   ├── ADMIN_GUIDE.md                   # Admin guide
│   └── MIGRATION_GUIDE.md               # v1 to v2 migration
│
├── notebooks/                           # Jupyter notebooks (NEW)
│   ├── data_exploration.ipynb
│   ├── model_experiments.ipynb
│   └── performance_analysis.ipynb
│
├── requirements/                        # Requirements (split)
│   ├── base.txt                         # Base requirements
│   ├── ml.txt                           # ML-specific requirements
│   ├── dev.txt                          # Development requirements
│   └── prod.txt                         # Production requirements
│
├── .env.example                         # Environment variables template
├── .gitignore                           # Git ignore
├── pyproject.toml                       # Project metadata
├── setup.py                             # Package setup
└── README.md                            # Main readme
```

---

## 🔄 Migration Strategy: Coexistence of Old & New

### Backward Compatibility Approach

```python
# app/main.py - Enhanced with versioning

from fastapi import FastAPI
from app.api.v1.endpoints import credit_check as v1_credit_check
from app.api.v2.endpoints import ml_credit_check as v2_ml_credit_check

app = FastAPI(
    title="BNPL Eligibility Service",
    version="2.0.0",
    description="ML-Powered Credit Assessment (v1 & v2 available)"
)

# ============================================================================
# API v1 - EXISTING FUNCTIONALITY (Backward Compatible)
# ============================================================================

@app.post("/api/v1/alternative_credit_check/")
async def alternative_credit_check_v1(files: List[UploadFile] = File(...)):
    """
    LEGACY ENDPOINT - Uses current rule-based + simple ML approach
    Maintained for backward compatibility
    """
    return await v1_credit_check.process(files)


# Alias for default route (v1 by default for backward compatibility)
@app.post("/alternative_credit_check/")
async def alternative_credit_check(files: List[UploadFile] = File(...)):
    """
    Default endpoint - Routes to v1 for backward compatibility
    """
    return await alternative_credit_check_v1(files)


# ============================================================================
# API v2 - NEW ML-POWERED FUNCTIONALITY
# ============================================================================

@app.post("/api/v2/credit_check/")
async def credit_check_v2(
    request: CreditCheckRequest,
    use_ml: bool = True,
    model_version: Optional[str] = "latest"
):
    """
    NEW ML-POWERED ENDPOINT
    - Fully ML-based document extraction (LayoutLM)
    - Deep learning credit scoring
    - Neural bill-receipt matching
    - Continuous learning enabled
    """
    return await v2_ml_credit_check.process(
        request=request,
        use_ml=use_ml,
        model_version=model_version
    )


@app.post("/api/v2/credit_check/batch/")
async def batch_credit_check_v2(requests: List[CreditCheckRequest]):
    """
    Batch processing - NEW feature
    """
    return await v2_ml_credit_check.process_batch(requests)


# ============================================================================
# ADMIN ENDPOINTS - Rule Management
# ============================================================================

@app.post("/api/admin/rules/")
async def create_rule(rule: RuleDefinition, admin: AdminUser = Depends(verify_admin)):
    """
    Create custom credit scoring rule
    """
    from app.services.admin_service import AdminService
    return await AdminService.create_rule(rule)


@app.get("/api/admin/rules/")
async def list_rules(admin: AdminUser = Depends(verify_admin)):
    """
    List all active rules
    """
    from app.services.admin_service import AdminService
    return await AdminService.list_rules()


# ============================================================================
# TRAINING & MONITORING ENDPOINTS
# ============================================================================

@app.post("/api/training/trigger/")
async def trigger_training(
    model_type: str,
    training_config: TrainingConfig,
    admin: AdminUser = Depends(verify_admin)
):
    """
    Manually trigger model training
    """
    from app.services.training_service import TrainingService
    return await TrainingService.trigger_training(model_type, training_config)


@app.get("/api/monitoring/performance/")
async def get_model_performance(
    model_type: str,
    time_range: str = "7d"
):
    """
    Get model performance metrics
    """
    from app.ml.monitoring.performance_tracker import PerformanceTracker
    return PerformanceTracker.get_metrics(model_type, time_range)
```

---

## 🔧 Key Design Principles

### 1. **ML-First, Rules-Second**
```
Decision Flow (v2):

  User Upload
       ↓
  [Universal Document Handler] ← ML-powered
       ↓
  [LayoutLM Extractor] ← Deep learning
       ↓
  [Credit Scoring Neural Net] ← Primary score
       ↓
  [Admin Rules Engine] ← Fine-tuning adjustments
       ↓
  Final Score + Explanation
```

### 2. **Gradual Migration Path**
```
Phase 1: Both v1 and v2 run in parallel
  - v1: Current users (no changes)
  - v2: New users + opt-in migration

Phase 2: Shadow mode testing
  - v1: Primary (returns result to user)
  - v2: Runs silently, compares results

Phase 3: Gradual rollout
  - 10% traffic → v2
  - 50% traffic → v2
  - 100% traffic → v2
  - v1 deprecated (but kept for 6 months)
```

### 3. **Continuous Learning Pipeline**
```
Every Prediction:
  1. User uploads documents
  2. ML models make predictions
  3. Log prediction (features + score + confidence)
  4. [WAIT] Collect actual outcome (days/weeks later)
  5. Calculate prediction error
  6. Add to training queue
  7. Trigger retraining when threshold reached
  8. Deploy improved model
```

### 4. **Explainability & Transparency**
```python
# Every prediction includes explanation

{
    "credit_score": 585,
    "is_eligible": True,
    "confidence": 87.5,
    "explanation": {
        "ml_contribution": {
            "base_score": 570,
            "confidence": 85,
            "key_factors": [
                {"factor": "payment_consistency", "impact": +45},
                {"factor": "bill_amount_trend", "impact": +15},
                {"factor": "payment_timing", "impact": -10}
            ]
        },
        "rule_contribution": {
            "adjustments": [
                {"rule": "consecutive_ontime_bonus", "impact": +20},
                {"rule": "document_quality_penalty", "impact": -5}
            ],
            "total_adjustment": +15
        },
        "breakdown": "ML model predicts 570 based on payment patterns. Rules add +15 for good behavior. Final score: 585"
    }
}
```

---

## 📊 Technology Stack (Enhanced)

### Core ML Stack
```yaml
Document Understanding:
  - LayoutLMv3: 🆕 Primary document extractor
  - Donut: 🆕 OCR-free alternative
  - Unified Extractor: ✅ Legacy fallback (existing)

Credit Scoring:
  - PyTorch: 🆕 Deep learning framework
  - Transformer Networks: 🆕 Attention-based scoring
  - Random Forest: ✅ Legacy model (existing)

Training & MLOps:
  - MLflow: 🆕 Experiment tracking
  - Weights & Biases: 🆕 Training monitoring
  - DVC: 🆕 Data versioning
  - Continuous Learning: 🆕 Online training

API & Serving:
  - FastAPI: ✅ Enhanced (existing)
  - Pydantic: ✅ Schema validation
  - Redis: 🆕 Caching layer
  - Celery: 🆕 Background tasks

Storage:
  - PostgreSQL: 🆕 Structured data
  - MongoDB: 🆕 Document storage
  - MinIO/S3: 🆕 File storage
  - JSON files: ✅ Legacy (kept for v1)

Monitoring:
  - Prometheus: 🆕 Metrics collection
  - Grafana: 🆕 Dashboards
  - Sentry: 🆕 Error tracking
  - Logging: ✅ Enhanced (existing)
```

---

## 🚀 Implementation Roadmap

### **Week 1-2: Foundation & Setup**
- [ ] Create new directory structure
- [ ] Set up ML infrastructure (PyTorch, MLflow)
- [ ] Implement v1/v2 API versioning
- [ ] Migrate existing code to new structure (backward compatible)
- [ ] Set up data storage systems

### **Week 3-4: Universal Document Handler**
- [ ] Implement base universal handler
- [ ] Integrate LayoutLM for document extraction
- [ ] Add Donut as alternative extractor
- [ ] Wrap existing unified_extractor as legacy fallback
- [ ] Build ensemble extractor (combines all methods)

### **Week 5-6: Deep Learning Credit Model**
- [ ] Design neural network architecture
- [ ] Implement training pipeline
- [ ] Train initial model on existing data
- [ ] Integrate with API v2
- [ ] Compare performance with v1

### **Week 7-8: Smart Matching & Training**
- [ ] Build neural bill-receipt matcher
- [ ] Implement continuous learning system
- [ ] Set up automated retraining pipeline
- [ ] Add model performance monitoring
- [ ] Implement drift detection

### **Week 9-10: Admin Rules Engine**
- [ ] Build dynamic rule compiler
- [ ] Create admin API endpoints
- [ ] Implement rule templates
- [ ] Add rule testing framework
- [ ] Build rule UI/API documentation

### **Week 11-12: Testing & Deployment**
- [ ] Comprehensive testing (unit, integration, e2e)
- [ ] Shadow mode testing (v1 vs v2 comparison)
- [ ] Performance optimization
- [ ] Documentation completion
- [ ] Gradual production rollout

---

## 🎯 Success Criteria

### Technical Metrics
- ✅ v1 API: 100% backward compatible (no breaking changes)
- ✅ v2 API: >95% document extraction accuracy
- ✅ v2 API: >90% credit score accuracy (within ±50 points)
- ✅ Response time: <3 seconds (95th percentile)
- ✅ Model retraining: Automated, weekly
- ✅ Continuous learning: Active, improving monthly

### Business Metrics
- ✅ User migration: 80% move to v2 within 6 months
- ✅ Default rate: <5% for approved users
- ✅ Customer satisfaction: >85%
- ✅ Admin rule usage: 10+ custom rules created

---

## 🔄 Next Action

**Should I start implementing the foundation?**

I'll begin by:
1. Creating the new directory structure
2. Migrating existing code to maintain v1 compatibility
3. Setting up the v2 API structure
4. Implementing the universal document handler foundation

**Ready to proceed?** 🚀
