"""
TRAIN ML MODELS WITH SYNTHETIC DATA
Trains all ML models using the generated synthetic dataset.

Models trained:
1. Credit Scoring Model (XGBoost) - Predicts credit score
2. Payment Timing Model (TF-IDF + GradientBoosting) - Predicts late/on-time
3. Fallback Model (RandomForest) - Backup scoring model

Usage:
    python tools/train_with_synthetic_data.py
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
import warnings
warnings.filterwarnings('ignore')

# Configure UTF-8 for Windows
if sys.platform == 'win32':
    os.system('chcp 65001 >nul 2>&1')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Change to project root
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
os.chdir(project_root)
sys.path.insert(0, project_root)

# Imports
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_squared_error, r2_score, accuracy_score,
    classification_report, confusion_matrix
)
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("[WARNING] XGBoost not installed, using RandomForest only")


def load_synthetic_data():
    """Load the synthetic training data"""
    csv_path = "data/synthetic_training.csv"
    profiles_path = "data/synthetic_profiles.json"

    if not os.path.exists(csv_path):
        print(f"[ERROR] Training data not found: {csv_path}")
        print("Run: python tools/generate_realistic_data.py first")
        return None, None

    # Load CSV
    df = pd.read_csv(csv_path)
    print(f"[OK] Loaded {len(df)} training records from {csv_path}")

    # Load profiles
    profiles = None
    if os.path.exists(profiles_path):
        with open(profiles_path, 'r') as f:
            profiles = json.load(f)
        print(f"[OK] Loaded {len(profiles)} user profiles")

    return df, profiles


def prepare_credit_features(df):
    """
    Prepare features for credit scoring model
    Aggregates user-level features from bill history
    """
    print("\n[STEP] Preparing credit scoring features...")

    # Aggregate by user
    user_features = df.groupby('user_id').agg({
        'amount': ['mean', 'std', 'sum', 'count'],
        'days_late': ['mean', 'max', 'sum'],
        'has_fine': ['sum', 'mean'],
        'fine_amount': ['sum', 'mean'],
        'payment_status': lambda x: (x == 'late').sum(),  # Count late payments
    }).reset_index()

    # Flatten column names
    user_features.columns = [
        'user_id',
        'avg_amount', 'std_amount', 'total_amount', 'num_bills',
        'avg_days_late', 'max_days_late', 'total_days_late',
        'num_fines', 'fine_rate',
        'total_fine_amount', 'avg_fine_amount',
        'num_late_payments'
    ]

    # Calculate derived features
    user_features['late_payment_rate'] = user_features['num_late_payments'] / user_features['num_bills']
    user_features['on_time_rate'] = 1 - user_features['late_payment_rate']
    user_features['payment_consistency'] = 1 - (user_features['std_amount'] / (user_features['avg_amount'] + 1))

    # Get credit label from original data (most common label per user)
    credit_labels = df.groupby('user_id')['credit_label'].agg(lambda x: x.mode()[0]).reset_index()
    user_features = user_features.merge(credit_labels, on='user_id')

    # Map credit labels to scores (target variable)
    credit_score_map = {
        'excellent': 650,
        'good': 550,
        'average': 450,
        'poor': 350
    }
    user_features['credit_score'] = user_features['credit_label'].map(credit_score_map)

    # Add some noise to make it more realistic
    np.random.seed(42)
    user_features['credit_score'] += np.random.randint(-30, 30, size=len(user_features))
    user_features['credit_score'] = user_features['credit_score'].clip(300, 700)

    print(f"[OK] Created features for {len(user_features)} users")
    print(f"    Features: {list(user_features.columns)}")

    return user_features


def train_credit_scoring_model(user_features):
    """Train the main credit scoring model"""
    print("\n" + "=" * 60)
    print("TRAINING CREDIT SCORING MODEL")
    print("=" * 60)

    # Feature columns
    feature_cols = [
        'avg_amount', 'std_amount', 'total_amount', 'num_bills',
        'avg_days_late', 'max_days_late', 'total_days_late',
        'num_fines', 'fine_rate', 'total_fine_amount',
        'num_late_payments', 'late_payment_rate', 'on_time_rate',
        'payment_consistency'
    ]

    X = user_features[feature_cols].fillna(0)
    y = user_features['credit_score']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"\n[DATA] Train: {len(X_train)}, Test: {len(X_test)}")

    # Train XGBoost if available
    if HAS_XGBOOST:
        print("\n[TRAIN] Training XGBoost model...")
        xgb_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            verbosity=0
        )
        xgb_model.fit(X_train, y_train)

        # Evaluate
        y_pred = xgb_model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        print(f"[RESULT] XGBoost - RMSE: {rmse:.2f}, R2: {r2:.4f}")

        # Cross-validation
        cv_scores = cross_val_score(xgb_model, X, y, cv=5, scoring='r2')
        print(f"[CV] 5-Fold CV R2: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

        # Save XGBoost model
        model_path = "models/enhanced_credit_model.pkl"
        joblib.dump({
            'model': xgb_model,
            'feature_names': feature_cols,
            'rmse': rmse,
            'r2': r2,
            'trained_on': len(X_train),
            'training_date': datetime.now().isoformat()
        }, model_path)
        print(f"[SAVED] {model_path}")

    # Train RandomForest as fallback
    print("\n[TRAIN] Training RandomForest fallback model...")
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)

    # Evaluate
    y_pred_rf = rf_model.predict(X_test)
    rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
    r2_rf = r2_score(y_test, y_pred_rf)

    print(f"[RESULT] RandomForest - RMSE: {rmse_rf:.2f}, R2: {r2_rf:.4f}")

    # Save RandomForest model
    rf_model_path = "models/credit_model.pkl"
    joblib.dump({
        'model': rf_model,
        'feature_names': feature_cols,
        'rmse': rmse_rf,
        'r2': r2_rf,
        'trained_on': len(X_train),
        'training_date': datetime.now().isoformat()
    }, rf_model_path)
    print(f"[SAVED] {rf_model_path}")

    # Feature importance
    print("\n[FEATURES] Top 10 Important Features:")
    if HAS_XGBOOST:
        importances = xgb_model.feature_importances_
    else:
        importances = rf_model.feature_importances_

    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': importances
    }).sort_values('importance', ascending=False)

    for i, row in importance_df.head(10).iterrows():
        print(f"    {row['feature']}: {row['importance']:.4f}")

    return xgb_model if HAS_XGBOOST else rf_model


def prepare_payment_timing_data(df):
    """Prepare text data for payment timing classification"""
    print("\n[STEP] Preparing payment timing data...")

    texts = []
    labels = []

    for _, row in df.iterrows():
        # Create text representation of each payment
        text_parts = [
            f"{row['bill_type']} bill",
            f"amount {row['amount']:.0f}",
            f"due {row['due_date']}",
            f"paid {row['payment_date']}",
        ]

        if row['has_fine']:
            text_parts.append(f"late payment fee fine {row['fine_amount']:.0f}")
            text_parts.append("penalty charged")

        if row['days_late'] > 0:
            text_parts.append(f"paid {row['days_late']} days late")
            text_parts.append("overdue payment")
        else:
            text_parts.append("paid on time")
            text_parts.append("no penalty")

        text = " ".join(text_parts)
        texts.append(text)
        labels.append(1 if row['payment_status'] == 'late' else 0)

    print(f"[OK] Prepared {len(texts)} text samples")
    print(f"    On-time: {sum(1 for l in labels if l == 0)}")
    print(f"    Late: {sum(1 for l in labels if l == 1)}")

    return texts, labels


def train_payment_timing_model(df):
    """Train the payment timing classifier"""
    print("\n" + "=" * 60)
    print("TRAINING PAYMENT TIMING MODEL")
    print("=" * 60)

    texts, labels = prepare_payment_timing_data(df)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"\n[DATA] Train: {len(X_train)}, Test: {len(X_test)}")

    # TF-IDF Vectorizer
    print("\n[TRAIN] Creating TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=500,
        ngram_range=(1, 3),
        min_df=2,
        lowercase=True
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print(f"[OK] Vocabulary size: {len(vectorizer.vocabulary_)}")

    # Train Gradient Boosting Classifier
    print("\n[TRAIN] Training GradientBoosting classifier...")
    classifier = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42
    )

    classifier.fit(X_train_tfidf, y_train)

    # Evaluate
    y_pred = classifier.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n[RESULT] Accuracy: {accuracy:.1%}")
    print("\n[REPORT] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['On-Time', 'Late']))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("[MATRIX] Confusion Matrix:")
    print(f"    True On-Time, Pred On-Time: {cm[0][0]}")
    print(f"    True On-Time, Pred Late:    {cm[0][1]}")
    print(f"    True Late,    Pred On-Time: {cm[1][0]}")
    print(f"    True Late,    Pred Late:    {cm[1][1]}")

    # Feature importance
    print("\n[FEATURES] Top 15 Important Features:")
    feature_names = vectorizer.get_feature_names_out()
    importances = classifier.feature_importances_
    top_indices = np.argsort(importances)[-15:]

    for idx in reversed(top_indices):
        print(f"    '{feature_names[idx]}': {importances[idx]:.4f}")

    # Save model
    model_path = "models/payment_timing_ai.pkl"
    joblib.dump({
        'vectorizer': vectorizer,
        'classifier': classifier,
        'feature_names': feature_names,
        'accuracy': accuracy,
        'trained_on': len(X_train),
        'training_date': datetime.now().isoformat()
    }, model_path)
    print(f"\n[SAVED] {model_path}")

    # Test predictions
    print("\n[TEST] Sample Predictions:")
    test_samples = [
        "electricity bill amount 1500 paid on time no penalty",
        "mobile bill amount 800 late payment fee fine 50 penalty charged paid 10 days late overdue payment",
        "water bill amount 400 paid before due date early payment"
    ]

    for sample in test_samples:
        vec = vectorizer.transform([sample])
        pred = classifier.predict(vec)[0]
        proba = classifier.predict_proba(vec)[0]
        label = "LATE" if pred == 1 else "ON-TIME"
        conf = proba[pred]
        print(f"    '{sample[:50]}...' -> {label} ({conf:.1%})")

    return classifier, vectorizer


def save_training_log(credit_model, timing_model, user_features, df):
    """Save training metadata"""
    log_path = "models/training_log.json"

    log_data = {
        'training_date': datetime.now().isoformat(),
        'dataset': {
            'total_records': len(df),
            'total_users': len(user_features),
            'late_payments': int((df['payment_status'] == 'late').sum()),
            'on_time_payments': int((df['payment_status'] == 'on_time').sum()),
        },
        'models_trained': [
            'enhanced_credit_model.pkl',
            'credit_model.pkl',
            'payment_timing_ai.pkl'
        ],
        'python_version': sys.version,
        'sklearn_version': __import__('sklearn').__version__,
    }

    if HAS_XGBOOST:
        log_data['xgboost_version'] = xgb.__version__

    with open(log_path, 'w') as f:
        json.dump(log_data, f, indent=2)

    print(f"\n[SAVED] Training log: {log_path}")


def main():
    print("=" * 60)
    print("BNPL ML MODEL TRAINING")
    print("Using Synthetic Training Data")
    print("=" * 60)

    # Load data
    df, profiles = load_synthetic_data()
    if df is None:
        return

    # Prepare features
    user_features = prepare_credit_features(df)

    # Train credit scoring model
    credit_model = train_credit_scoring_model(user_features)

    # Train payment timing model
    timing_model, vectorizer = train_payment_timing_model(df)

    # Save training log
    save_training_log(credit_model, timing_model, user_features, df)

    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print("\nModels saved to models/ directory:")
    print("  - enhanced_credit_model.pkl (XGBoost)")
    print("  - credit_model.pkl (RandomForest fallback)")
    print("  - payment_timing_ai.pkl (Text classifier)")
    print("  - training_log.json (Metadata)")
    print("\nYour BNPL API is now ready with trained models!")
    print("=" * 60)


if __name__ == "__main__":
    main()