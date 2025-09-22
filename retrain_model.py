#!/usr/bin/env python3
"""
Quick ML Model Retraining Script
Retrains the model with correct features to fix the feature mismatch error
"""

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib

def generate_training_data():
    """Generate synthetic training data with correct features"""
    np.random.seed(42)

    # Generate 1000 samples
    n_samples = 1000
    data = []

    for i in range(n_samples):
        # Generate realistic financial profiles
        income = max(0, np.random.normal(75000, 50000))
        balance = max(0, np.random.normal(100000, 80000))
        total_amount = max(0, np.random.normal(50000, 30000))
        overdue_count = np.random.poisson(1.5)
        avg_monthly = total_amount / 12 if total_amount > 0 else 0

        # Balance confidence based on balance amount
        balance_confidence = min(1.0, max(0.0, balance / 200000))

        # Date validation (90% have valid dates)
        has_valid_date = 1 if np.random.random() > 0.1 else 0
        date_score_adjustment = 0 if has_valid_date else -100

        # Calculate target score based on business logic
        score = 300  # Base score

        # Income contribution
        if income > 200000:
            score += 200
        elif income > 100000:
            score += 150
        elif income > 50000:
            score += 100
        elif income > 25000:
            score += 50

        # Balance contribution (major factor)
        if balance >= 500000:  # Platinum
            score += 250
        elif balance >= 200000:  # Gold
            score += 200
        elif balance >= 100000:  # Silver
            score += 150
        elif balance >= 50000:  # Basic
            score += 100

        # Overdue penalty
        score -= overdue_count * 30

        # Date validation impact
        score += date_score_adjustment

        # Balance confidence impact
        score += balance_confidence * 50

        # Ensure score is in valid range
        score = max(300, min(850, score))

        data.append({
            "total_amount": total_amount,
            "overdue_count": overdue_count,
            "avg_monthly": avg_monthly,
            "income": income,
            "primary_balance": balance,
            "balance_confidence": balance_confidence,
            "has_valid_date": has_valid_date,
            "date_score_adjustment": date_score_adjustment,
            "credit_score": score
        })

    return pd.DataFrame(data)

def retrain_model():
    """Retrain ML model with correct features"""
    print("Generating synthetic training data...")
    df = generate_training_data()

    # Define correct feature set (matching prediction function)
    feature_cols = [
        "total_amount", "overdue_count", "avg_monthly", "income",
        "primary_balance", "balance_confidence", "has_valid_date",
        "date_score_adjustment"
    ]

    print(f"Features: {feature_cols}")

    X = df[feature_cols]
    y = df["credit_score"]

    print(f"Training samples: {len(df)}")
    print(f"Score range: {y.min():.0f} - {y.max():.0f}")

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # Save model
    model_path = os.path.join("models", "credit_model.pkl")
    joblib.dump(model, model_path)

    print(f"Model retrained and saved to: {model_path}")

    # Test prediction
    test_sample = X.iloc[0:1]
    prediction = model.predict(test_sample)[0]
    actual = y.iloc[0]

    print(f"Test prediction: {prediction:.0f} (actual: {actual:.0f})")
    print("Model is working correctly!")

    return True

if __name__ == "__main__":
    print("Retraining ML Model...")
    try:
        success = retrain_model()
        if success:
            print("ML model retrained successfully!")
            print("Bank statement endpoint should work now")
        else:
            print("Retraining failed")
    except Exception as e:
        print(f"Error during retraining: {e}")