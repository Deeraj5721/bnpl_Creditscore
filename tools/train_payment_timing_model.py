"""
Train Payment Timing ML Model
This script trains an ML model to detect late payments from bill/receipt patterns
"""
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from datetime import datetime, timedelta

def generate_training_data(n_samples=500):
    """
    Generate synthetic training data based on real patterns

    Features:
    - days_difference: payment_date - due_date (negative = early, positive = late)
    - fine_amount: amount of late fee
    - amount_ratio: paid_amount / bill_amount
    - has_fine: 1 if fine present, 0 otherwise
    - day_of_week, month, is_weekend

    Labels:
    - 0 = on_time
    - 1 = late
    """
    np.random.seed(42)

    X = []
    y = []

    # Generate ON-TIME payments (60% of data)
    for _ in range(int(n_samples * 0.6)):
        days_diff = np.random.randint(-10, 1)  # Early or exactly on time
        fine_amount = 0  # No fine for on-time payments
        bill_amount = np.random.uniform(1000, 3000)
        paid_amount = bill_amount  # Exact amount for on-time
        amount_ratio = paid_amount / bill_amount
        has_fine = 0
        day_of_week = np.random.randint(0, 7)
        month = np.random.randint(1, 13)
        is_weekend = 1 if day_of_week >= 5 else 0

        X.append([days_diff, fine_amount, amount_ratio, has_fine, day_of_week, month, is_weekend])
        y.append(0)  # on_time

    # Generate LATE payments (40% of data)
    for _ in range(int(n_samples * 0.4)):
        days_diff = np.random.randint(1, 30)  # 1-30 days late

        # 80% of late payments have fines
        if np.random.random() < 0.8:
            fine_amount = np.random.uniform(50, 200)  # Fine between 50-200
            has_fine = 1
        else:
            fine_amount = 0
            has_fine = 0

        bill_amount = np.random.uniform(1000, 3000)
        paid_amount = bill_amount + fine_amount  # Include fine in paid amount
        amount_ratio = paid_amount / bill_amount
        day_of_week = np.random.randint(0, 7)
        month = np.random.randint(1, 13)
        is_weekend = 1 if day_of_week >= 5 else 0

        X.append([days_diff, fine_amount, amount_ratio, has_fine, day_of_week, month, is_weekend])
        y.append(1)  # late

    return np.array(X), np.array(y)

def train_payment_timing_model():
    """Train the payment timing classification model"""
    print("=" * 60)
    print("Training Payment Timing ML Model")
    print("=" * 60)

    # Generate training data
    print("\n1. Generating synthetic training data...")
    X, y = generate_training_data(n_samples=1000)
    print(f"   Generated {len(X)} samples")
    print(f"   - On-time payments: {sum(y == 0)}")
    print(f"   - Late payments: {sum(y == 1)}")

    # Split data
    print("\n2. Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train: {len(X_train)} samples")
    print(f"   Test: {len(X_test)} samples")

    # Train model
    print("\n3. Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'  # Handle class imbalance
    )
    model.fit(X_train, y_train)
    print("   ✓ Training complete")

    # Evaluate
    print("\n4. Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   Accuracy: {accuracy:.2%}")

    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['On-Time', 'Late']))

    # Feature importance
    feature_names = [
        'days_difference', 'fine_amount', 'amount_ratio', 'has_fine',
        'day_of_week', 'month', 'is_weekend'
    ]
    importances = model.feature_importances_
    print("\n5. Feature Importance:")
    for name, importance in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True):
        print(f"   {name:20s}: {importance:.4f}")

    # Save model
    model_path = os.path.join("models", "payment_timing_classifier.pkl")
    os.makedirs("models", exist_ok=True)

    print(f"\n6. Saving model to {model_path}...")
    joblib.dump({
        'model': model,
        'feature_names': feature_names,
        'trained_at': datetime.now().isoformat(),
        'accuracy': accuracy,
        'n_samples': len(X)
    }, model_path)
    print("   ✓ Model saved")

    # Test with example cases
    print("\n7. Testing with example cases...")
    test_cases = [
        {
            'desc': 'On-time payment (paid 3 days early, no fine)',
            'features': [-3, 0, 1.0, 0, 2, 6, 0],  # days_diff=-3, no fine
            'expected': 'On-Time'
        },
        {
            'desc': 'Late payment (5 days late, ₹100 fine)',
            'features': [5, 100, 1.05, 1, 3, 6, 0],  # days_diff=5, fine=100
            'expected': 'Late'
        },
        {
            'desc': 'Late payment (10 days late, no fine recorded)',
            'features': [10, 0, 1.0, 0, 4, 9, 0],  # days_diff=10, no fine
            'expected': 'Late'
        },
    ]

    for case in test_cases:
        pred = model.predict([case['features']])[0]
        proba = model.predict_proba([case['features']])[0]
        pred_label = 'Late' if pred == 1 else 'On-Time'
        confidence = proba[pred]

        status = "✓" if pred_label == case['expected'] else "✗"
        print(f"   {status} {case['desc']}")
        print(f"      Prediction: {pred_label} (confidence: {confidence:.2%})")

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)

if __name__ == "__main__":
    train_payment_timing_model()
