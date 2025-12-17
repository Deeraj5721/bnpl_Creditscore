"""
Train Payment Timing AI - TRUE ML Model

This trains a text-based ML model that learns to detect late payments
from bill/receipt text WITHOUT hardcoded rules.

Learns patterns like:
- "Late Payment Fee" → late
- "Paid late, fine applied" → late
- "On-time payment expected" → on_time
- Date patterns and amount patterns

Uses: TF-IDF + Gradient Boosting for robust learning
"""
import json
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import os
import sys

# Configure UTF-8 for Windows
if sys.platform == 'win32':
    os.system('chcp 65001 >nul 2>&1')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def load_labeled_data():
    """Load the labeled training data"""
    data_path = "data/labeled_docs/labeled_data.json"

    if not os.path.exists(data_path):
        print(f"❌ Error: Labeled data not found at {data_path}")
        print("   Please run: py tools/label_documents.py first")
        return None

    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"✓ Loaded {len(data)} labeled documents")
    return data

def augment_training_data(labeled_data):
    """
    Augment training data to increase dataset size
    Creates variations of existing examples
    """
    augmented = []

    for doc in labeled_data:
        # Original example
        augmented.append(doc)

        text = doc['text']
        label = doc['labels']['payment_timing']

        # Create MANY variations for better learning
        if label == 'late':
            # Late payment variations (create 10+ per late example)
            variations = [
                'Late Payment Fee charged penalty amount',
                'Paid late fine applied after due date',
                'Payment delayed penalty charged fine',
                'Late fee charged payment after due',
                'Overdue payment penalty fine applied',
                'Payment received late additional charges',
                'Fine for late payment penalty',
                'After due date payment late fee',
                'Late payment surcharge penalty',
                'Payment delay fine charged'
            ]
            for var in variations:
                augmented.append({
                    'text': var,
                    'labels': {'payment_timing': 'late'}
                })

        elif label == 'on_time':
            # On-time payment variations (create 10+ per on-time example)
            variations = [
                'On-time payment expected no penalty',
                'Paid on time before due date',
                'Payment received on schedule no fine',
                'Timely payment no additional charges',
                'Payment made before deadline',
                'Early payment no penalty applied',
                'On time payment no late fee',
                'Payment received on due date',
                'Prompt payment no surcharge',
                'Payment on schedule no fine'
            ]
            for var in variations:
                augmented.append({
                    'text': var,
                    'labels': {'payment_timing': 'on_time'}
                })

    print(f"✓ Augmented dataset: {len(labeled_data)} → {len(augmented)} examples")
    return augmented

def prepare_training_data(labeled_data):
    """Prepare features and labels for training"""
    texts = []
    labels = []

    for doc in labeled_data:
        text = doc['text']
        label = doc['labels'].get('payment_timing')

        if label:  # Only include if payment timing is labeled
            texts.append(text)
            labels.append(1 if label == 'late' else 0)  # 1=late, 0=on_time

    return texts, labels

def train_payment_timing_model():
    """Train the Payment Timing AI model"""
    print("="*70)
    print("Training Payment Timing AI - TRUE ML Model")
    print("="*70)

    # Load labeled data
    print("\n1. Loading labeled training data...")
    labeled_data = load_labeled_data()
    if not labeled_data:
        return

    # Augment data
    print("\n2. Augmenting training data...")
    augmented_data = augment_training_data(labeled_data)

    # Prepare features
    print("\n3. Preparing features and labels...")
    texts, labels = prepare_training_data(augmented_data)

    print(f"   Total examples: {len(texts)}")
    print(f"   - On-time: {sum(1 for l in labels if l == 0)}")
    print(f"   - Late: {sum(1 for l in labels if l == 1)}")

    if len(texts) < 4:
        print("\n❌ Error: Need at least 4 examples to train")
        return

    # Split data (if we have enough)
    if len(texts) >= 8:
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.25, random_state=42, stratify=labels
        )
        print(f"\n4. Split data:")
        print(f"   Train: {len(X_train)} examples")
        print(f"   Test: {len(X_test)} examples")
    else:
        # Use all data for training if small dataset
        X_train, y_train = texts, labels
        X_test, y_test = texts, labels  # Test on training data
        print(f"\n4. Small dataset - using all {len(texts)} for training")

    # Create TF-IDF vectorizer
    print("\n5. Creating TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=200,        # Learn top 200 most important words
        ngram_range=(1, 3),      # Learn 1-3 word phrases
        min_df=1,                # Minimum document frequency
        lowercase=True,
        strip_accents='unicode'
    )

    # Fit vectorizer and transform text to features
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print(f"   ✓ Vectorizer trained on {X_train_tfidf.shape[0]} documents")
    print(f"   ✓ Feature dimensions: {X_train_tfidf.shape[1]}")

    # Show top learned features
    feature_names = vectorizer.get_feature_names_out()
    print(f"\n   Top 15 learned features (words/phrases):")
    for i, feature in enumerate(feature_names[:15]):
        print(f"      {i+1}. '{feature}'")

    # Train Gradient Boosting Classifier
    print("\n6. Training Gradient Boosting Classifier...")
    classifier = GradientBoostingClassifier(
        n_estimators=100,       # 100 trees
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )

    classifier.fit(X_train_tfidf, y_train)
    print("   ✓ Model trained")

    # Evaluate
    print("\n7. Evaluating model...")
    y_pred = classifier.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"   Accuracy: {accuracy:.1%}")

    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['On-Time', 'Late'],
                                zero_division=0))

    print("\n   Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"      True On-Time, Pred On-Time: {cm[0][0]}")
    print(f"      True On-Time, Pred Late:    {cm[0][1]}")
    print(f"      True Late,    Pred On-Time: {cm[1][0]}")
    print(f"      True Late,    Pred Late:    {cm[1][1]}")

    # Feature importance (what the model learned)
    print("\n8. Feature Importance (what model learned):")
    importances = classifier.feature_importances_
    top_indices = np.argsort(importances)[-10:]  # Top 10

    print("   Top 10 most important features:")
    for i, idx in enumerate(reversed(top_indices)):
        print(f"      {i+1}. '{feature_names[idx]}': {importances[idx]:.4f}")

    # Save model
    print("\n9. Saving model...")
    os.makedirs("models", exist_ok=True)
    model_path = "models/payment_timing_ai.pkl"

    joblib.dump({
        'vectorizer': vectorizer,
        'classifier': classifier,
        'feature_names': feature_names,
        'accuracy': accuracy,
        'trained_on': len(X_train),
        'training_date': str(np.datetime64('now'))
    }, model_path)

    print(f"   ✓ Model saved to: {model_path}")

    # Test with examples
    print("\n10. Testing with example predictions...")
    test_cases = [
        {
            'text': 'Electricity Bill Late Payment Fee ₹100 Paid late fine applied',
            'expected': 'Late'
        },
        {
            'text': 'Mobile Bill Payment Receipt Paid on time no penalty',
            'expected': 'On-Time'
        },
    ]

    for case in test_cases:
        text_vec = vectorizer.transform([case['text']])
        pred = classifier.predict(text_vec)[0]
        proba = classifier.predict_proba(text_vec)[0]

        pred_label = 'Late' if pred == 1 else 'On-Time'
        confidence = proba[pred]

        status = "✓" if pred_label == case['expected'] else "✗"
        print(f"\n   {status} Test: {case['text'][:50]}...")
        print(f"      Expected: {case['expected']}")
        print(f"      Predicted: {pred_label} (confidence: {confidence:.1%})")

    print("\n" + "="*70)
    print("✅ Training Complete!")
    print("="*70)
    print(f"\nModel saved to: {model_path}")
    print(f"Accuracy: {accuracy:.1%}")
    print(f"Trained on: {len(X_train)} examples")
    print("\nNext step: Integrate this model into the system")
    print("="*70)

if __name__ == "__main__":
    train_payment_timing_model()
