"""
Payment Timing Predictor - TRUE ML Integration

This module uses the trained ML model to predict payment timing
from bill/receipt text in production.

NO hardcoded rules - pure ML prediction!
"""
import os
import joblib
from typing import Tuple

class PaymentTimingPredictor:
    """
    Production-ready ML predictor for payment timing
    """

    def __init__(self):
        self.model_path = "models/payment_timing_ai.pkl"
        self.model_data = None
        self.vectorizer = None
        self.classifier = None
        self.is_loaded = False

        self._load_model()

    def _load_model(self):
        """Load the trained ML model"""
        if not os.path.exists(self.model_path):
            print(f"[PAYMENT ML] ⚠️ Model not found at {self.model_path}")
            print(f"[PAYMENT ML] Run: py tools/train_payment_ai.py")
            return

        try:
            self.model_data = joblib.load(self.model_path)
            self.vectorizer = self.model_data['vectorizer']
            self.classifier = self.model_data['classifier']
            self.is_loaded = True

            accuracy = self.model_data.get('accuracy', 0)
            trained_on = self.model_data.get('trained_on', 0)

            print(f"[PAYMENT ML] ✓ Loaded trained model")
            print(f"[PAYMENT ML]   Accuracy: {accuracy:.1%}")
            print(f"[PAYMENT ML]   Trained on: {trained_on} examples")

        except Exception as e:
            print(f"[PAYMENT ML] ❌ Error loading model: {e}")

    def predict(self, bill_text: str, receipt_text: str = "") -> Tuple[str, float, dict]:
        """
        Predict payment timing using ML

        Args:
            bill_text: Raw text from bill PDF
            receipt_text: Raw text from receipt PDF (optional)

        Returns:
            (prediction, confidence, explanation)
            - prediction: 'late' or 'on_time'
            - confidence: 0.0 to 1.0
            - explanation: dict with details
        """
        if not self.is_loaded:
            # Fallback if model not loaded
            return 'on_time', 0.5, {
                'error': 'Model not loaded',
                'method': 'fallback'
            }

        # Combine bill and receipt text
        combined_text = f"{bill_text} {receipt_text}"

        # Vectorize the text (convert to ML features)
        text_features = self.vectorizer.transform([combined_text])

        # Predict using trained classifier
        prediction = self.classifier.predict(text_features)[0]
        probabilities = self.classifier.predict_proba(text_features)[0]

        # Convert prediction
        category = 'late' if prediction == 1 else 'on_time'
        confidence = probabilities[prediction]

        # Get explanation (which features contributed)
        explanation = self._explain_prediction(combined_text, prediction, confidence)

        print(f"[PAYMENT ML] Prediction: {category} (confidence: {confidence:.1%})")

        return category, confidence, explanation

    def _explain_prediction(self, text: str, prediction: int, confidence: float) -> dict:
        """
        Explain why the model made this prediction
        """
        # Get feature names and their importance
        feature_names = self.model_data.get('feature_names', [])
        importances = self.classifier.feature_importances_

        # Find which features are present in the text
        text_lower = text.lower()
        present_features = []

        for i, feature in enumerate(feature_names):
            if feature in text_lower and importances[i] > 0.01:
                present_features.append({
                    'feature': feature,
                    'importance': float(importances[i])
                })

        # Sort by importance
        present_features.sort(key=lambda x: x['importance'], reverse=True)

        return {
            'prediction': 'late' if prediction == 1 else 'on_time',
            'confidence': float(confidence),
            'method': 'ml_text_classifier',
            'key_features': present_features[:5],  # Top 5
            'model_accuracy': self.model_data.get('accuracy', 0)
        }

    def is_available(self) -> bool:
        """Check if model is loaded and ready"""
        return self.is_loaded


# Global instance
_predictor = None

def get_payment_timing_predictor():
    """Get or create global predictor instance"""
    global _predictor
    if _predictor is None:
        _predictor = PaymentTimingPredictor()
    return _predictor


# Test function
if __name__ == "__main__":
    print("="*70)
    print("Testing Payment Timing Predictor")
    print("="*70)

    predictor = PaymentTimingPredictor()

    if predictor.is_available():
        # Test cases
        test_cases = [
            {
                'bill': 'Electricity Bill Due: 20 Jun 2025 Late Payment Fee: ₹100',
                'receipt': 'Payment Date: 25 Jun 2025 Paid late, fine applied',
                'expected': 'late'
            },
            {
                'bill': 'Electricity Bill Due: 20 May 2025 Total: ₹1650',
                'receipt': 'Payment Date: 17 May 2025 Paid on time',
                'expected': 'on_time'
            },
        ]

        for i, case in enumerate(test_cases, 1):
            print(f"\nTest {i}:")
            prediction, confidence, explanation = predictor.predict(
                case['bill'], case['receipt']
            )

            status = "✓" if prediction == case['expected'] else "✗"
            print(f"  {status} Expected: {case['expected']}, Got: {prediction} ({confidence:.1%})")
            print(f"  Key features: {explanation['key_features'][:3]}")

    else:
        print("\n❌ Model not available. Run: py tools/train_payment_ai.py")
