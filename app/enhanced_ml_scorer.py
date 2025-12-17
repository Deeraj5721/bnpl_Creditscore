"""
Enhanced ML Credit Scoring Model
Optimized for presentation demo - CPU-friendly, high accuracy
Uses XGBoost for better performance than Random Forest
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import os
import json
from datetime import datetime

# Check if XGBoost is available, fallback to scikit-learn
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor
    XGBOOST_AVAILABLE = False
    print("[WARNING] XGBoost not installed. Using GradientBoostingRegressor instead.")
    print("Install with: pip install xgboost")

from sklearn.ensemble import RandomForestRegressor
import joblib


class EnhancedMLScorer:
    """
    Enhanced ML-based credit scoring with multiple models
    - XGBoost/GradientBoosting: Primary model (better accuracy)
    - Random Forest: Fallback model (existing)
    - Ensemble: Combines both for robustness
    """

    def __init__(self):
        self.model_dir = "models"
        self.enhanced_model_path = os.path.join(self.model_dir, "enhanced_credit_model.pkl")
        self.fallback_model_path = os.path.join(self.model_dir, "credit_model.pkl")

        self.enhanced_model = None
        self.fallback_model = None
        self.use_ensemble = True

        # Feature weights for explainability
        self.feature_importance = {}

        # Load or create models
        self._load_or_create_models()

    def _load_or_create_models(self):
        """Load existing models or create new ones"""
        # Try to load enhanced model
        if os.path.exists(self.enhanced_model_path):
            try:
                self.enhanced_model = joblib.load(self.enhanced_model_path)
                print(f"[ML] Loaded enhanced model from {self.enhanced_model_path}")
            except Exception as e:
                print(f"[ML] Failed to load enhanced model: {e}")

        # Try to load fallback model
        if os.path.exists(self.fallback_model_path):
            try:
                self.fallback_model = joblib.load(self.fallback_model_path)
                print(f"[ML] Loaded fallback model from {self.fallback_model_path}")
            except Exception as e:
                print(f"[ML] Failed to load fallback model: {e}")

        # Create models if needed
        if self.enhanced_model is None:
            print("[ML] Creating enhanced model...")
            self._create_enhanced_model()

        if self.fallback_model is None:
            print("[ML] Creating fallback model...")
            self._create_fallback_model()

    def _create_enhanced_model(self):
        """Create and train enhanced XGBoost/GradientBoosting model"""
        # Generate synthetic training data
        X_train, y_train = self._generate_training_data(n_samples=2000)

        if XGBOOST_AVAILABLE:
            # XGBoost model (best performance)
            self.enhanced_model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                objective='reg:squarederror'
            )
        else:
            # Fallback to sklearn GradientBoosting
            self.enhanced_model = GradientBoostingRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42
            )

        # Train
        self.enhanced_model.fit(X_train, y_train)

        # Save
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump(self.enhanced_model, self.enhanced_model_path)
        print(f"[ML] Enhanced model saved to {self.enhanced_model_path}")

        # Calculate feature importance
        self._calculate_feature_importance(X_train)

    def _create_fallback_model(self):
        """Create simple Random Forest fallback"""
        X_train, y_train = self._generate_training_data(n_samples=1000)

        self.fallback_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        self.fallback_model.fit(X_train, y_train)

        # Save
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump(self.fallback_model, self.fallback_model_path)
        print(f"[ML] Fallback model saved to {self.fallback_model_path}")

    def _generate_training_data(self, n_samples: int = 1000) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Generate realistic training data based on alternative credit patterns
        """
        np.random.seed(42)
        data = []

        for _ in range(n_samples):
            # Realistic bill patterns
            bills_count = np.random.randint(3, 7)  # 3-6 months
            avg_amount = np.random.uniform(500, 3000)

            # Payment behavior (most people pay on time)
            on_time_ratio = np.random.choice([
                np.random.uniform(0.9, 1.0),   # 50% - excellent payers
                np.random.uniform(0.7, 0.9),   # 30% - good payers
                np.random.uniform(0.5, 0.7),   # 15% - fair payers
                np.random.uniform(0.0, 0.5)    # 5% - poor payers
            ], p=[0.5, 0.3, 0.15, 0.05])

            late_payments = int(bills_count * (1 - on_time_ratio))

            # Amount consistency
            amount_variance = np.random.uniform(0, avg_amount * 0.3)

            # Calculate features
            payment_consistency = on_time_ratio
            amount_stability = 1.0 - (amount_variance / avg_amount) if avg_amount > 0 else 0
            total_amount = avg_amount * bills_count

            # Has receipts (bonus feature)
            has_receipts = np.random.choice([0, 1], p=[0.3, 0.7])
            receipt_bonus = 50 if has_receipts else 0

            # Calculate target score (300-700 range)
            base_score = 300

            # Payment consistency contribution (0-150 points)
            base_score += int(payment_consistency * 150)

            # Amount stability contribution (0-100 points)
            base_score += int(amount_stability * 100)

            # Bills count contribution (0-50 points)
            base_score += int((bills_count / 6) * 50)

            # Late payment penalty
            base_score -= late_payments * 50

            # Receipt bonus
            base_score += receipt_bonus

            # Amount range bonus
            if avg_amount > 2000:
                base_score += 30
            elif avg_amount > 1000:
                base_score += 15

            # Ensure score is in range
            target_score = max(300, min(700, base_score))

            data.append({
                'bills_count': bills_count,
                'avg_amount': avg_amount,
                'total_amount': total_amount,
                'payment_consistency': payment_consistency,
                'amount_stability': amount_stability,
                'late_payments': late_payments,
                'amount_variance': amount_variance,
                'has_receipts': has_receipts,
                'avg_amount_normalized': avg_amount / 3000,  # Normalize
                'target_score': target_score
            })

        df = pd.DataFrame(data)

        # Features
        feature_cols = [
            'bills_count', 'avg_amount', 'total_amount',
            'payment_consistency', 'amount_stability',
            'late_payments', 'amount_variance',
            'has_receipts', 'avg_amount_normalized'
        ]

        X = df[feature_cols]
        y = df['target_score'].values

        return X, y

    def _calculate_feature_importance(self, X_train: pd.DataFrame):
        """Calculate and store feature importance for explainability"""
        if hasattr(self.enhanced_model, 'feature_importances_'):
            importance = self.enhanced_model.feature_importances_
            self.feature_importance = dict(zip(X_train.columns, importance))

            # Sort by importance
            sorted_features = sorted(
                self.feature_importance.items(),
                key=lambda x: x[1],
                reverse=True
            )

            print("\n[ML] Feature Importance:")
            for feature, importance in sorted_features:
                print(f"  {feature}: {importance:.3f}")

    def predict_score(self, bill_data: Dict) -> Tuple[float, float, Dict]:
        """
        Predict credit score from bill data

        Args:
            bill_data: Dictionary with bill analysis data

        Returns:
            (score, confidence, explanation)
        """
        # Extract features
        features = self._extract_features(bill_data)

        # Prepare feature array
        feature_array = np.array([[
            features['bills_count'],
            features['avg_amount'],
            features['total_amount'],
            features['payment_consistency'],
            features['amount_stability'],
            features['late_payments'],
            features['amount_variance'],
            features['has_receipts'],
            features['avg_amount_normalized']
        ]])

        # Make predictions
        scores = []
        models_used = []

        # Enhanced model prediction
        if self.enhanced_model is not None:
            try:
                enhanced_score = self.enhanced_model.predict(feature_array)[0]
                scores.append(enhanced_score)
                models_used.append('enhanced')
            except Exception as e:
                print(f"[ML] Enhanced model prediction failed: {e}")

        # Fallback model prediction
        if self.fallback_model is not None:
            try:
                fallback_score = self.fallback_model.predict(feature_array)[0]
                scores.append(fallback_score)
                models_used.append('fallback')
            except Exception as e:
                print(f"[ML] Fallback model prediction failed: {e}")

        # Ensemble or single model
        if len(scores) > 1 and self.use_ensemble:
            # Weighted average (enhanced model gets more weight)
            final_score = (scores[0] * 0.7) + (scores[1] * 0.3)
            confidence = 0.85
        elif len(scores) > 0:
            final_score = scores[0]
            confidence = 0.75
        else:
            # Fallback to rule-based estimation
            final_score = self._rule_based_fallback(features)
            confidence = 0.60

        # Ensure score is in range
        final_score = max(300, min(700, final_score))

        # Generate explanation
        explanation = self._generate_explanation(features, final_score, models_used)

        return final_score, confidence, explanation

    def _extract_features(self, bill_data: Dict) -> Dict:
        """Extract ML features from bill analysis data"""
        bills = bill_data.get('bills', [])
        matched_pairs = bill_data.get('matched_pairs', [])

        # Basic features
        bills_count = len(bills)
        amounts = [b.get('amount', 0) for b in bills if b.get('amount', 0) > 0]

        avg_amount = np.mean(amounts) if amounts else 0
        total_amount = sum(amounts)
        amount_variance = np.std(amounts) if len(amounts) > 1 else 0

        # Payment behavior features
        on_time_count = sum(1 for b in bills if b.get('payment_timing', '').lower() == 'on_time')
        late_count = sum(1 for b in bills if b.get('payment_timing', '').lower() == 'late')

        payment_consistency = on_time_count / bills_count if bills_count > 0 else 0

        # Amount stability (inverse of variance)
        amount_stability = 1.0 - min(amount_variance / avg_amount, 1.0) if avg_amount > 0 else 0

        # Receipt feature
        has_receipts = 1 if len(matched_pairs) > 0 else 0

        return {
            'bills_count': bills_count,
            'avg_amount': avg_amount,
            'total_amount': total_amount,
            'payment_consistency': payment_consistency,
            'amount_stability': amount_stability,
            'late_payments': late_count,
            'amount_variance': amount_variance,
            'has_receipts': has_receipts,
            'avg_amount_normalized': avg_amount / 3000
        }

    def _rule_based_fallback(self, features: Dict) -> float:
        """Simple rule-based scoring as last resort"""
        score = 300  # Base

        # Payment consistency (0-150 points)
        score += features['payment_consistency'] * 150

        # Amount stability (0-100 points)
        score += features['amount_stability'] * 100

        # Bills count (0-50 points)
        score += (features['bills_count'] / 6) * 50

        # Late payment penalty
        score -= features['late_payments'] * 50

        # Receipt bonus
        if features['has_receipts']:
            score += 50

        return max(300, min(700, score))

    def _generate_explanation(self, features: Dict, score: float, models_used: List[str]) -> Dict:
        """Generate human-readable explanation of the score"""
        explanation = {
            'score': round(score, 2),
            'confidence': 'High' if len(models_used) > 1 else 'Medium',
            'models_used': models_used,
            'key_factors': []
        }

        # Analyze key factors
        if features['payment_consistency'] > 0.8:
            explanation['key_factors'].append({
                'factor': 'Excellent payment consistency',
                'impact': 'Positive (+)',
                'value': f"{features['payment_consistency']*100:.0f}% on-time rate"
            })
        elif features['payment_consistency'] > 0.6:
            explanation['key_factors'].append({
                'factor': 'Good payment consistency',
                'impact': 'Positive (+)',
                'value': f"{features['payment_consistency']*100:.0f}% on-time rate"
            })
        else:
            explanation['key_factors'].append({
                'factor': 'Low payment consistency',
                'impact': 'Negative (-)',
                'value': f"{features['payment_consistency']*100:.0f}% on-time rate"
            })

        if features['amount_stability'] > 0.8:
            explanation['key_factors'].append({
                'factor': 'Stable bill amounts',
                'impact': 'Positive (+)',
                'value': f"Low variance (₹{features['amount_variance']:.0f})"
            })

        if features['late_payments'] > 2:
            explanation['key_factors'].append({
                'factor': 'Multiple late payments',
                'impact': 'Negative (--)',
                'value': f"{features['late_payments']} late payments"
            })
        elif features['late_payments'] > 0:
            explanation['key_factors'].append({
                'factor': 'Some late payments',
                'impact': 'Negative (-)',
                'value': f"{features['late_payments']} late payment(s)"
            })

        if features['has_receipts']:
            explanation['key_factors'].append({
                'factor': 'Receipt verification provided',
                'impact': 'Positive (+)',
                'value': 'Higher trust score'
            })

        if features['bills_count'] >= 6:
            explanation['key_factors'].append({
                'factor': 'Long payment history',
                'impact': 'Positive (+)',
                'value': f"{features['bills_count']} months"
            })

        return explanation

    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance for transparency"""
        return self.feature_importance

    def retrain(self, new_data: List[Dict]) -> bool:
        """
        Retrain model with new real-world data

        Args:
            new_data: List of {features, actual_score} dictionaries

        Returns:
            True if retraining successful
        """
        if len(new_data) < 10:
            print("[ML] Not enough data for retraining (need at least 10 samples)")
            return False

        try:
            # Convert to training format
            X_new = []
            y_new = []

            for sample in new_data:
                features = sample['features']
                actual_score = sample['actual_score']

                X_new.append([
                    features['bills_count'],
                    features['avg_amount'],
                    features['total_amount'],
                    features['payment_consistency'],
                    features['amount_stability'],
                    features['late_payments'],
                    features['amount_variance'],
                    features['has_receipts'],
                    features['avg_amount_normalized']
                ])
                y_new.append(actual_score)

            X_new = np.array(X_new)
            y_new = np.array(y_new)

            # Combine with synthetic data
            X_synthetic, y_synthetic = self._generate_training_data(n_samples=500)
            X_combined = np.vstack([X_synthetic.values, X_new])
            y_combined = np.concatenate([y_synthetic, y_new])

            # Retrain enhanced model
            if XGBOOST_AVAILABLE:
                new_model = xgb.XGBRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42
                )
            else:
                new_model = GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    random_state=42
                )

            new_model.fit(X_combined, y_combined)

            # Save new model
            self.enhanced_model = new_model
            joblib.dump(self.enhanced_model, self.enhanced_model_path)

            print(f"[ML] Model retrained with {len(new_data)} new samples")
            return True

        except Exception as e:
            print(f"[ML] Retraining failed: {e}")
            return False


# Singleton instance
_scorer_instance = None

def get_enhanced_scorer() -> EnhancedMLScorer:
    """Get singleton instance of enhanced scorer"""
    global _scorer_instance
    if _scorer_instance is None:
        _scorer_instance = EnhancedMLScorer()
    return _scorer_instance


# Example usage
if __name__ == "__main__":
    # Test the enhanced scorer
    scorer = EnhancedMLScorer()

    # Sample bill data
    test_data = {
        'bills': [
            {'amount': 1500, 'payment_timing': 'on_time'},
            {'amount': 1600, 'payment_timing': 'on_time'},
            {'amount': 1450, 'payment_timing': 'late'},
            {'amount': 1550, 'payment_timing': 'on_time'},
            {'amount': 1500, 'payment_timing': 'on_time'},
            {'amount': 1580, 'payment_timing': 'on_time'},
        ],
        'matched_pairs': [1, 2, 3, 4, 5, 6]  # Has receipts
    }

    score, confidence, explanation = scorer.predict_score(test_data)

    print(f"\n[TEST] Predicted Score: {score:.2f}")
    print(f"[TEST] Confidence: {confidence:.2%}")
    print(f"[TEST] Explanation: {json.dumps(explanation, indent=2)}")
