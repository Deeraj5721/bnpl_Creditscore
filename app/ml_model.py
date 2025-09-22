# app/ml_model.py
import os
import joblib
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
import json

MODEL_PATH = os.path.join("models", "credit_model.pkl")
TRAINING_LOG_PATH = os.path.join("models", "training_log.json")
AUTO_RETRAIN_DATA_PATH = os.path.join("data", "auto_training_data.csv")

def train_model(data_path="data/historical_data.csv"):
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    df = pd.read_csv(data_path)
    if "credit_score" not in df.columns:
        raise ValueError("historical CSV must have 'credit_score' column")
    X = df[["total_amount", "overdue_count", "avg_monthly", "income"]]
    y = df["credit_score"]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Model trained and saved at", MODEL_PATH)

def retrain_with_recent_data(recent_interactions: List[Dict]) -> bool:
    """Retrain ML model with recent interaction data for improved accuracy"""
    try:
        import pandas as pd
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_squared_error

        # Convert interactions to training data
        training_data = []
        for interaction in recent_interactions:
            if "ml_input" in interaction:
                # Bank statement users
                ml_input = interaction["ml_input"]
                training_data.append({
                    "total_amount": ml_input.get("total_amount", 0),
                    "overdue_count": ml_input.get("overdue_count", 0),
                    "avg_monthly": ml_input.get("avg_monthly", 0),
                    "income": ml_input.get("income", 0),
                    "primary_balance": ml_input.get("primary_balance", 0),
                    "balance_confidence": ml_input.get("balance_confidence", 0),
                    "has_valid_date": ml_input.get("has_valid_date", 0),
                    "date_score_adjustment": ml_input.get("date_score_adjustment", 0),
                    "payment_consistency": interaction.get("payment_behavior", {}).get("consistency", 0.5),
                    "target_score": interaction["final_score"]
                })
            elif "scoring_type" in interaction and interaction["scoring_type"] == "alternative_credit":
                # Alternative credit users
                training_data.append({
                    "total_amount": interaction.get("avg_amount", 0) * interaction.get("bills_count", 1),
                    "overdue_count": interaction.get("bills_count", 1) - int(interaction.get("payment_consistency", 0.5) * interaction.get("bills_count", 1)),
                    "avg_monthly": interaction.get("avg_amount", 0),
                    "income": 0,  # Not available for alternative credit
                    "primary_balance": 0,
                    "balance_confidence": 0,
                    "has_valid_date": 1,
                    "date_score_adjustment": 0,
                    "payment_consistency": interaction.get("payment_consistency", 0.5),
                    "target_score": interaction["final_score"]
                })

        if len(training_data) < 10:  # Need minimum data for training
            return False

        # Create DataFrame
        df = pd.DataFrame(training_data)

        # Prepare features and target
        feature_cols = ["total_amount", "overdue_count", "avg_monthly", "income",
                       "primary_balance", "balance_confidence", "has_valid_date",
                       "date_score_adjustment"]
        X = df[feature_cols]
        y = df["target_score"]

        # Train improved model
        model = RandomForestRegressor(
            n_estimators=150,  # Increased from 100
            max_depth=10,
            min_samples_split=3,
            min_samples_leaf=2,
            random_state=42
        )

        # Split for validation
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model.fit(X_train, y_train)

        # Validate accuracy
        predictions = model.predict(X_test)
        mse = mean_squared_error(y_test, predictions)

        # Only update model if accuracy is reasonable
        if mse < 10000:  # Threshold for acceptable error
            # Save updated model
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            joblib.dump(model, MODEL_PATH)

            # Log training success
            log_training_update(len(training_data), mse)
            print(f"Model retrained with {len(training_data)} interactions, MSE: {mse:.2f}")
            return True
        else:
            print(f"Model accuracy too low (MSE: {mse:.2f}), keeping existing model")
            return False

    except Exception as e:
        print(f"Retraining error: {e}")
        return False


def log_training_update(data_points: int, accuracy: float):
    """Log training updates for monitoring"""
    try:
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "data_points_used": data_points,
            "model_accuracy": accuracy,
            "training_type": "real_time_learning"
        }

        if os.path.exists(TRAINING_LOG_PATH):
            with open(TRAINING_LOG_PATH, 'r') as f:
                logs = json.load(f)
        else:
            logs = []

        logs.append(log_data)
        # Keep only last 50 training logs
        if len(logs) > 50:
            logs = logs[-50:]

        with open(TRAINING_LOG_PATH, 'w') as f:
            json.dump(logs, f, indent=2)
    except:
        pass


def predict_credit_score(features: dict):
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            import pandas as pd
            X = pd.DataFrame([{
                "total_amount": features.get("total_amount", 0),
                "overdue_count": features.get("overdue_count", 0),
                "avg_monthly": features.get("avg_monthly", 0),
                "income": features.get("income", 0),
                "primary_balance": features.get("primary_balance", 0),
                "balance_confidence": features.get("balance_confidence", 0),
                "has_valid_date": features.get("has_valid_date", 0),
                "date_score_adjustment": features.get("date_score_adjustment", 0),
            }])
            score = float(model.predict(X)[0])
            status = True if score >= 600 else False
            return status, round(score, 2)
        except Exception as e:
            print("Error loading model:", e)

    income = features.get("income", 0)
    total = features.get("total_amount", 0)
    overdue = features.get("overdue_count", 0)
    avg_monthly = features.get("avg_monthly", 0)

    score = 0.0
    score += min(400, (income / 1000) * 10)
    score += min(300, (total / 1000) * 5)
    score += max(0, 200 - overdue * 50)
    score = max(0.0, min(900.0, score))
    status = True if score >= 600 else False
    return status, round(score, 2)

def generate_training_data_from_rules(rules: Dict, num_samples: int = 1000) -> pd.DataFrame:
    """
    Generate synthetic training data based on current business rules
    This ensures ML model aligns with business logic
    """
    np.random.seed(42)
    training_data = []

    file_type_rules = rules.get("file_type_rules", {})
    balance_rules = rules.get("balance_based_eligibility", {})

    for _ in range(num_samples):
        # Generate realistic financial profiles
        income = np.random.choice([
            np.random.normal(30000, 10000),    # Low income
            np.random.normal(75000, 25000),    # Medium income
            np.random.normal(150000, 50000),   # High income
            np.random.normal(300000, 100000)   # Very high income
        ])
        income = max(0, income)

        total_amount = np.random.normal(income * 0.3, income * 0.1)
        total_amount = max(0, total_amount)

        overdue_count = np.random.choice([0, 0, 0, 1, 1, 2, 3], p=[0.4, 0.2, 0.2, 0.1, 0.05, 0.03, 0.02])
        avg_monthly = total_amount / 12 if total_amount > 0 else 0

        # Generate balance (for bank statements)
        balance = np.random.choice([
            np.random.normal(income * 2, income * 0.5),      # 2x income balance
            np.random.normal(income * 5, income * 1),        # 5x income balance
            np.random.normal(income * 0.5, income * 0.2)     # 0.5x income balance
        ])
        balance = max(0, balance)

        # Apply business rules to determine target score
        score = 300  # Base score

        # Income scoring (from rules)
        if income >= 200000:
            score += rules.get("income_range_scores", {}).get("above_200000", 500)
        elif income >= 100000:
            score += rules.get("income_range_scores", {}).get("100000_200000", 450)
        elif income >= 50000:
            score += rules.get("income_range_scores", {}).get("50000_100000", 350)
        elif income >= 25000:
            score += rules.get("income_range_scores", {}).get("25000_50000", 200)

        # Balance-based scoring (NEW)
        if balance >= balance_rules.get("min_balance_thresholds", {}).get("platinum", {}).get("balance", 500000):
            score += 400  # Platinum tier bonus
        elif balance >= balance_rules.get("min_balance_thresholds", {}).get("gold", {}).get("balance", 200000):
            score += 300  # Gold tier bonus
        elif balance >= balance_rules.get("min_balance_thresholds", {}).get("silver", {}).get("balance", 100000):
            score += 200  # Silver tier bonus
        elif balance >= balance_rules.get("min_balance_thresholds", {}).get("basic", {}).get("balance", 50000):
            score += 100  # Basic tier bonus

        # Overdue penalty
        overdue_penalties = rules.get("overdue_penalties", {})
        if overdue_count == 0:
            score += overdue_penalties.get("0_overdue", 200)
        elif overdue_count == 1:
            score += overdue_penalties.get("1_overdue", 50)
        elif overdue_count == 2:
            score += overdue_penalties.get("2_overdue", -50)
        elif overdue_count == 3:
            score += overdue_penalties.get("3_overdue", -150)
        else:
            score += overdue_penalties.get("4_plus_overdue", -300)

        # Ensure score is within bounds
        score = max(300, min(900, score))

        training_data.append({
            'income': income,
            'total_amount': total_amount,
            'overdue_count': overdue_count,
            'avg_monthly': avg_monthly,
            'balance': balance,  # New feature
            'credit_score': score
        })

    return pd.DataFrame(training_data)

def check_retrain_needed(rules: Dict) -> Tuple[bool, str]:
    """
    Check if model needs retraining based on rules changes or performance
    """
    try:
        if os.path.exists(TRAINING_LOG_PATH):
            with open(TRAINING_LOG_PATH, 'r') as f:
                log = json.load(f)

            last_training = datetime.fromisoformat(log.get('last_training', '2000-01-01'))
            last_rules_hash = log.get('rules_hash', '')

            # Check if rules changed
            current_rules_hash = str(hash(str(rules)))
            if current_rules_hash != last_rules_hash:
                return True, "Business rules have changed"

            # Check if training is old (older than 30 days)
            if (datetime.now() - last_training).days > 30:
                return True, "Model training is over 30 days old"

            # Check if we have new data samples
            if os.path.exists(AUTO_RETRAIN_DATA_PATH):
                auto_data = pd.read_csv(AUTO_RETRAIN_DATA_PATH)
                if len(auto_data) > log.get('last_sample_count', 0) + 100:
                    return True, "New training samples available"

        else:
            return True, "No training history found"

    except Exception as e:
        return True, f"Error checking retrain status: {e}"

    return False, "No retraining needed"

def adaptive_train_model(rules: Dict, force_retrain: bool = False) -> Dict:
    """
    Adaptively train the ML model based on current rules and data
    """
    # Check if retraining is needed
    retrain_needed, reason = check_retrain_needed(rules)

    if not retrain_needed and not force_retrain:
        return {
            "status": "skipped",
            "reason": "No retraining needed",
            "last_training": get_last_training_date()
        }

    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_squared_error, r2_score

        # Generate synthetic training data from rules
        synthetic_data = generate_training_data_from_rules(rules, 1000)

        # Add real data if available
        real_data_paths = [
            "data/historical_data.csv",
            AUTO_RETRAIN_DATA_PATH
        ]

        all_data = [synthetic_data]
        for path in real_data_paths:
            if os.path.exists(path):
                try:
                    real_data = pd.read_csv(path)
                    # Ensure columns match
                    if 'credit_score' in real_data.columns:
                        all_data.append(real_data)
                except Exception as e:
                    print(f"Warning: Could not load {path}: {e}")

        # Combine all data
        combined_data = pd.concat(all_data, ignore_index=True)

        # Prepare features - match exactly what main.py sends
        feature_cols = ["total_amount", "overdue_count", "avg_monthly", "income"]

        # Add primary_balance feature (AI-enhanced) - match main.py naming
        if "balance" in combined_data.columns:
            combined_data["primary_balance"] = combined_data["balance"]
        elif "primary_balance" not in combined_data.columns:
            combined_data["primary_balance"] = 0
        feature_cols.append("primary_balance")

        # Add balance confidence feature
        if "balance_confidence" not in combined_data.columns:
            combined_data["balance_confidence"] = 0.8  # Default confidence
        feature_cols.append("balance_confidence")

        # Add date validation feature
        if "has_valid_date" not in combined_data.columns:
            combined_data["has_valid_date"] = 1  # Assume valid for synthetic data
        feature_cols.append("has_valid_date")

        # Add date score adjustment feature
        if "date_score_adjustment" not in combined_data.columns:
            combined_data["date_score_adjustment"] = 0  # Default no adjustment
        feature_cols.append("date_score_adjustment")

        X = combined_data[feature_cols]
        y = combined_data["credit_score"]

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train enhanced model
        model = RandomForestRegressor(
            n_estimators=150,  # More trees
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )

        model.fit(X_train, y_train)

        # Evaluate model
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Save model
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(model, MODEL_PATH)

        # Update training log
        log_data = {
            "last_training": datetime.now().isoformat(),
            "rules_hash": str(hash(str(rules))),
            "training_samples": len(combined_data),
            "last_sample_count": len(combined_data),
            "model_performance": {
                "mse": float(mse),
                "r2_score": float(r2),
                "features_used": feature_cols
            },
            "retrain_reason": reason
        }

        os.makedirs(os.path.dirname(TRAINING_LOG_PATH), exist_ok=True)
        with open(TRAINING_LOG_PATH, 'w') as f:
            json.dump(log_data, f, indent=2)

        return {
            "status": "success",
            "reason": reason,
            "training_samples": len(combined_data),
            "model_performance": {
                "mse": float(mse),
                "r2_score": float(r2)
            },
            "features_used": feature_cols
        }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "reason": reason
        }

def get_last_training_date() -> str:
    """Get the last training date"""
    try:
        if os.path.exists(TRAINING_LOG_PATH):
            with open(TRAINING_LOG_PATH, 'r') as f:
                log = json.load(f)
            return log.get('last_training', 'Never')
    except:
        pass
    return 'Never'

def collect_training_sample(features: Dict, actual_outcome: str, rules_decision: bool):
    """
    Collect real-world samples for continuous learning
    """
    try:
        # Convert outcome to score
        if actual_outcome == "approved":
            actual_score = 750  # Good customer
        elif actual_outcome == "rejected_but_should_approve":
            actual_score = 650  # Model missed this
        elif actual_outcome == "approved_but_defaulted":
            actual_score = 400  # Model was wrong
        else:
            actual_score = 500  # Neutral

        sample = {
            'income': features.get('income', 0),
            'total_amount': features.get('total_amount', 0),
            'overdue_count': features.get('overdue_count', 0),
            'avg_monthly': features.get('avg_monthly', 0),
            'balance': features.get('primary_balance', 0),
            'credit_score': actual_score,
            'collection_date': datetime.now().isoformat(),
            'actual_outcome': actual_outcome
        }

        # Append to auto training data
        os.makedirs(os.path.dirname(AUTO_RETRAIN_DATA_PATH), exist_ok=True)

        if os.path.exists(AUTO_RETRAIN_DATA_PATH):
            existing_data = pd.read_csv(AUTO_RETRAIN_DATA_PATH)
            new_data = pd.concat([existing_data, pd.DataFrame([sample])], ignore_index=True)
        else:
            new_data = pd.DataFrame([sample])

        new_data.to_csv(AUTO_RETRAIN_DATA_PATH, index=False)

    except Exception as e:
        print(f"Error collecting training sample: {e}")
