# app/dynamic_trainer.py
"""
Dynamic ML Training System for BNPL Credit Scoring
Automatically adapts to any dataset structure and creates optimal features
"""
import os
import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

class DynamicTrainer:
    def __init__(self, config_path="config/training_config.json"):
        self.config_path = config_path
        self.config = self.load_config()
        self.feature_mappings = {}
        self.encoders = {}

    def load_config(self):
        """Load training configuration with defaults"""
        default_config = {
            "target_column_patterns": [
                "credit_score", "score", "rating", "eligibility",
                "bnpl_score", "final_score"
            ],
            "feature_mappings": {
                "income": ["income", "salary", "salary_income", "monthly_income", "gross_income"],
                "total_amount": ["total_amount", "bill_amount", "amount_due", "total_bills", "debt_amount"],
                "overdue_count": ["overdue_count", "late_payments", "missed_payments", "defaults"],
                "avg_monthly": ["avg_monthly", "monthly_avg", "average_bill", "avg_amount"]
            },
            "derived_features": {
                "income_to_debt_ratio": ["income", "total_amount"],
                "payment_consistency": ["overdue_count", "total_records"],
                "debt_burden": ["total_amount", "income"]
            },
            "model_params": {
                "RandomForest": {
                    "n_estimators": 100,
                    "max_depth": 10,
                    "min_samples_split": 5,
                    "random_state": 42
                },
                "GradientBoosting": {
                    "n_estimators": 100,
                    "learning_rate": 0.1,
                    "max_depth": 5,
                    "random_state": 42
                }
            },
            "target_range": [300, 900],
            "eligibility_threshold": 600
        }

        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                user_config = json.load(f)
                default_config.update(user_config)

        return default_config

    def analyze_dataset(self, file_path):
        """Automatically analyze any dataset and identify relevant columns"""
        print(f"Analyzing dataset: {file_path}")

        # Try different file formats
        if file_path.endswith('.xlsx'):
            df = pd.read_excel(file_path)
        elif file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            raise ValueError("Supported formats: .csv, .xlsx")

        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")

        # Find target column
        target_col = self.find_target_column(df)
        if not target_col:
            print("No target column found. Creating synthetic credit_score...")
            target_col = self.create_synthetic_target(df)

        # Map features
        feature_cols = self.map_features(df)

        # Create derived features
        df = self.create_derived_features(df, feature_cols)

        return df, target_col, feature_cols

    def find_target_column(self, df):
        """Find the target column (credit score) in the dataset"""
        for pattern in self.config["target_column_patterns"]:
            for col in df.columns:
                if pattern.lower() in col.lower():
                    print(f"Found target column: {col}")
                    return col
        return None

    def create_synthetic_target(self, df):
        """Create synthetic credit score if none exists"""
        target_col = "credit_score"

        # Find relevant columns for creating score
        income_cols = self.find_columns(df, self.config["feature_mappings"]["income"])
        amount_cols = self.find_columns(df, self.config["feature_mappings"]["total_amount"])
        overdue_cols = self.find_columns(df, self.config["feature_mappings"]["overdue_count"])

        # Create basic credit score
        df[target_col] = 600  # Start with neutral score

        if income_cols:
            income_data = df[income_cols].fillna(0).sum(axis=1)
            # Higher income = higher score
            df[target_col] += (income_data / 1000).clip(0, 200)

        if amount_cols:
            amount_data = df[amount_cols].fillna(0).sum(axis=1)
            # Lower debt = higher score
            df[target_col] -= (amount_data / 10000).clip(0, 150)

        if overdue_cols:
            overdue_data = df[overdue_cols].fillna(0).sum(axis=1)
            # Fewer overdues = higher score
            df[target_col] -= overdue_data * 50

        # Ensure within range
        df[target_col] = df[target_col].clip(
            self.config["target_range"][0],
            self.config["target_range"][1]
        )

        print(f"Created synthetic credit_score (range: {df[target_col].min():.0f}-{df[target_col].max():.0f})")
        return target_col

    def find_columns(self, df, patterns):
        """Find columns matching patterns"""
        found_cols = []
        for pattern in patterns:
            for col in df.columns:
                if pattern.lower() in col.lower() and col not in found_cols:
                    found_cols.append(col)
        return found_cols

    def map_features(self, df):
        """Map dataset columns to our standard features"""
        feature_cols = {}

        for feature, patterns in self.config["feature_mappings"].items():
            found = self.find_columns(df, patterns)
            if found:
                feature_cols[feature] = found[0]  # Use first match
                self.feature_mappings[feature] = found[0]
            else:
                print(f"Warning: No column found for {feature}")

        print(f"Mapped features: {feature_cols}")
        return feature_cols

    def create_derived_features(self, df, feature_cols):
        """Create derived features from existing ones"""

        # Income to debt ratio
        if 'income' in feature_cols and 'total_amount' in feature_cols:
            income_col = feature_cols['income']
            amount_col = feature_cols['total_amount']
            df['income_to_debt_ratio'] = df[income_col] / (df[amount_col] + 1)

        # Payment consistency score
        if 'overdue_count' in feature_cols:
            overdue_col = feature_cols['overdue_count']
            df['payment_consistency'] = (1 - df[overdue_col].clip(0, 1)) * 100

        # Debt burden
        if 'income' in feature_cols and 'total_amount' in feature_cols:
            income_col = feature_cols['income']
            amount_col = feature_cols['total_amount']
            df['debt_burden'] = df[amount_col] / (df[income_col] + 1)

        # Age-based grouping if customer_id exists
        if 'customer_id' in df.columns:
            customer_stats = df.groupby('customer_id').agg({
                feature_cols.get('overdue_count', 'overdue_count'): 'sum',
                feature_cols.get('total_amount', 'total_amount'): 'mean'
            }).add_suffix('_customer_avg')

            df = df.merge(customer_stats, left_on='customer_id', right_index=True, how='left')

        return df

    def prepare_training_data(self, df, target_col, feature_cols):
        """Prepare final training dataset"""

        # Get core features
        X_cols = []
        for feature, col_name in feature_cols.items():
            if col_name in df.columns:
                X_cols.append(col_name)

        # Add derived features
        derived_features = ['income_to_debt_ratio', 'payment_consistency', 'debt_burden']
        for feature in derived_features:
            if feature in df.columns:
                X_cols.append(feature)

        # Prepare X and y
        X = df[X_cols].fillna(0)
        y = df[target_col].fillna(self.config["eligibility_threshold"])

        # Handle categorical variables
        for col in X.columns:
            if X[col].dtype == 'object':
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    X[col] = self.encoders[col].fit_transform(X[col].astype(str))
                else:
                    X[col] = self.encoders[col].transform(X[col].astype(str))

        # Rename columns to match API expectations
        column_mapping = {
            feature_cols.get('income', 'income'): 'income',
            feature_cols.get('total_amount', 'total_amount'): 'total_amount',
            feature_cols.get('overdue_count', 'overdue_count'): 'overdue_count',
            feature_cols.get('avg_monthly', 'avg_monthly'): 'avg_monthly'
        }

        X = X.rename(columns=column_mapping)

        # Ensure required columns exist
        required_cols = ['income', 'total_amount', 'overdue_count', 'avg_monthly']
        for col in required_cols:
            if col not in X.columns:
                X[col] = 0

        print(f"Final training features: {list(X.columns)}")
        print(f"Training samples: {len(X)}")

        return X, y

    def train_models(self, X, y):
        """Train and compare multiple models"""

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        results = {}

        # Train RandomForest
        rf_params = self.config["model_params"]["RandomForest"]
        rf_model = RandomForestRegressor(**rf_params)
        rf_model.fit(X_train, y_train)

        rf_pred = rf_model.predict(X_test)
        rf_mae = mean_absolute_error(y_test, rf_pred)
        rf_r2 = r2_score(y_test, rf_pred)

        results['RandomForest'] = {
            'model': rf_model,
            'mae': rf_mae,
            'r2': rf_r2,
            'predictions': rf_pred
        }

        print(f"RandomForest - MAE: {rf_mae:.2f}, R2: {rf_r2:.3f}")

        # Train GradientBoosting
        gb_params = self.config["model_params"]["GradientBoosting"]
        gb_model = GradientBoostingRegressor(**gb_params)
        gb_model.fit(X_train, y_train)

        gb_pred = gb_model.predict(X_test)
        gb_mae = mean_absolute_error(y_test, gb_pred)
        gb_r2 = r2_score(y_test, gb_pred)

        results['GradientBoosting'] = {
            'model': gb_model,
            'mae': gb_mae,
            'r2': gb_r2,
            'predictions': gb_pred
        }

        print(f"GradientBoosting - MAE: {gb_mae:.2f}, R2: {gb_r2:.3f}")

        # Select best model
        best_model_name = min(results.keys(), key=lambda k: results[k]['mae'])
        best_model = results[best_model_name]

        print(f"\nBest model: {best_model_name} (MAE: {best_model['mae']:.2f})")

        return best_model, results, X_test, y_test

    def save_model(self, model, feature_names):
        """Save the trained model and metadata"""

        os.makedirs('models', exist_ok=True)

        # Save model
        joblib.dump(model['model'], 'models/credit_model.pkl')

        # Save feature mappings and encoders
        joblib.dump(self.feature_mappings, 'models/feature_mappings.pkl')
        joblib.dump(self.encoders, 'models/encoders.pkl')

        # Save metadata
        metadata = {
            'mae': model['mae'],
            'r2': model['r2'],
            'features': list(feature_names),
            'model_type': type(model['model']).__name__,
            'feature_mappings': self.feature_mappings,
            'config': self.config
        }

        with open('models/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"Model saved successfully!")
        print(f"- Model: models/credit_model.pkl")
        print(f"- Metadata: models/model_metadata.json")

    def train_from_file(self, file_path):
        """Complete training pipeline from file"""

        print(f"=== Dynamic BNPL Model Training ===")

        # Analyze dataset
        df, target_col, feature_cols = self.analyze_dataset(file_path)

        # Prepare training data
        X, y = self.prepare_training_data(df, target_col, feature_cols)

        # Train models
        best_model, all_results, X_test, y_test = self.train_models(X, y)

        # Save model
        self.save_model(best_model, X.columns)

        return best_model, X, y

def train_dynamic_model(file_path=None):
    """Main function to train model dynamically"""

    if not file_path:
        # Try to find any training data
        possible_files = [
            'dummy_bills_dataset.xlsx',
            'data/training_data.csv',
            'data/enhanced_bills_dataset.csv',
            'training_data.xlsx',
            'training_data.csv'
        ]

        for f in possible_files:
            if os.path.exists(f):
                file_path = f
                break

        if not file_path:
            print("No training data found! Please provide a dataset.")
            return None

    trainer = DynamicTrainer()
    return trainer.train_from_file(file_path)

if __name__ == "__main__":
    train_dynamic_model()