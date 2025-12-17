"""
PATTERN LEARNER - Learn extraction patterns from training data
Analyzes successful extractions to improve future performance
"""

import json
import re
from typing import Dict, List, Tuple, Set
from datetime import datetime
from collections import Counter, defaultdict


class PatternLearner:
    """
    Learns patterns from training data to improve extraction accuracy
    """

    def __init__(self, training_data_path: str = "data/ml_learning.json"):
        self.training_data_path = training_data_path
        self.learned_patterns = {
            'date_patterns': set(),
            'amount_patterns': set(),
            'category_keywords': defaultdict(set),
            'provider_patterns': set()
        }

    def analyze_training_data(self) -> Dict:
        """
        Analyze historical interactions to learn common patterns
        """
        try:
            with open(self.training_data_path, 'r') as f:
                data = json.load(f)
        except:
            return {'error': 'Could not load training data'}

        interactions = data.get('interactions', [])

        if not interactions:
            return {'error': 'No training data available'}

        # Analyze patterns
        results = {
            'total_interactions': len(interactions),
            'patterns_found': {
                'date_patterns': [],
                'amount_patterns': [],
                'category_distribution': {},
                'feature_insights': {}
            }
        }

        # 1. Category distribution analysis
        category_counts = Counter([i.get('category', 'unknown') for i in interactions])
        results['patterns_found']['category_distribution'] = dict(category_counts.most_common())

        # 2. Feature analysis - find optimal ranges
        feature_stats = self._analyze_features(interactions)
        results['patterns_found']['feature_insights'] = feature_stats

        # 3. Success pattern analysis
        successful = [i for i in interactions if i.get('ml_score', 0) > 200]
        if successful:
            success_patterns = self._extract_success_patterns(successful)
            results['patterns_found']['success_criteria'] = success_patterns

        return results

    def _analyze_features(self, interactions: List[Dict]) -> Dict:
        """
        Analyze feature distributions to find optimal ranges
        """
        features = {
            'bill_count': [],
            'avg_amount': [],
            'amount_variance': [],
            'payment_consistency': [],
            'date_span_days': [],
            'ml_score': []
        }

        for interaction in interactions:
            if 'features' in interaction:
                f = interaction['features']
                features['bill_count'].append(f.get('bill_count', 0))
                features['avg_amount'].append(f.get('avg_amount', 0))
                features['amount_variance'].append(f.get('amount_variance', 0))
                features['payment_consistency'].append(f.get('payment_consistency', 0))
                features['date_span_days'].append(f.get('date_span_days', 0))
                features['ml_score'].append(interaction.get('ml_score', 0))

        stats = {}
        for feature_name, values in features.items():
            if values:
                stats[feature_name] = {
                    'min': min(values),
                    'max': max(values),
                    'avg': sum(values) / len(values),
                    'count': len(values)
                }

        return stats

    def _extract_success_patterns(self, successful_interactions: List[Dict]) -> Dict:
        """
        Extract patterns from successful interactions
        """
        # Find common characteristics of high-scoring interactions
        patterns = {
            'high_consistency_threshold': None,
            'optimal_bill_count': None,
            'amount_stability_range': None
        }

        # Payment consistency of successful interactions
        consistency_values = [
            i['features'].get('payment_consistency', 0)
            for i in successful_interactions
            if 'features' in i
        ]
        if consistency_values:
            patterns['high_consistency_threshold'] = sum(consistency_values) / len(consistency_values)

        # Optimal bill count
        bill_counts = [
            i['features'].get('bill_count', 0)
            for i in successful_interactions
            if 'features' in i
        ]
        if bill_counts:
            patterns['optimal_bill_count'] = {
                'min': min(bill_counts),
                'max': max(bill_counts),
                'most_common': Counter(bill_counts).most_common(1)[0][0]
            }

        # Amount stability (low variance = good)
        variances = [
            i['features'].get('amount_variance', 0)
            for i in successful_interactions
            if 'features' in i and i['features'].get('amount_variance', 0) > 0
        ]
        if variances:
            patterns['amount_stability_range'] = {
                'min_variance': min(variances),
                'max_variance': max(variances),
                'avg_variance': sum(variances) / len(variances)
            }

        return patterns

    def get_category_keywords(self, category: str) -> List[str]:
        """
        Get learned keywords for a specific category
        """
        # Load learned patterns
        try:
            with open('data/learned_bill_patterns.json', 'r') as f:
                patterns = json.load(f)
                return patterns.get(category, {}).get('keywords', [])
        except:
            return []

    def suggest_extraction_improvements(self) -> Dict:
        """
        Analyze training data and suggest improvements to extraction logic
        """
        analysis = self.analyze_training_data()

        if 'error' in analysis:
            return analysis

        insights = analysis['patterns_found']
        suggestions = {
            'recommendations': [],
            'confidence_thresholds': {},
            'feature_weights': {}
        }

        # Analyze feature insights for recommendations
        if 'feature_insights' in insights:
            feature_stats = insights['feature_insights']

            # Payment consistency recommendation
            if 'payment_consistency' in feature_stats:
                avg_consistency = feature_stats['payment_consistency']['avg']
                suggestions['recommendations'].append({
                    'feature': 'payment_consistency',
                    'insight': f"Average payment consistency in training data: {avg_consistency:.2f}",
                    'recommendation': f"Consider adjusting threshold to {avg_consistency * 0.8:.2f} for more lenient acceptance"
                })

            # Bill count recommendation
            if 'bill_count' in feature_stats:
                avg_bills = feature_stats['bill_count']['avg']
                min_bills = feature_stats['bill_count']['min']
                max_bills = feature_stats['bill_count']['max']
                suggestions['recommendations'].append({
                    'feature': 'bill_count',
                    'insight': f"Typical bill count: {avg_bills:.1f} (range: {min_bills}-{max_bills})",
                    'recommendation': f"Minimum 6 bills is appropriate based on training data"
                })

            # Amount variance recommendation
            if 'amount_variance' in feature_stats:
                avg_variance = feature_stats['amount_variance']['avg']
                suggestions['recommendations'].append({
                    'feature': 'amount_variance',
                    'insight': f"Average amount variance: {avg_variance:.2f}",
                    'recommendation': f"Bills with variance < {avg_variance * 2:.0f} show more stability"
                })

        # Success pattern recommendations
        if 'success_criteria' in insights:
            success = insights['success_criteria']
            if success.get('high_consistency_threshold'):
                suggestions['confidence_thresholds']['payment_consistency'] = success['high_consistency_threshold']

        return suggestions


def load_and_analyze_patterns():
    """
    Convenience function to load and analyze training data
    """
    learner = PatternLearner()

    print("=" * 60)
    print("PATTERN LEARNING FROM TRAINING DATA")
    print("=" * 60)

    # Analyze training data
    analysis = learner.analyze_training_data()

    if 'error' not in analysis:
        print(f"\n✓ Analyzed {analysis['total_interactions']} training interactions")

        # Category distribution
        print("\n[CATEGORY DISTRIBUTION]")
        categories = analysis['patterns_found']['category_distribution']
        for cat, count in list(categories.items())[:5]:
            print(f"  {cat}: {count} interactions")

        # Feature insights
        print("\n[FEATURE INSIGHTS]")
        features = analysis['patterns_found'].get('feature_insights', {})
        for feature_name, stats in features.items():
            if feature_name != 'ml_score':
                print(f"  {feature_name}:")
                print(f"    Range: {stats['min']:.2f} - {stats['max']:.2f}")
                print(f"    Average: {stats['avg']:.2f}")

    # Get improvement suggestions
    suggestions = learner.suggest_extraction_improvements()

    if 'recommendations' in suggestions:
        print("\n[RECOMMENDATIONS]")
        for rec in suggestions['recommendations']:
            print(f"\n  Feature: {rec['feature']}")
            print(f"  Insight: {rec['insight']}")
            print(f"  → {rec['recommendation']}")

    print("\n" + "=" * 60)

    return analysis, suggestions


if __name__ == "__main__":
    load_and_analyze_patterns()
