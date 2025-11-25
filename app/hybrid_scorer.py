# app/hybrid_scorer.py
"""
Intelligent Hybrid Scoring System for BNPL
Combines ML predictions with business rules using dynamic weighting
"""
import numpy as np
from typing import Dict, List, Tuple, Any
import json
import os

class HybridScorer:
    def __init__(self, rules_config: Dict = None):
        self.rules_config = rules_config or {}
        self.scoring_methods = {
            "conservative": {"ml_weight": 0.3, "rules_weight": 0.7},
            "balanced": {"ml_weight": 0.5, "rules_weight": 0.5},
            "aggressive": {"ml_weight": 0.7, "rules_weight": 0.3},
            "ml_focused": {"ml_weight": 0.8, "rules_weight": 0.2},
            "rules_focused": {"ml_weight": 0.2, "rules_weight": 0.8}
        }

    def calculate_ml_confidence(self, ml_score: float, features: Dict) -> float:
        """
        AI-Enhanced ML confidence calculation
        Returns confidence score 0-100
        """
        confidence_factors = []

        # 1. Score stability
        if 300 <= ml_score <= 900:
            distance_from_boundaries = abs(ml_score - 600) / 300
            confidence_factors.append(min(distance_from_boundaries * 40, 30))

        # 2. AI Feature completeness (NEW)
        ai_features = ['primary_balance', 'balance_confidence', 'has_valid_date', 'date_score_adjustment']
        ai_present = sum(1 for f in ai_features if f in features and features[f] is not None)
        ai_completeness = (ai_present / len(ai_features)) * 35
        confidence_factors.append(ai_completeness)

        # 3. Balance confidence (AI-enhanced)
        balance_confidence = features.get('balance_confidence', 0)
        if balance_confidence > 0:
            confidence_factors.append(balance_confidence * 20)  # Max 20 points

        # 4. Date validation confidence (NEW)
        if features.get('has_valid_date', 0) == 1:
            confidence_factors.append(15)  # Valid date = confidence boost

        # 5. Data quality
        balance = features.get('primary_balance', 0)
        income = features.get('income', 0)

        # AI Balance assessment
        if balance > 50000:  # Has significant balance
            confidence_factors.append(20)
        elif balance > 0:
            confidence_factors.append(10)

        total_confidence = sum(confidence_factors)
        return min(total_confidence, 100)

    def calculate_rules_confidence(self, rules_score: float, reasons: List[str]) -> float:
        """
        Calculate confidence in rules-based prediction
        """
        confidence_factors = []

        # 1. Number of rules applied
        rule_count = len([r for r in reasons if any(keyword in r.lower()
                         for keyword in ['income', 'payment', 'overdue', 'document'])])
        confidence_factors.append(min(rule_count * 10, 40))

        # 2. Score consistency
        if 400 <= rules_score <= 900:
            confidence_factors.append(30)
        elif 200 <= rules_score < 400:
            confidence_factors.append(20)
        else:
            confidence_factors.append(10)

        # 3. Clear indicators in reasons
        strong_indicators = ['income meets', 'no overdue', 'on-time', 'good']
        negative_indicators = ['below threshold', 'overdue', 'late', 'high risk']

        strong_count = sum(1 for reason in reasons
                          for indicator in strong_indicators
                          if indicator in reason.lower())
        negative_count = sum(1 for reason in reasons
                            for indicator in negative_indicators
                            if indicator in reason.lower())

        indicator_confidence = min((strong_count + negative_count) * 8, 30)
        confidence_factors.append(indicator_confidence)

        return min(sum(confidence_factors), 100)

    def validate_ai_features(self, features: Dict) -> Dict[str, Any]:
        """
        Validate and score AI-enhanced features
        """
        validation_results = {
            "balance_confidence_score": 0,
            "date_validation_score": 0,
            "overall_ai_confidence": 0,
            "ai_enhancement_bonus": 0
        }

        # Balance confidence scoring
        balance_confidence = features.get('balance_confidence', 0)
        if balance_confidence > 0.8:
            validation_results["balance_confidence_score"] = 25
        elif balance_confidence > 0.6:
            validation_results["balance_confidence_score"] = 15
        elif balance_confidence > 0.4:
            validation_results["balance_confidence_score"] = 8

        # Date validation scoring
        has_valid_date = features.get('has_valid_date', 0)
        if has_valid_date == 1:
            validation_results["date_validation_score"] = 20

        # Overall AI confidence (combination of all AI features)
        primary_balance = features.get('primary_balance', 0)
        date_adjustment = features.get('date_score_adjustment', 0)

        ai_confidence = (
            validation_results["balance_confidence_score"] +
            validation_results["date_validation_score"] +
            (10 if primary_balance > 0 else 0) +
            (5 if date_adjustment >= 0 else -5)
        )

        validation_results["overall_ai_confidence"] = min(ai_confidence, 60)

        # AI enhancement bonus for high-quality extractions
        if (balance_confidence > 0.7 and has_valid_date == 1 and primary_balance > 50000):
            validation_results["ai_enhancement_bonus"] = 15
        elif (balance_confidence > 0.5 and has_valid_date == 1):
            validation_results["ai_enhancement_bonus"] = 8

        return validation_results

    def get_adaptive_weights(self, ml_confidence: float, rules_confidence: float,
                           scenario: str = "balanced") -> Dict[str, float]:
        """
        Dynamically adjust weights based on confidence levels
        """
        base_weights = self.scoring_methods.get(scenario, self.scoring_methods["balanced"])

        # Confidence difference factor
        confidence_diff = abs(ml_confidence - rules_confidence)

        if confidence_diff > 30:  # Significant confidence difference
            if ml_confidence > rules_confidence:
                # More confident in ML
                ml_weight = min(base_weights["ml_weight"] + 0.2, 0.8)
                rules_weight = 1.0 - ml_weight
            else:
                # More confident in rules
                rules_weight = min(base_weights["rules_weight"] + 0.2, 0.8)
                ml_weight = 1.0 - rules_weight
        else:
            # Similar confidence, use base weights
            ml_weight = base_weights["ml_weight"]
            rules_weight = base_weights["rules_weight"]

        return {
            "ml_weight": ml_weight,
            "rules_weight": rules_weight,
            "confidence_adjusted": confidence_diff > 30
        }

    def calculate_hybrid_score(self, ml_score: float, rules_score: float,
                             features: Dict, reasons: List[str],
                             method: str = "adaptive") -> Dict[str, Any]:
        """
        Calculate final hybrid score with AI-enhanced confidence-based weighting
        """
        # Calculate confidence levels with AI features
        ml_confidence = self.calculate_ml_confidence(ml_score, features)
        rules_confidence = self.calculate_rules_confidence(rules_score, reasons)

        # Validate AI features for enhanced scoring
        ai_validation = self.validate_ai_features(features)

        # Get adaptive weights
        if method == "adaptive":
            weights = self.get_adaptive_weights(ml_confidence, rules_confidence)
        else:
            weights = self.scoring_methods.get(method, self.scoring_methods["balanced"])
            weights["confidence_adjusted"] = False

        # Calculate weighted score
        final_score = (ml_score * weights["ml_weight"]) + (rules_score * weights["rules_weight"])

        # Apply AI enhancement bonus
        final_score += ai_validation["ai_enhancement_bonus"]

        # Apply confidence boost/penalty
        overall_confidence = (ml_confidence + rules_confidence) / 2

        if overall_confidence > 80:
            confidence_modifier = 1.02  # 2% boost for high confidence
        elif overall_confidence < 40:
            confidence_modifier = 0.95  # 5% penalty for low confidence
        else:
            confidence_modifier = 1.0

        final_score *= confidence_modifier

        # Ensure score stays within bounds
        final_score = max(300, min(900, final_score))

        # Determine final decision
        eligibility_threshold = self.rules_config.get("eligibility_criteria", {}).get("min_credit_score", 600)
        is_eligible = final_score >= eligibility_threshold

        # Generate explanation with AI context
        explanation = self._generate_explanation(
            ml_score, rules_score, final_score, weights,
            ml_confidence, rules_confidence, overall_confidence, ai_validation
        )

        return {
            "final_score": round(final_score, 2),
            "is_eligible": is_eligible,
            "scoring_breakdown": {
                "ml_score": round(ml_score, 2),
                "rules_score": round(rules_score, 2),
                "ml_weight": round(weights["ml_weight"], 2),
                "rules_weight": round(weights["rules_weight"], 2),
                "confidence_adjusted": weights.get("confidence_adjusted", False),
                "ai_enhancement_bonus": ai_validation["ai_enhancement_bonus"]
            },
            "confidence_analysis": {
                "ml_confidence": round(ml_confidence, 2),
                "rules_confidence": round(rules_confidence, 2),
                "overall_confidence": round(overall_confidence, 2),
                "confidence_level": self._get_confidence_level(overall_confidence),
                "ai_validation": {
                    "balance_confidence_score": ai_validation["balance_confidence_score"],
                    "date_validation_score": ai_validation["date_validation_score"],
                    "overall_ai_confidence": ai_validation["overall_ai_confidence"]
                }
            },
            "explanation": explanation
        }

    def _generate_explanation(self, ml_score: float, rules_score: float, final_score: float,
                            weights: Dict, ml_conf: float, rules_conf: float, overall_conf: float, ai_validation: Dict = None) -> str:
        """Generate human-readable explanation of the scoring decision with AI context"""

        explanations = []

        # Weight explanation
        if weights.get("confidence_adjusted", False):
            if weights["ml_weight"] > 0.6:
                explanations.append(f"ML model weighted higher ({weights['ml_weight']:.0%}) due to higher confidence")
            else:
                explanations.append(f"Business rules weighted higher ({weights['rules_weight']:.0%}) due to higher confidence")
        else:
            explanations.append(f"Balanced approach: ML ({weights['ml_weight']:.0%}) + Rules ({weights['rules_weight']:.0%})")

        # AI enhancement explanation
        if ai_validation and ai_validation.get("ai_enhancement_bonus", 0) > 0:
            explanations.append(f"AI extraction quality bonus: +{ai_validation['ai_enhancement_bonus']} points")

        # Score explanation
        score_diff = abs(ml_score - rules_score)
        if score_diff > 100:
            explanations.append(f"ML and rules show different assessments (difference: {score_diff:.0f} points)")
        else:
            explanations.append("ML and business rules are in agreement")

        # AI validation explanation
        if ai_validation:
            if ai_validation.get("overall_ai_confidence", 0) > 40:
                explanations.append("AI extraction shows high-quality data with valid dates and balance confidence")
            elif ai_validation.get("date_validation_score", 0) > 0:
                explanations.append("Document dates validated successfully")

        # Confidence explanation
        if overall_conf > 80:
            explanations.append("High confidence in prediction - strong data quality")
        elif overall_conf < 40:
            explanations.append("Lower confidence - limited data or unclear patterns")
        else:
            explanations.append("Moderate confidence in prediction")

        return ". ".join(explanations)

    def _get_confidence_level(self, confidence: float) -> str:
        """Convert confidence score to human-readable level"""
        if confidence >= 80:
            return "High"
        elif confidence >= 60:
            return "Moderate"
        elif confidence >= 40:
            return "Low"
        else:
            return "Very Low"

    def compare_scoring_methods(self, ml_score: float, rules_score: float,
                              features: Dict, reasons: List[str]) -> Dict[str, Any]:
        """
        Compare results from different scoring methods for A/B testing
        """
        results = {}

        for method_name in self.scoring_methods.keys():
            result = self.calculate_hybrid_score(ml_score, rules_score, features, reasons, method_name)
            results[method_name] = {
                "final_score": result["final_score"],
                "is_eligible": result["is_eligible"],
                "weights": result["scoring_breakdown"]
            }

        # Add adaptive method
        adaptive_result = self.calculate_hybrid_score(ml_score, rules_score, features, reasons, "adaptive")
        results["adaptive"] = {
            "final_score": adaptive_result["final_score"],
            "is_eligible": adaptive_result["is_eligible"],
            "weights": adaptive_result["scoring_breakdown"]
        }

        return results

    def get_recommended_method(self, ml_confidence: float, rules_confidence: float,
                             data_quality: str = "medium") -> str:
        """
        Recommend best scoring method based on confidence and data quality
        """
        if data_quality == "high" and ml_confidence > 80:
            return "ml_focused"
        elif data_quality == "low" or rules_confidence > ml_confidence + 20:
            return "rules_focused"
        elif abs(ml_confidence - rules_confidence) > 30:
            return "adaptive"
        else:
            return "balanced"

    def apply_receipt_verification_bonus(
        self,
        base_score: float,
        payment_behavior: Dict,
        config: Dict = None
    ) -> Tuple[float, Dict]:
        """
        Apply bonuses for receipt-verified payments

        Args:
            base_score: The base credit score before receipt bonuses
            payment_behavior: Dict with payment analysis from matched pairs
            config: Receipt verification config

        Returns:
            Tuple of (adjusted_score, bonus_breakdown)
        """
        if not config:
            config = self.rules_config.get("receipt_verification", {})

        if not config.get("enabled", False):
            return base_score, {}

        bonus_breakdown = {}
        total_bonus = 0

        verification_config = config.get("verification_bonus", {})
        timing_config = config.get("payment_timing_scoring", {})

        # 1. Verified payment bonus (base bonus for having receipts)
        if payment_behavior.get("total_matched", 0) > 0:
            verified_bonus = verification_config.get("verified_payment_bonus", 50)
            bonus_breakdown["verified_payment_bonus"] = verified_bonus
            total_bonus += verified_bonus

        # 2. High confidence match bonus
        avg_confidence = payment_behavior.get("average_match_confidence", 0)
        if avg_confidence >= 0.9:
            high_conf_bonus = verification_config.get("high_confidence_match_bonus", 25)
            bonus_breakdown["high_confidence_match_bonus"] = high_conf_bonus
            total_bonus += high_conf_bonus

        # 3. All receipts verified bonus (perfect documentation)
        total_bills = payment_behavior.get("total_bills", 0)
        total_matched = payment_behavior.get("total_matched", 0)
        if total_bills > 0 and total_matched == total_bills:
            all_verified_bonus = verification_config.get("all_receipts_verified_bonus", 100)
            bonus_breakdown["all_receipts_verified_bonus"] = all_verified_bonus
            total_bonus += all_verified_bonus

        # 4. Payment timing bonuses/penalties
        early_count = payment_behavior.get("early_payments", 0)
        late_count = payment_behavior.get("late_payments", 0)
        has_fines = payment_behavior.get("has_late_fees", False)

        # Early payment bonus (capped to prevent score inflation)
        if early_count > 0:
            per_early_bonus = timing_config.get("early_payment_bonus", 75)
            # Cap at maximum 3 early payments to prevent excessive bonus
            capped_early_count = min(early_count, 3)
            early_bonus = per_early_bonus * capped_early_count
            bonus_breakdown["early_payment_bonus"] = early_bonus
            bonus_breakdown["early_payments_counted"] = f"{capped_early_count}/{early_count}"
            total_bonus += early_bonus

        # Late payment penalty (NO CAP - every late payment should be penalized)
        if late_count > 0:
            per_late_penalty = timing_config.get("late_payment_penalty", -125)
            late_penalty = per_late_penalty * late_count
            bonus_breakdown["late_payment_penalty"] = late_penalty
            bonus_breakdown["late_payments_count"] = late_count
            total_bonus += late_penalty

            # Additional penalty for excessive late payments (more than 2)
            if late_count > 2:
                excessive_late_penalty = -50 * (late_count - 2)
                bonus_breakdown["excessive_late_penalty"] = excessive_late_penalty
                total_bonus += excessive_late_penalty

        # Fine presence penalty (applied if ANY payment had a fine)
        if has_fines:
            fine_penalty = timing_config.get("fine_present_penalty", -50)
            bonus_breakdown["fine_present_penalty"] = fine_penalty
            total_bonus += fine_penalty

        # 5. Payment behavior multiplier
        payment_multiplier = payment_behavior.get("payment_score_multiplier", 1.0)
        if payment_multiplier != 1.0:
            multiplier_bonus = base_score * (payment_multiplier - 1.0)
            bonus_breakdown["payment_behavior_multiplier"] = {
                "multiplier": payment_multiplier,
                "bonus": multiplier_bonus
            }
            total_bonus += multiplier_bonus

        adjusted_score = base_score + total_bonus

        # CRITICAL: Cap the score at 700 (max for alternative credit scoring)
        adjusted_score = min(adjusted_score, 700)

        bonus_breakdown["total_bonus"] = total_bonus
        bonus_breakdown["base_score"] = base_score
        bonus_breakdown["adjusted_score"] = adjusted_score

        return adjusted_score, bonus_breakdown

    def calculate_receipt_verified_score(
        self,
        ml_score: float,
        rules_score: float,
        payment_behavior: Dict,
        features: Dict,
        reasons: List = None,
        method: str = "balanced"
    ) -> Dict:
        """
        Calculate hybrid score with receipt verification enhancements

        Args:
            ml_score: ML model prediction
            rules_score: Rules-based score
            payment_behavior: Payment analysis from matched bill-receipt pairs
            features: Feature dictionary
            reasons: List of rule-based reasoning strings
            method: Scoring method to use

        Returns:
            Dict with final score and detailed breakdown
        """
        if reasons is None:
            reasons = []

        # First calculate base hybrid score
        base_result = self.calculate_hybrid_score(
            ml_score=ml_score,
            rules_score=rules_score,
            features=features,
            reasons=reasons,
            method=method
        )

        # Apply receipt verification bonuses
        adjusted_score, bonus_breakdown = self.apply_receipt_verification_bonus(
            base_score=base_result["final_score"],
            payment_behavior=payment_behavior,
            config=self.rules_config.get("receipt_verification", {})
        )

        # CRITICAL: Ensure final score never exceeds 700 (alternative credit max)
        final_capped_score = min(int(adjusted_score), 700)

        # Build result
        result = {
            "final_score": final_capped_score,
            "base_hybrid_score": base_result["final_score"],
            "is_eligible": final_capped_score >= 550,
            "receipt_verified": payment_behavior.get("total_matched", 0) > 0,
            "scoring_breakdown": {
                "ml_score": ml_score,
                "rules_score": rules_score,
                "base_hybrid": base_result["final_score"],
                "receipt_bonuses": bonus_breakdown,
                "final": final_capped_score
            },
            "payment_behavior": payment_behavior,
            "confidence_metrics": base_result.get("confidence_metrics", {})
        }

        return result