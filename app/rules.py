# app/rules.py
import json
import os
from typing import Dict, List, Tuple, Any
from datetime import datetime

RULES_PATH = os.path.join("config", "rules.json")
_rules_cache = None
_last_modified = None

def load_rules(force_reload=False):
    """Load rules from JSON with caching and hot-reload capability"""
    global _rules_cache, _last_modified

    if not os.path.exists(RULES_PATH):
        raise FileNotFoundError(f"Rules configuration not found at {RULES_PATH}")

    # Check if file has been modified
    current_modified = os.path.getmtime(RULES_PATH)
    if force_reload or _rules_cache is None or current_modified != _last_modified:
        try:
            with open(RULES_PATH, "r", encoding='utf-8') as f:
                _rules_cache = json.load(f)

            # Validate loaded rules
            is_valid, errors = validate_rules(_rules_cache)
            if not is_valid:
                raise ValueError(f"Invalid rules configuration: {'; '.join(errors)}")

            _last_modified = current_modified
            print(f"Rules loaded/reloaded from {RULES_PATH}")

        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in rules file: {e}")
        except Exception as e:
            raise ValueError(f"Error loading rules: {e}")

    return _rules_cache

def calculate_balance_eligibility(documents_features: List[Dict], rules: Dict) -> Tuple[bool, float, str, Dict]:
    """
    Calculate balance-based eligibility for BNPL
    Returns: (is_eligible, score_bonus, reason, balance_info)
    """
    if "balance_based_eligibility" not in rules or not rules["balance_based_eligibility"].get("enable_balance_approval", False):
        return False, 0, "Balance-based eligibility disabled", {}

    balance_config = rules["balance_based_eligibility"]
    thresholds = balance_config["min_balance_thresholds"]

    # Extract balance information from documents
    max_balance = 0
    balance_info = {"tier": "none", "max_bnpl": 0, "balance_found": 0}

    for doc in documents_features:
        # Check if smart parser was used
        if "primary_balance" in doc:
            doc_balance = doc.get("primary_balance", 0)
        elif "balance_info" in doc:
            doc_balance = doc.get("balance_info", {}).get("closing_balance", 0)
        else:
            doc_balance = 0

        max_balance = max(max_balance, doc_balance)

    balance_info["balance_found"] = max_balance

    # Determine tier based on balance
    if max_balance >= thresholds["platinum"]["balance"]:
        tier_info = thresholds["platinum"]
        tier_name = "platinum"
    elif max_balance >= thresholds["gold"]["balance"]:
        tier_info = thresholds["gold"]
        tier_name = "gold"
    elif max_balance >= thresholds["silver"]["balance"]:
        tier_info = thresholds["silver"]
        tier_name = "silver"
    elif max_balance >= thresholds["basic"]["balance"]:
        tier_info = thresholds["basic"]
        tier_name = "basic"
    else:
        return False, 0, f"Insufficient balance: ₹{max_balance:,.0f} (minimum: ₹{thresholds['basic']['balance']:,.0f})", balance_info

    balance_info.update({
        "tier": tier_name,
        "max_bnpl": tier_info["max_bnpl"],
        "score_bonus": tier_info["score_bonus"]
    })

    reason = f"✅ {tier_name.upper()} tier eligibility: ₹{max_balance:,.0f} balance → ₹{tier_info['max_bnpl']:,.0f} BNPL limit"

    return True, tier_info["score_bonus"], reason, balance_info

def calculate_income_score(income: float, rules: Dict) -> Tuple[float, str]:
    """Calculate score based on income ranges"""
    income_ranges = rules["income_range_scores"]

    if income < 25000:
        return income_ranges["below_25000"], "Income below minimum threshold"
    elif 25000 <= income < 50000:
        return income_ranges["25000_50000"], "Low-medium income range"
    elif 50000 <= income < 100000:
        return income_ranges["50000_100000"], "Medium income range"
    elif 100000 <= income < 200000:
        return income_ranges["100000_200000"], "High income range"
    else:
        return income_ranges["above_200000"], "Very high income range"

def calculate_payment_behavior_score(documents_features: List[Dict], rules: Dict) -> Tuple[float, List[str]]:
    """Calculate score based on payment behavior patterns"""
    payment_scores = rules["payment_behavior_scores"]
    total_score = 0
    reasons = []

    for doc in documents_features:
        # Use enhanced payment behavior from feature extraction
        payment_status = doc.get("payment_behavior", "unknown")
        days_late = doc.get("fields", {}).get("days_late", 0)
        has_penalties = doc.get("fields", {}).get("has_late_fees", False)

        if payment_status == "on_time":
            total_score += payment_scores["on_time_payment"]
            reasons.append(f"{doc.get('doc_type', 'Document')}: On-time payments")
        elif payment_status == "late":
            if days_late <= 15:
                total_score += payment_scores["late_1_15_days"]
                reasons.append(f"{doc.get('doc_type', 'Document')}: Late by {days_late} days")
            elif days_late <= 30:
                total_score += payment_scores["late_16_30_days"]
                reasons.append(f"{doc.get('doc_type', 'Document')}: Late by {days_late} days")
            else:
                total_score += payment_scores["late_30_plus_days"]
                reasons.append(f"{doc.get('doc_type', 'Document')}: Severely late ({days_late} days)")

        # Additional penalty for late fees
        if has_penalties:
            penalty_amount = doc.get("fields", {}).get("penalty_amount", 0)
            total_score -= 50  # Additional penalty for having late fees
            reasons.append(f"Late fee penalties detected: ${penalty_amount:.2f}")

    return total_score, reasons

def calculate_bill_risk_score(total_bill_amount: float, rules: Dict) -> Tuple[float, str, float]:
    """Calculate risk score based on bill amount"""
    bill_ranges = rules["bill_amount_eligibility"]

    for risk_level, config in bill_ranges.items():
        if config["min"] <= total_bill_amount <= config["max"]:
            return (
                config["score_modifier"],
                f"{risk_level.replace('_', ' ').title()} bill amount range",
                config["max_bnpl_percent"]
            )

    return -100, "Bill amount out of acceptable range", 0

def calculate_document_score(documents_features: List[Dict], rules: Dict) -> Tuple[float, List[str]]:
    """Calculate score based on document types provided"""
    doc_points = rules["document_type_points"]
    total_score = 0
    reasons = []

    for doc in documents_features:
        doc_type = doc.get("doc_type", "other")
        points = doc_points.get(doc_type, doc_points.get("other", 0))
        total_score += points
        reasons.append(f"{doc_type.replace('_', ' ').title()}: +{points} points")

    return total_score, reasons

def calculate_overdue_penalty(total_overdue: int, rules: Dict) -> Tuple[float, str]:
    """Calculate penalty based on total overdue count"""
    penalties = rules["overdue_penalties"]

    if total_overdue == 0:
        return penalties["0_overdue"], "No overdue payments - Excellent!"
    elif total_overdue == 1:
        return penalties["1_overdue"], "1 overdue payment - Acceptable"
    elif total_overdue == 2:
        return penalties["2_overdue"], "2 overdue payments - Caution"
    elif total_overdue == 3:
        return penalties["3_overdue"], "3 overdue payments - High risk"
    else:
        return penalties["4_plus_overdue"], f"{total_overdue} overdue payments - Very high risk"

def get_credit_category(score: float, rules: Dict) -> Tuple[str, float]:
    """Determine credit category and BNPL multiplier based on score"""
    thresholds = rules["final_score_thresholds"]

    for category, config in thresholds.items():
        if config["min"] <= score <= config["max"]:
            return config["label"], config["bnpl_multiplier"]

    return "Unknown", 0

def apply_rules_combined(documents_features: List[Dict], ml_score: float = None) -> Tuple[str, List[str], float, Dict]:
    """
    Apply comprehensive rules to calculate eligibility score.
    Returns: (status_str, reasons_list, numeric_rule_score, additional_info)

    NOTE: This function is for the OLD bank statement system.
    For the new alternative credit system, use the hybrid_scorer module instead.
    """
    rules = load_rules()

    # Check if using old bank statement system or new alternative credit
    if "eligibility_criteria" not in rules:
        # This is the new alternative credit system - should not use this function
        # Return neutral values - actual scoring happens in hybrid_scorer
        return "⚠️ Using alternative credit system", ["Using ML-first scoring"], 0, {
            "note": "This function is deprecated for alternative credit - use hybrid_scorer"
        }

    criteria = rules["eligibility_criteria"]
    weights = rules.get("scoring_weights", {"rule_based_weight": 0.8, "ml_model_weight": 0.2})

    score = 0
    reasons = []
    additional_info = {}

    # Calculate total income and bills
    total_income = sum(d.get("income", 0) for d in documents_features)
    total_bills = sum(d.get("total_amount", 0) for d in documents_features)
    total_overdue = sum(d.get("overdue_count", 0) for d in documents_features)

    # 0. Balance-Based Eligibility Check (Priority)
    balance_eligible, balance_bonus, balance_reason, balance_data = calculate_balance_eligibility(documents_features, rules)
    if balance_eligible:
        score += balance_bonus
        reasons.append(f"🏦 Balance-based eligibility: {balance_reason} (+{balance_bonus})")
        additional_info["balance_tier"] = balance_data.get("tier", "none")
        additional_info["balance_bnpl_limit"] = balance_data.get("max_bnpl", 0)

    # 1. Income Score
    income_score, income_reason = calculate_income_score(total_income, rules)
    score += income_score
    reasons.append(f"Income assessment: {income_reason} (+{income_score})")

    # 2. Document Type Score
    doc_score, doc_reasons = calculate_document_score(documents_features, rules)
    score += doc_score
    reasons.extend(doc_reasons)

    # 3. Payment Behavior Score
    payment_score, payment_reasons = calculate_payment_behavior_score(documents_features, rules)
    score += payment_score
    reasons.extend(payment_reasons)

    # 4. Bill Risk Score
    risk_score, risk_reason, bnpl_percent = calculate_bill_risk_score(total_bills, rules)
    score += risk_score
    reasons.append(f"Bill risk assessment: {risk_reason} ({risk_score:+d})")

    # 5. Overdue Penalty
    overdue_penalty, overdue_reason = calculate_overdue_penalty(total_overdue, rules)
    score += overdue_penalty
    reasons.append(f"Overdue status: {overdue_reason} ({overdue_penalty:+d})")

    # 6. Income to Debt Ratio Check
    if total_income > 0:
        income_to_debt_ratio = total_income / max(abs(total_bills), 1)
        if income_to_debt_ratio >= criteria["min_income_to_debt_ratio"]:
            score += 100
            reasons.append(f"Good income-to-debt ratio: {income_to_debt_ratio:.2f} (+100)")
        else:
            reasons.append(f"Poor income-to-debt ratio: {income_to_debt_ratio:.2f}")

    # 7. Date Validation and Recency Check (CRITICAL)
    date_rejection_reason = None
    total_date_adjustment = 0

    for doc in documents_features:
        date_validation = doc.get("fields", {}).get("date_validation", {})
        if date_validation:
            if not date_validation.get("is_valid", True):
                date_rejection_reason = date_validation.get("rejection_reason", "Document date validation failed")
                total_date_adjustment += date_validation.get("score_adjustment", -300)
                reasons.append(f"❌ Date Validation: {date_rejection_reason}")
            else:
                date_adjustment = date_validation.get("score_adjustment", 0)
                total_date_adjustment += date_adjustment
                if date_adjustment > 0:
                    reasons.append(f"📅 Recent Document Bonus: +{date_adjustment}")
                elif date_adjustment < 0:
                    reasons.append(f"⚠️ Document Age Penalty: {date_adjustment}")

                # Add warnings
                for warning in date_validation.get("warnings", []):
                    reasons.append(f"⚠️ {warning}")

    score += total_date_adjustment

    # Ensure score is within bounds
    score = max(0, min(score, criteria["max_credit_score"]))

    # Combine with ML score if available
    final_score = score
    if ml_score is not None:
        final_score = (score * weights["rule_based_weight"]) + (ml_score * weights["ml_model_weight"])
        reasons.append(f"Combined scoring: Rules({weights['rule_based_weight']*100:.0f}%) + ML({weights['ml_model_weight']*100:.0f}%)")

    # Determine eligibility (consider balance-based approval AND date validation)
    category, bnpl_multiplier = get_credit_category(final_score, rules)
    traditional_eligible = final_score >= criteria["min_credit_score"]

    # CRITICAL: Date validation can override everything
    if date_rejection_reason:
        is_eligible = False
        status = f"❌ Not Eligible - {date_rejection_reason}"
    else:
        # Final eligibility: traditional OR balance-based (only if dates are valid)
        is_eligible = traditional_eligible or balance_eligible

        if is_eligible:
            status = "✅ Eligible"
            if balance_eligible and not traditional_eligible:
                status += " (Balance-Based Approval)"
            elif balance_eligible and traditional_eligible:
                status += " (Traditional + Balance Qualified)"
        else:
            status = "❌ Not Eligible"

    # Calculate recommended BNPL amount (use balance-based limit if applicable)
    if balance_eligible and "balance_bnpl_limit" in additional_info:
        balance_bnpl_limit = additional_info["balance_bnpl_limit"]
        traditional_bnpl = total_income * bnpl_multiplier * (bnpl_percent / 100)
        max_bnpl_amount = max(balance_bnpl_limit, traditional_bnpl)
        additional_info["bnpl_source"] = "balance_optimized"
    else:
        max_bnpl_amount = total_income * bnpl_multiplier * (bnpl_percent / 100)
        additional_info["bnpl_source"] = "traditional"

    additional_info = {
        "credit_category": category,
        "recommended_bnpl_amount": round(max_bnpl_amount, 2),
        "income_to_debt_ratio": round(total_income / max(abs(total_bills), 1), 2) if total_income > 0 else 0,
        "total_income": total_income,
        "total_bills": total_bills,
        "total_overdue": total_overdue
    }

    return status, reasons, round(final_score, 2), additional_info

def validate_rules(rules_dict: Dict) -> Tuple[bool, List[str]]:
    """Validate rules configuration for alternative credit system"""
    errors = []

    # Check if rules_dict is actually a dictionary
    if not isinstance(rules_dict, dict):
        errors.append("Rules must be a dictionary")
        return False, errors

    # For alternative credit system - only validate what's actually used
    required_keys = ["alternative_credit_system", "payment_behavior_scores"]

    for key in required_keys:
        if key not in rules_dict:
            errors.append(f"Missing required section: {key}")
        elif not isinstance(rules_dict[key], dict):
            errors.append(f"Section '{key}' must be a dictionary")

    # Validate scoring weights sum to 1.0
    if "scoring_weights" in rules_dict and isinstance(rules_dict["scoring_weights"], dict):
        weights = rules_dict["scoring_weights"]
        ml_weight = weights.get("ml_model_weight", 0)
        rule_weight = weights.get("rule_based_weight", 0)

        # Type check weights
        if not isinstance(ml_weight, (int, float)) or not isinstance(rule_weight, (int, float)):
            errors.append("Scoring weights must be numeric")
        else:
            weights_sum = ml_weight + rule_weight
            if abs(weights_sum - 1.0) > 0.01:
                errors.append(f"Scoring weights must sum to 1.0, got {weights_sum}")

    # Validate balance_based_eligibility structure if it exists
    if "balance_based_eligibility" in rules_dict:
        balance_config = rules_dict["balance_based_eligibility"]
        if isinstance(balance_config, dict):
            if "min_balance_thresholds" in balance_config:
                thresholds = balance_config["min_balance_thresholds"]
                if not isinstance(thresholds, dict):
                    errors.append("min_balance_thresholds must be a dictionary")

    return len(errors) == 0, errors