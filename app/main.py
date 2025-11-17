
# app/main.py
from fastapi import FastAPI, UploadFile, File
from typing import List
from datetime import datetime
from app.utils import process_files, calculate_aggregate_metrics, extract_text_from_upload, detect_bill_category_smart, extract_bill_date_smart, extract_bill_amount_smart, validate_bill_dates, calculate_rule_score, calculate_ml_score, calculate_bnpl_amount, get_risk_category
from app.rules import apply_rules_combined, load_rules
from app.ml_model import predict_credit_score, adaptive_train_model, check_retrain_needed, get_last_training_date
from app.hybrid_scorer import HybridScorer

app = FastAPI(title="BNPL Eligibility AI Service", version="2.0")


@app.post("/bank_statement_check/")
async def bank_statement_check(files: List[UploadFile] = File(...)):
    """
    BANK STATEMENT ENDPOINT: Traditional bank statement analysis
    Accepts bank statements for traditional credit assessment
    Score range: 300-850
    """
    print("*** BANK STATEMENT CHECK CALLED! ***")
    print(f"Files received: {[f.filename for f in files]}")
    try:
        # Process bank statement files
        processed_data = process_files(files)

        if not processed_data:
            return {
                "error": "No valid bank statements found",
                "suggestion": "Please ensure your files contain bank statement data"
            }

        # Calculate traditional bank statement metrics
        metrics = calculate_aggregate_metrics(processed_data)

        # Rules + ML Integration: Apply balance-based bonus from rules
        rules_config = load_rules()
        balance_rules = rules_config.get("balance_based_eligibility", {})
        primary_balance = metrics.get("primary_balance", 0)
        balance_bonus = 0

        if balance_rules.get("enable_balance_approval", False) and primary_balance > 0:
            thresholds = balance_rules.get("min_balance_thresholds", {})
            for tier_name, tier_data in sorted(thresholds.items(), key=lambda x: x[1]["balance"], reverse=True):
                if primary_balance >= tier_data["balance"]:
                    balance_bonus = tier_data.get("score_bonus", 0)
                    break

        # Use traditional ML scoring for bank statements
        ml_score, features = predict_credit_score(metrics)

        # Rules + ML: Traditional credit score (300-850) + rules-based balance bonus
        final_score = max(300, min(int(ml_score) + balance_bonus, 850))

        # Traditional eligibility threshold
        eligible = final_score >= 650

        return {
            "eligibility_status": "ELIGIBLE" if eligible else "NOT ELIGIBLE",
            "eligibility_details": {
                "status": eligible,
                "reason": f"Score {final_score} {'meets' if eligible else 'below'} minimum requirement",
                "minimum_required_score": 650,
                "your_score": final_score
            },
            "credit_score": {
                "final_score": final_score,
                "score_range": "300-850",
                "risk_category": "Excellent" if final_score >= 750 else "Good" if final_score >= 700 else "Fair" if final_score >= 650 else "Poor",
                "features_used": features
            },
            "bank_analysis": metrics,
            "metadata": {
                "processing_time": "calculated",
                "confidence": 0.9,
                "api_version": "2.0",
                "analysis_type": "bank_statement"
            }
        }

    except Exception as e:
        return {
            "error": "Bank statement processing failed",
            "details": str(e),
            "suggestion": "Check if files contain valid bank statement data"
        }




@app.post("/alternative_credit_check/")
async def alternative_credit_check(files: List[UploadFile] = File(...)):
    """
    ALTERNATIVE CREDIT ENDPOINT: BNPL Eligibility Check with Bill Analysis
    Accepts ONLY bills for alternative credit assessment (NO bank statements)
    Score range: 300-700

    STRICT RULE: Max 1 late payment allowed, 2+ late payments = REJECTED
    """
    print("*** MAIN ELIGIBILITY CHECK CALLED! ***")
    print(f"Files received: {[f.filename for f in files]}")
    try:
        # Load configuration
        rules_config = load_rules()
        alt_config = rules_config.get("alternative_credit_system", {})

        if not alt_config.get("enabled", False):
            return {"error": "Alternative credit system is disabled"}

        # Process uploaded files
        categorized_bills = {}
        processed_bills = []

        for file in files:
            # Extract text content
            content = extract_text_from_upload(file)

            # Check if it's a bank statement (not allowed)
            # Enhanced bank statement detection
            bank_indicators = ["account number", "transaction", "debit", "credit", "balance", "statement", "ifsc", "branch"]
            indicator_count = sum(1 for indicator in bank_indicators if indicator in content.lower())
            if indicator_count >= 3:
                return {
                    "error": "Bank statements not allowed",
                    "message": "This endpoint is for bills only. Use /bank_statement_check/ for bank statements"
                }

            # DYNAMIC multi-page PDF splitting logic
            bill_sections = []

            print(f"DEBUG: Content length: {len(content)}")
            print(f"DEBUG: Content preview (first 200 chars): {repr(content[:200])}")

            # Method 1: Split by repeating patterns that indicate new bills
            bill_indicators = [
                "Sample Utility / Service Bill",
                "Electricity Bill",
                "Mobile Bill",
                "Water Bill",
                "Gas Bill",
                "Bill Number:",
                "Invoice Number:",
                "Statement Number:"
            ]

            # Find the most frequent bill indicator
            best_splitter = None
            max_occurrences = 0

            for indicator in bill_indicators:
                count = content.count(indicator)
                print(f"DEBUG: '{indicator}' appears {count} times")
                if count > max_occurrences and count > 1:
                    max_occurrences = count
                    best_splitter = indicator

            print(f"DEBUG: Best splitter: '{best_splitter}' with {max_occurrences} occurrences")

            if best_splitter and max_occurrences > 1:
                # Split by the most common bill indicator
                print(f"DEBUG: Splitting by '{best_splitter}' - found {max_occurrences} occurrences")
                sections = content.split(best_splitter)
                print(f"DEBUG: Split into {len(sections)} sections")
                for i, section in enumerate(sections):
                    if section.strip() and len(section) > 50:
                        # Add the splitter back except for first empty section
                        if i == 0 and len(section.strip()) < 100:
                            print(f"DEBUG: Skipping section {i} (too short): {len(section.strip())} chars")
                            continue  # Skip header/empty first section
                        bill_sections.append(best_splitter + section)
                        print(f"DEBUG: Added section {i}: {len(section)} chars")
                print(f"DEBUG: Final bill_sections count: {len(bill_sections)}")

            # Method 2: If no clear splitter, check for multiple dates
            elif content.count("Bill Date:") > 1 or content.count("Date:") > 2:
                # Multiple bills likely present - try to split by date patterns
                import re
                # Find potential bill boundaries by looking for date + amount patterns
                date_pattern = r'(?:Bill Date:|Date:)\s*(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})'
                dates = list(re.finditer(date_pattern, content))

                if len(dates) > 1:
                    # Split content at each date occurrence
                    for i in range(len(dates)):
                        start = dates[i].start() if i == 0 else dates[i].start()
                        end = dates[i+1].start() if i+1 < len(dates) else len(content)

                        section = content[start:end].strip()
                        if len(section) > 100:  # Reasonable bill size
                            bill_sections.append(section)
                else:
                    bill_sections = [content]
            else:
                # Single bill
                bill_sections = [content]

            # Process each bill section
            for bill_section in bill_sections:
                if len(bill_section) < 50:  # Skip empty or too short sections
                    continue

                # Detect bill category using ML-enhanced detection
                detection = detect_bill_category_smart(bill_section, file.filename)
                category = detection["category"]

                # Check if category is unknown
                if category == "unknown":
                    continue  # Skip this section, might be header/footer

                # Check if category is enabled
                if category not in alt_config.get("enabled_bill_categories", {}):
                    continue

                # Extract bill data using ML-enhanced extractors
                bill_date = extract_bill_date_smart(bill_section)
                bill_amount = extract_bill_amount_smart(bill_section)

                # Extract payment status from the bill
                from utils import extract_payment_status
                payment_status = extract_payment_status(bill_section)

                # Only add if we found valid data
                if bill_date and bill_amount:
                    bill_data = {
                        "filename": file.filename,
                        "category": category,
                        "date": bill_date,
                        "amount": bill_amount,
                        "payment_status": payment_status,
                        "content": bill_section[:300]  # Store first 300 chars for debugging
                    }

                    processed_bills.append(bill_data)

                    # Group by category
                    if category not in categorized_bills:
                        categorized_bills[category] = []
                    categorized_bills[category].append(bill_data)

        # Check if we found any valid bills
        if not processed_bills:
            return {
                "error": "No valid bills found",
                "suggestion": "Please ensure your files contain recognizable bill content with dates and amounts"
            }

        # Validate same category only
        if len(categorized_bills) > 1:
            return {
                "error": "Mixed bill types detected",
                "found_categories": list(categorized_bills.keys()),
                "message": "Please upload same type of bills only"
            }

        # Get the single category
        bill_category = list(categorized_bills.keys())[0]
        bills = categorized_bills[bill_category]

        # Validate date requirements
        date_validation = validate_bill_dates(bills, bill_category, alt_config)
        if not date_validation["valid"]:
            return {
                "error": "Date validation failed",
                "reason": date_validation["reason"],
                "requirements": alt_config["enabled_bill_categories"][bill_category]["date_requirements"]
            }

        # Calculate scores with error handling
        try:
            print(f"DEBUG: About to call calculate_rule_score with {len(bills)} bills")
            rule_result = calculate_rule_score(bills, bill_category, alt_config)
            print(f"DEBUG: Rule result: {rule_result}")
        except Exception as e:
            print(f"ERROR in calculate_rule_score: {e}")
            rule_result = {"rule_score": 0, "eligible": False, "error": str(e)}

        try:
            ml_result = calculate_ml_score(bills)
            print(f"DEBUG: ML result: {ml_result}")
        except Exception as e:
            print(f"ERROR in calculate_ml_score: {e}")
            ml_result = {"ml_score": 0, "error": str(e)}

        # *** CRITICAL: Check rule-based rejection first (late payments) ***
        print(f"DEBUG Rule result: {rule_result}")

        if not rule_result.get("eligible", False):  # SECURITY FIX: Default to False (reject if uncertain)
            print("*** USER REJECTED FOR TOO MANY LATE PAYMENTS ***")
            # HARD REJECTION for excessive late payments
            return {
                "eligibility_status": "NOT ELIGIBLE",
                "eligibility_details": {
                    "status": False,
                    "reason": rule_result.get("rejection_reason", "Failed rule validation"),
                    "minimum_required_score": 300,
                    "your_score": 0
                },
                "credit_score": {
                    "final_score": 0,
                    "score_range": "300-700",
                    "risk_category": "Rejected",
                    "score_breakdown": {
                        "rule_based_score": {
                            "value": rule_result["rule_score"],
                            "weight": "80%",
                            "contribution": 0,
                            "details": rule_result.get("score_breakdown", {})
                        },
                        "ml_based_score": {
                            "value": ml_result["ml_score"],
                            "weight": "20%",
                            "contribution": 0,
                            "features": ml_result.get("features_used", {})
                        },
                        "final_calculation": f"REJECTED: {rule_result.get('rejection_reason', 'Rule violation')}"
                    }
                },
                "bnpl_decision": {
                    "eligible": False,
                    "approved_amount": 0,
                    "calculation_method": "REJECTED",
                    "based_on": f"{len(bills)} months of {bill_category.replace('_', ' ')} bills",
                    "avg_bill": 0,
                    "score_range_used": "REJECTED"
                },
                "rejection_reason": rule_result.get("rejection_reason", "Too many late payments"),
                "metadata": {
                    "processing_time": "calculated",
                    "confidence": 1.0,
                    "api_version": "2.0",
                    "user_type": "strict_late_payment_check"
                }
            }

        # Hybrid scoring: Rule + ML - ONLY if rules passed (weights from config)
        rule_score = rule_result["rule_score"]
        ml_score = ml_result["ml_score"]

        # Get scoring weights from configuration
        rule_weight = alt_config.get("scoring_formula", {}).get("rule_weight", 0.6)
        ml_weight = alt_config.get("scoring_formula", {}).get("ml_weight", 0.4)

        final_score = (rule_score * rule_weight) + (ml_score * ml_weight)
        final_score = max(300, min(int(final_score), 700))  # Cap between 300-700

        # Calculate BNPL amount
        bnpl_result = calculate_bnpl_amount(bills, final_score, bill_category, alt_config)

        # Determine eligibility - rules already passed, check score
        eligible = final_score >= 300

        # Prepare detailed response
        bills_analyzed = []
        for i, bill in enumerate(bills):
            bills_analyzed.append({
                "bill_number": i + 1,
                "filename": bill["filename"],
                "detected_type": bill["category"],
                "bill_date": bill["date"].strftime("%Y-%m-%d") if bill["date"] else None,
                "amount": bill["amount"],
                "payment_status": bill["payment_status"]
            })

        # Calculate statistics
        amounts = [b["amount"] for b in bills if b["amount"]]
        dates = [b["date"] for b in bills if b["date"]]

        # Determine eligibility reason
        if eligible:
            eligibility_reason = f"Score {final_score} meets minimum requirement"
        else:
            eligibility_reason = f"Score {final_score} below minimum 350"

        # REAL-TIME LEARNING: Save alternative credit interaction for learning
        try:
            from utils import save_interaction_for_learning
            alt_learning_data = {
                "category": bill_category,
                "ml_score": ml_score,
                "rules_score": rule_score,
                "final_score": final_score,
                "is_eligible": eligible,
                "bills_count": len(bills),
                "payment_consistency": len([b for b in bills if b.get("payment_status") == "on_time"]) / len(bills),
                "avg_amount": sum(amounts) / len(amounts) if amounts else 0,
                "timestamp": datetime.now().isoformat(),
                "scoring_type": "alternative_credit"
            }
            save_interaction_for_learning(alt_learning_data)
        except:
            pass

        return {
            "eligibility_status": "ELIGIBLE" if eligible else "NOT ELIGIBLE",
            "eligibility_details": {
                "status": eligible,
                "reason": eligibility_reason,
                "minimum_required_score": 300,
                "your_score": final_score
            },

            "credit_score": {
                "final_score": final_score,
                "score_range": "300-700",
                "risk_category": get_risk_category(final_score, alt_config),

                "score_breakdown": {
                    "rule_based_score": {
                        "value": rule_score,
                        "weight": f"{int(rule_weight * 100)}%",
                        "contribution": round(rule_score * rule_weight, 2),
                        "details": rule_result.get("details", {})
                    },
                    "ml_based_score": {
                        "value": ml_score,
                        "weight": f"{int(ml_weight * 100)}%",
                        "contribution": round(ml_score * ml_weight, 2),
                        "features": ml_result.get("features_used", {})
                    },
                    "final_calculation": f"({rule_score} × 0.6) + ({ml_score} × 0.4) = {final_score}"
                }
            },

            "bnpl_decision": {
                "eligible": eligible,
                "approved_amount": bnpl_result["bnpl_amount"] if eligible else 0,
                "calculation_method": bnpl_result.get("method", "N/A"),
                "based_on": f"{len(bills)} months of {bill_category.replace('_', ' ')} bills",
                "avg_bill": bnpl_result.get("avg_bill", 0),
                "score_range_used": bnpl_result.get("score_range", "")
            },

            "bill_summary": {
                "bill_category": bill_category,
                "bills_processed": len(bills),
                "months_covered": len(dates),
                "date_range": f"{min(dates).strftime('%Y-%m-%d')} to {max(dates).strftime('%Y-%m-%d')}" if dates else None,
                "most_recent_bill_age": f"{date_validation['days_old']} days",
                "total_amount": sum(amounts),
                "average_amount": round(sum(amounts) / len(amounts), 2) if amounts else 0,
                "amount_range": f"₹{min(amounts):.0f} to ₹{max(amounts):.0f}" if amounts else None
            },

            "bills_analyzed": bills_analyzed,

            "metadata": {
                "processing_time": "calculated",
                "confidence": 0.85,
                "api_version": "2.0",
                "learning_status": "data_saved_for_improvement",
                "user_type": "alternative_credit"
            }
        }

    except Exception as e:
        return {
            "error": "Processing failed",
            "details": str(e),
            "suggestion": "Check if files contain recognizable bill content with dates and amounts"
        }


# Health endpoint removed - only /check_eligibility/ available






if __name__ == "__main__":
    import uvicorn
    print("Starting BNPL Eligibility AI Service...")
    print("Access the API at: http://localhost:8000")
    print("Interactive docs at: http://localhost:8000/docs")
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
