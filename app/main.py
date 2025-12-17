# app/main.py
import time
start_time = time.time()
print("[STARTUP] Starting imports...")

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import List
from datetime import datetime
import io
try:
    import pdfplumber
except ImportError:
    pdfplumber = None
print(f"[STARTUP] Basic imports done: {time.time() - start_time:.2f}s")

from app.utils import extract_text_from_upload, detect_bill_category_smart, extract_bill_date_smart, extract_bill_amount_smart, validate_bill_dates, calculate_rule_score, calculate_ml_score, calculate_bnpl_amount, get_risk_category
from app.currency_detector import detect_currency_from_text, get_currency_symbol

print(f"[STARTUP] Utils imported: {time.time() - start_time:.2f}s")

# Use UNIFIED extractor - replaces intelligent_extractor, receipt_extractor, bill_receipt_matcher
from app.unified_extractor import extract_bill_data, extract_receipt_data, is_document_receipt, match_bills_with_receipts, analyze_verified_payments

print(f"[STARTUP] Receipt modules imported (with reload): {time.time() - start_time:.2f}s")

from app.rules import load_rules
print(f"[STARTUP] Rules imported: {time.time() - start_time:.2f}s")

print(f"[STARTUP] ML model check skipped: {time.time() - start_time:.2f}s")

from app.hybrid_scorer import HybridScorer
print(f"[STARTUP] All imports complete: {time.time() - start_time:.2f}s")

app = FastAPI(title="BNPL Eligibility AI Service", version="2.0")
print(f"[STARTUP] FastAPI app created: {time.time() - start_time:.2f}s")

# Configure CORS to allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",      # React default
        "http://localhost:5173",      # Vite default
        "http://localhost:4200",      # Angular default
        "http://localhost:8080",      # Vue default
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        # Add production URLs when deployed
    ],
    allow_credentials=True,
    allow_methods=["*"],              # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],              # Allow all headers
)
print(f"[STARTUP] CORS middleware configured")

# Mount static files for UI
import os
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    print(f"[STARTUP] Static files mounted from: {static_dir}")

# Startup event
@app.on_event("startup")
async def startup_event():
    print(f"[STARTUP] BNPL Alternative Credit Service ready!")
    print(f"[STARTUP] Total startup time: {time.time() - start_time:.2f}s")

# Home page - serve the UI
@app.get("/")
async def home():
    """Serve the web UI"""
    static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "BNPL Eligibility AI Service", "ui": "Not available", "api_docs": "/docs"}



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
        receipts_data = []  # NEW: Track receipts separately

        # Track which files are receipts to skip bill processing
        receipt_files = set()

        # Track detected currency (will be set from first bill/receipt)
        # Default to None to trigger detection from actual document content
        detected_currency_code = None
        currency_symbol = None

        for file in files:
            # NEW: Process PDF page-by-page for receipt detection
            filename = getattr(file, 'filename', 'unknown').lower()

            if filename.endswith('.pdf'):
                # Read PDF pages separately for receipt detection
                try:
                    file_bytes = file.file.read()
                    file.file.seek(0)  # Reset for later use

                    if pdfplumber:
                        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                            is_receipt_file = False
                            for page_num, page in enumerate(pdf.pages):
                                page_text = page.extract_text() or ""

                                # DEBUG: Show text preview
                                print(f"DEBUG: Page {page_num+1} text length: {len(page_text)}")

                                # Check if this page contains receipts (CONTENT-BASED)
                                if is_document_receipt(page_text):
                                    is_receipt_file = True

                                    # CRITICAL FIX: Split page by receipt delimiter (BILINGUAL - English + Arabic)
                                    # Try Arabic first, then English
                                    if "إيصال دفع" in page_text:
                                        receipt_sections = page_text.split("إيصال دفع")
                                        delimiter = "إيصال دفع"
                                    else:
                                        receipt_sections = page_text.split("Payment Receipt")
                                        delimiter = "Payment Receipt"
                                    print(f"DEBUG: Page {page_num+1} contains {len(receipt_sections)-1} receipt(s)")

                                    for idx, section in enumerate(receipt_sections):
                                        if idx == 0 and len(section.strip()) < 50:
                                            # Skip empty first section before first delimiter
                                            continue

                                        # Re-add the delimiter for proper extraction (use the detected delimiter)
                                        receipt_text = delimiter + section if idx > 0 else section

                                        if len(receipt_text.strip()) < 50:
                                            continue  # Skip too short sections

                                        print(f"DEBUG: Extracting receipt {idx} from page {page_num+1}...")
                                        receipt = extract_receipt_data(receipt_text)

                                        # DEBUG: Log extraction results
                                        print(f"DEBUG: Extracted - amount_paid={receipt.amount_paid}, original={receipt.original_amount}, confidence={receipt.confidence_score}")

                                        # LENIENT: Accept receipts with confidence >= 0.2 (lowered from 0.3)
                                        if receipt.confidence_score >= 0.2:
                                            receipts_data.append({
                                                "filename": file.filename,
                                                "page": page_num + 1,
                                                "payment_date": receipt.payment_date.strftime("%Y-%m-%d") if receipt.payment_date else None,
                                                "amount_paid": receipt.amount_paid,
                                                "original_amount": receipt.original_amount,
                                                "fine_amount": receipt.fine_amount,
                                                "vendor_name": receipt.vendor_name,
                                                "payment_method": receipt.payment_method,
                                                "confidence": receipt.confidence_score
                                            })
                                            print(f"DEBUG: Receipt saved - amount_paid={receipt.amount_paid}, fine_amount={receipt.fine_amount}")

                            # If entire file is receipts, mark it to skip bill processing
                            if is_receipt_file:
                                receipt_files.add(file.filename)
                                print(f"DEBUG: {file.filename} marked as receipt file, will skip bill processing")
                                continue
                except Exception as e:
                    print(f"ERROR processing PDF for receipts: {e}")

            # CRITICAL: Skip bill processing if this file was identified as a receipt
            if file.filename in receipt_files:
                print(f"DEBUG: Skipping bill processing for receipt file: {file.filename}")
                continue

            # Extract text content for bill processing
            content = extract_text_from_upload(file)

            # Detect currency from the document (only on first detection)
            if detected_currency_code is None:  # Only detect once
                currency_info = detect_currency_from_text(content)
                detected_currency_code = currency_info.get("currency_code")
                # Use the actual symbol found in the document if available
                detected_symbol = currency_info.get("best_symbol")

                # If currency detected, use it; otherwise keep as None for later fallback
                if detected_currency_code:
                    currency_symbol = get_currency_symbol(detected_currency_code, detected_symbol)
                    print(f"DEBUG: Detected currency: {detected_currency_code} ({currency_symbol}) - confidence: {currency_info.get('confidence', 0)}% - symbol from doc: {detected_symbol}")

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
            try:
                print(f"DEBUG: Content preview (first 200 chars): {repr(content[:200])}")
            except UnicodeEncodeError:
                print(f"DEBUG: Content preview contains non-ASCII characters (length: {len(content[:200])})")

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
            print(f"DEBUG: Processing {len(bill_sections)} bill sections from {file.filename}")
            for idx, bill_section in enumerate(bill_sections):
                print(f"DEBUG: Section {idx+1} length: {len(bill_section)} chars")
                if len(bill_section) < 50:  # Skip empty or too short sections
                    print(f"DEBUG: Skipping section {idx+1} - too short")
                    continue

                # Detect bill category using ML-enhanced detection
                detection = detect_bill_category_smart(bill_section, file.filename)
                category = detection["category"]
                print(f"DEBUG: Detected category: {category} (confidence: {detection.get('confidence', 'N/A')})")
                try:
                    print(f"DEBUG: Section {idx+1} text preview: {bill_section[:100]}")
                except UnicodeEncodeError:
                    print(f"DEBUG: Section {idx+1} contains non-ASCII characters")

                # Check if category is unknown
                if category == "unknown":
                    print(f"DEBUG: Skipping unknown category for section {idx+1}")
                    continue  # Skip this section, might be header/footer

                # Check if category is enabled
                enabled_cats = list(alt_config.get("enabled_bill_categories", {}).keys())
                print(f"DEBUG: Enabled categories: {enabled_cats}")
                if category not in alt_config.get("enabled_bill_categories", {}):
                    print(f"DEBUG: Category {category} not enabled in config - SKIPPING")
                    continue
                else:
                    print(f"DEBUG: Category {category} is enabled - PROCEEDING")

                # Extract bill data using ML-enhanced extractors
                bill_date = extract_bill_date_smart(bill_section)
                bill_amount = extract_bill_amount_smart(bill_section)
                print(f"DEBUG: Extracted date: {bill_date}, amount: {bill_amount}")

                # Extract due date using unified extractor for comprehensive date extraction
                bill_result = extract_bill_data(bill_section, file.filename)
                due_date = bill_result.get("due_date")  # Extract due date
                print(f"DEBUG: Extracted due date: {due_date}")

                # Extract payment status from the bill
                from app.utils import extract_payment_status
                payment_status = extract_payment_status(bill_section)
                print(f"DEBUG: Payment status: {payment_status}")

                # Only add if we found valid data
                if bill_date and bill_amount:
                    print(f"DEBUG: Valid bill found! Adding to processed bills")
                    bill_data = {
                        "filename": file.filename,
                        "category": category,
                        "date": bill_date,
                        "due_date": due_date,  # Add due_date to bill data
                        "amount": bill_amount,
                        "payment_status": payment_status,
                        "content": bill_section[:300]  # Store first 300 chars for debugging
                    }

                    processed_bills.append(bill_data)

                    # Group by category
                    if category not in categorized_bills:
                        categorized_bills[category] = []
                    categorized_bills[category].append(bill_data)

        # Fallback to INR if no currency detected from any document
        if detected_currency_code is None:
            detected_currency_code = "INR"
            currency_symbol = "₹"
            print(f"DEBUG: No currency detected, using default: {detected_currency_code} ({currency_symbol})")

        # Check if we found any valid bills
        print(f"DEBUG: Total processed bills: {len(processed_bills)}")
        print(f"DEBUG: Categories found: {list(categorized_bills.keys())}")

        # DEBUG: Show dates found for each bill
        print(f"DEBUG: Bill dates extracted:")
        for i, bill in enumerate(processed_bills):
            print(f"  Bill {i+1}: date={bill.get('date')}, amount={bill.get('amount')}, category={bill.get('category')}")

        if not processed_bills:
            return {
                "error": "No valid bills found",
                "suggestion": "Please ensure your files contain recognizable bill content with dates and amounts",
                "debug_info": {
                    "files_processed": len(files),
                    "receipts_detected": len(receipts_data),
                    "extraction_failed": "Could not extract date and/or amount from any bill document"
                }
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

        # Sort bills by date (oldest first) - ensures chronological order regardless of upload order
        bills = sorted(bills, key=lambda b: b.get('date') or b.get('bill_date'))
        print(f"DEBUG: Bills sorted chronologically by date")

        # Validate date requirements
        date_validation = validate_bill_dates(bills, bill_category, alt_config)
        if not date_validation["valid"]:
            return {
                "error": "Date validation failed",
                "reason": date_validation["reason"],
                "requirements": alt_config["enabled_bill_categories"][bill_category]["date_requirements"]
            }

        # ============================================================================
        # CRITICAL: Process receipts BEFORE calculating scores
        # This updates bill payment_status with actual receipt data
        # ============================================================================
        matched_pairs = []
        payment_behavior = {}

        if not receipts_data or len(receipts_data) == 0:
            # BILLS ONLY - Cannot verify actual payment behavior
            print("WARNING: No receipts provided - cannot verify payment behavior")

            # Build bill details with consistent format
            bill_receipt_details = []
            for bill_index, bill in enumerate(bills, 1):
                # Format due date range if available
                due_date_display = None
                if bill.get("due_date"):
                    try:
                        due_date_obj = bill["due_date"]
                        if due_date_obj == bill["date"]:
                            due_date_display = due_date_obj.strftime("%d %b %Y")
                        else:
                            due_date_display = f"{bill['date'].strftime('%d %b %Y')} to {due_date_obj.strftime('%d %b %Y')}"
                    except:
                        due_date_display = "Not available"

                # Create bill identifier with month (e.g., "Bill 1 (Oct 2024)")
                bill_month = bill["date"].strftime("%b %Y")
                bill_identifier = f"Bill {bill_index} ({bill_month})"

                bill_detail = {
                    "bill_id": bill_identifier,
                    "bill_date": bill["date"].strftime("%d %b %Y"),
                    "due_date": due_date_display if due_date_display else "Not specified",
                    "bill_amount": f"{currency_symbol}{bill['amount']:.2f}",
                    "bill_type": bill["category"].replace("_", " ").title(),
                    "receipt": "No receipt provided"
                }
                bill_receipt_details.append(bill_detail)

            return {
                "status": "INCOMPLETE_EVALUATION",
                "message": "Receipts Required for Full Eligibility Assessment",
                "details": {
                    "bills_received": len(bills),
                    "receipts_received": 0,
                    "issue": "Bills alone do not prove payment behavior",
                    "explanation": [
                        "Bills only show amounts due and due dates",
                        "They do NOT prove that payments were actually made",
                        "They do NOT show WHEN payments were made (on-time vs late)",
                        "Payment receipts are required to verify actual payment history"
                    ],
                    "required_action": "Please upload payment receipts along with bills",
                    "what_to_upload": [
                        "Payment receipts/acknowledgements for each bill",
                        "Receipts must show: payment date, amount paid, bill reference",
                        "Accepted formats: PDF, images (JPG, PNG)"
                    ]
                },
                "bill_summary": {
                    "bills_processed": len(bills),
                    "bill_category": bill_category,
                    "date_range": f"{min(b['date'] for b in bills).strftime('%Y-%m-%d')} to {max(b['date'] for b in bills).strftime('%Y-%m-%d')}",
                    "total_amount": sum(b['amount'] for b in bills),
                    "average_amount": sum(b['amount'] for b in bills) / len(bills)
                },
                "Payment History Details": bill_receipt_details,
                "note": "Once receipts are provided, we can calculate your credit score and determine eligibility",
                "api_version": "2.0"
            }

        # Receipts provided - proceed with matching
        print(f"DEBUG: Found {len(receipts_data)} receipts - matching with {len(bills)} bills")

        # DEBUG: Show first bill and receipt structure
        if bills and receipts_data:
            print(f"DEBUG: First bill structure: {list(bills[0].keys())}")
            print(f"DEBUG: First bill values: date={bills[0].get('date')}, amount={bills[0].get('amount')}")
            print(f"DEBUG: First receipt structure: {list(receipts_data[0].keys())}")
            print(f"DEBUG: First receipt values: payment_date={receipts_data[0].get('payment_date')}, amount_paid={receipts_data[0].get('amount_paid')}")

        try:
            matched_pairs, _, _ = match_bills_with_receipts(
                bills,
                receipts_data,
                rules_config
            )
            print(f"DEBUG: Matched {len(matched_pairs)} pairs")

            # DEBUG: Check what payment_timing values are in matched_pairs
            print(f"DEBUG: Payment timings from matched_pairs: {[p.get('payment_timing') for p in matched_pairs]}")

            payment_behavior = analyze_verified_payments(matched_pairs)

            # DEBUG: Check what analyze_verified_payments returned
            print(f"DEBUG: analyze_verified_payments returned: on_time={payment_behavior.get('on_time_payments')}, late={payment_behavior.get('late_payments')}")

            payment_behavior["total_bills"] = len(bills)

            # *** CRITICAL FIX: Update payment_status BEFORE calculating scores ***
            # This ensures rule_score calculation uses actual receipt-verified payment timing
            for pair in matched_pairs:
                bill = pair["bill"]
                payment_timing = pair.get("payment_timing", "on_time")
                # Update the payment_status in the bills list
                for b in bills:
                    if b["date"] == bill["date"] and b["amount"] == bill["amount"]:
                        b["payment_status"] = payment_timing
                        print(f"DEBUG: Updated bill {b['date']} payment_status to {payment_timing}")
                        break

        except Exception as e:
            print(f"WARNING: Receipt matching failed: {e} - continuing without receipts")
            # Don't fail - just continue without receipt bonuses

        # ============================================================================
        # NOW calculate scores with updated payment_status from receipts
        # ============================================================================
        try:
            print(f"DEBUG: About to call calculate_rule_score with {len(bills)} bills")
            print(f"DEBUG: Bill payment statuses: {[b.get('payment_status') for b in bills]}")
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

            # Build bill-receipt details with consistent format (for rejection response)
            bill_receipt_details = []
            for bill_index, bill in enumerate(bills, 1):
                # Find matching receipt for this bill
                matched_receipt = None
                payment_timing = "Not verified"

                for pair in matched_pairs:
                    if pair["bill"]["date"] == bill["date"] and pair["bill"]["amount"] == bill["amount"]:
                        matched_receipt = pair["receipt"]
                        payment_timing = pair.get("payment_timing", "on_time").replace("_", " ").title()
                        break

                # Format due date range if available
                due_date_display = None
                if bill.get("due_date"):
                    try:
                        due_date_obj = bill["due_date"]
                        if due_date_obj == bill["date"]:
                            due_date_display = due_date_obj.strftime("%d %b %Y")
                        else:
                            due_date_display = f"{bill['date'].strftime('%d %b %Y')} to {due_date_obj.strftime('%d %b %Y')}"
                    except:
                        due_date_display = "Not available"

                # Create bill identifier with month (e.g., "Bill 1 (Oct 2024)")
                bill_month = bill["date"].strftime("%b %Y")
                bill_identifier = f"Bill {bill_index} ({bill_month})"

                bill_detail = {
                    "bill_id": bill_identifier,
                    "bill_date": bill["date"].strftime("%d %b %Y"),
                    "due_date": due_date_display if due_date_display else "Not specified",
                    "bill_amount": f"{currency_symbol}{bill['amount']:.2f}",
                    "bill_type": bill["category"].replace("_", " ").title()
                }

                if matched_receipt:
                    # Calculate actual fine amount - prioritize extracted fine_amount
                    fine_amount = 0
                    if matched_receipt.get('fine_amount'):
                        fine_amount = matched_receipt['fine_amount']
                    elif matched_receipt.get('amount_paid') and matched_receipt.get('original_amount'):
                        fine_amount = matched_receipt['amount_paid'] - matched_receipt['original_amount']

                    bill_detail["receipt"] = {
                        "paid_date": matched_receipt["payment_date"],
                        "amount_paid": f"{currency_symbol}{matched_receipt['amount_paid']:.2f}" if matched_receipt['amount_paid'] else "N/A",
                        "payment_method": matched_receipt.get("payment_method", "N/A").upper(),
                        "payment_timing": payment_timing,
                        "fine": f"{currency_symbol}{fine_amount:.2f}" if fine_amount > 0 else "No fine"
                    }
                else:
                    bill_detail["receipt"] = "No receipt provided"

                bill_receipt_details.append(bill_detail)

            # Count late payments for explanation
            late_count = payment_behavior.get("late_payments", 0)
            on_time_count = payment_behavior.get("on_time_payments", 0)

            # HARD REJECTION for excessive late payments
            return {
                "RESULT": "✗ NOT APPROVED - Excessive late payments detected",
                "Eligibility Status": "NOT APPROVED ✗",
                "Approved Loan Amount": f"{currency_symbol}0.00",
                "Eligibility Reason": rule_result.get("rejection_reason", "Too many late payments"),

                "Your Credit Score": f"0 out of 700",
                "Score Rating": "Rejected",
                "Score Explanation": f"✗ {late_count} late payments detected | ✓ {on_time_count} on-time payments | Rejection: Excessive late payment penalty",

                "Bills Analyzed": f"{len(bills)} bills from {min([b['date'] for b in bills]).strftime('%b %Y')} to {max([b['date'] for b in bills]).strftime('%b %Y')}",
                "Receipts Provided": f"{len(receipts_data)} receipts ({len(matched_pairs)} matched to bills)" if receipts_data else "No receipts uploaded",

                "Payment History Details": bill_receipt_details,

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

        # Calculate base hybrid score
        base_score = (rule_score * rule_weight) + (ml_score * ml_weight)
        base_score = max(300, min(int(base_score), 700))  # Cap between 300-700

        # NEW: Apply receipt verification bonuses if receipts provided
        receipt_bonuses = {}
        if payment_behavior and len(matched_pairs) > 0:
            print(f"DEBUG: Applying receipt verification bonuses")
            try:
                scorer = HybridScorer(rules_config)
                features = ml_result.get("features_used", {})

                # Use receipt-verified scoring
                receipt_result = scorer.calculate_receipt_verified_score(
                    ml_score=ml_score,
                    rules_score=rule_score,
                    payment_behavior=payment_behavior,
                    features=features,
                    reasons=[],  # Empty reasons list for alternative credit
                    method="balanced"
                )
                final_score = receipt_result["final_score"]
                receipt_bonuses = receipt_result.get("scoring_breakdown", {}).get("receipt_bonuses", {})
                print(f"DEBUG: Score with receipts: {final_score} (base: {base_score})")
            except Exception as e:
                print(f"WARNING: Receipt bonus calculation failed: {e} - using base score")
                final_score = base_score
        else:
            final_score = base_score
            print(f"DEBUG: No receipts - using base score: {final_score}")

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
            from app.utils import save_interaction_for_learning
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

        # Build user-friendly bill-receipt pairs
        bill_receipt_details = []
        for bill_index, bill in enumerate(bills, 1):
            # Find matching receipt for this bill
            matched_receipt = None
            payment_timing = "Not verified"

            for pair in matched_pairs:
                if pair["bill"]["date"] == bill["date"] and pair["bill"]["amount"] == bill["amount"]:
                    matched_receipt = pair["receipt"]
                    payment_timing = pair.get("payment_timing", "on_time").replace("_", " ").title()
                    break

            # Format due date range if available
            due_date_display = None
            if bill.get("due_date"):
                try:
                    due_date_obj = bill["due_date"]
                    # If due_date is same as bill_date, show as single date, otherwise show range
                    if due_date_obj == bill["date"]:
                        due_date_display = due_date_obj.strftime("%d %b %Y")
                    else:
                        # Show as range: "bill_date to due_date"
                        due_date_display = f"{bill['date'].strftime('%d %b %Y')} to {due_date_obj.strftime('%d %b %Y')}"
                except:
                    due_date_display = "Not available"

            # Create bill identifier with month (e.g., "Bill 1 (Oct 2024)")
            bill_month = bill["date"].strftime("%b %Y")
            bill_identifier = f"Bill {bill_index} ({bill_month})"

            bill_detail = {
                "bill_id": bill_identifier,
                "bill_date": bill["date"].strftime("%d %b %Y"),
                "due_date": due_date_display if due_date_display else "Not specified",
                "bill_amount": f"{currency_symbol}{bill['amount']:.2f}",
                "bill_type": bill["category"].replace("_", " ").title()
            }

            if matched_receipt:
                # Calculate actual fine amount - prioritize extracted fine_amount
                fine_amount = 0
                if matched_receipt.get('fine_amount'):
                    fine_amount = matched_receipt['fine_amount']
                elif matched_receipt.get('amount_paid') and matched_receipt.get('original_amount'):
                    fine_amount = matched_receipt['amount_paid'] - matched_receipt['original_amount']

                bill_detail["receipt"] = {
                    "paid_date": matched_receipt["payment_date"],  # Changed from "payment_date" to "paid_date"
                    "amount_paid": f"{currency_symbol}{matched_receipt['amount_paid']:.2f}" if matched_receipt['amount_paid'] else "N/A",
                    "payment_method": matched_receipt.get("payment_method", "N/A").upper(),
                    "payment_timing": payment_timing,
                    "fine": f"{currency_symbol}{fine_amount:.2f}" if fine_amount > 0 else "No fine"
                }
            else:
                bill_detail["receipt"] = "No receipt provided"

            bill_receipt_details.append(bill_detail)

        # Calculate score explanation
        on_time = payment_behavior.get("on_time_payments", len(bills))
        late = payment_behavior.get("late_payments", 0)
        early = payment_behavior.get("early_payments", 0)

        score_explanation = []
        if receipts_data:
            if on_time > 0:
                score_explanation.append(f"✓ {on_time} on-time payments verified")
            if early > 0:
                score_explanation.append(f"✓ {early} early payments (bonus applied)")
            if late > 0:
                score_explanation.append(f"✗ {late} late payments (penalty applied)")
            if receipt_bonuses:
                score_explanation.append(f"✓ Receipt verification bonus: +{receipt_bonuses.get('total_bonus', 0)} points")
        else:
            score_explanation.append("Payment behavior assumed from bill history")
            score_explanation.append("Upload receipts for verified score and bonus points")

        # Build readable summary message
        summary_msg = f"✓ APPROVED - Eligible for {currency_symbol}{bnpl_result['bnpl_amount']:.2f}" if eligible else "✗ NOT APPROVED - Does not meet minimum criteria"

        return {
            "RESULT": summary_msg,

            "Eligibility Status": "APPROVED ✓" if eligible else "NOT APPROVED ✗",
            "Approved Loan Amount": f"{currency_symbol}{bnpl_result['bnpl_amount']:.2f}",
            "Eligibility Reason": eligibility_reason,

            "Your Credit Score": f"{final_score} out of 700",
            "Score Rating": get_risk_category(final_score, alt_config),
            "Score Explanation": " | ".join(score_explanation),

            "Bills Analyzed": f"{len(bills)} bills from {min(dates).strftime('%b %Y')} to {max(dates).strftime('%b %Y')}" if dates else f"{len(bills)} bills",
            "Receipts Provided": f"{len(receipts_data)} receipts ({len(matched_pairs)} matched to bills)" if receipts_data else "No receipts uploaded",

            "Payment History Details": bill_receipt_details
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
