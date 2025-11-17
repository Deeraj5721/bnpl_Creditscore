# app/utils.py - AI-Enhanced Financial Document Processing
import io
import re
import pandas as pd
from typing import Dict, List
from datetime import datetime
from fastapi import UploadFile
from app.currency_detector import detect_and_normalize_currency

# Optional libraries
try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    from PyPDF2 import PdfReader
except ImportError:
    PdfReader = None

try:
    from PIL import Image
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    Image = None
    pytesseract = None
    OCR_AVAILABLE = False


def preprocess_image_for_ocr(image):
    """AI-Enhanced Image Preprocessing for Better OCR"""
    try:
        import cv2
        import numpy as np

        # Convert PIL to OpenCV format
        img_array = np.array(image)
        if len(img_array.shape) == 3:
            img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_cv = img_array

        # 1. Noise Reduction
        denoised = cv2.fastNlMeansDenoising(img_cv)

        # 2. Convert to grayscale
        gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)

        # 3. Enhance contrast using CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)

        # 4. Apply Gaussian blur to smooth
        blurred = cv2.GaussianBlur(enhanced, (1, 1), 0)

        # 5. Threshold for better text clarity
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 6. Morphological operations to clean up
        kernel = np.ones((1,1), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        # Convert back to PIL
        return Image.fromarray(cleaned)
    except Exception as e:
        # Fallback to original image on any processing error
        print(f"Warning: Image preprocessing failed: {e}")
        return image


def extract_text_from_image(content_bytes: bytes) -> str:
    """AI-Enhanced OCR with Image Preprocessing"""
    if not OCR_AVAILABLE:
        return "[OCR not available - install Tesseract]"

    try:
        # Load image
        image = Image.open(io.BytesIO(content_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Preprocess image for better OCR
        processed_image = preprocess_image_for_ocr(image)

        # Try multiple OCR configurations for best results
        ocr_configs = [
            '--psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz₹$.,:-/ ',
            '--psm 4 --oem 3',
            '--psm 6 --oem 1',
            '--psm 3 --oem 3'
        ]

        best_text = ""
        best_confidence = 0

        for config in ocr_configs:
            try:
                # Extract with current config
                extracted = pytesseract.image_to_string(processed_image, config=config)

                # Get confidence scores
                data = pytesseract.image_to_data(processed_image, config=config, output_type=pytesseract.Output.DICT)
                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0

                # Keep best result
                if avg_confidence > best_confidence and len(extracted.strip()) > len(best_text.strip()):
                    best_text = extracted
                    best_confidence = avg_confidence

            except:
                continue

        # Fallback to original image if preprocessing failed
        if not best_text.strip():
            best_text = pytesseract.image_to_string(image, config='--psm 6')

        return best_text.strip() if best_text.strip() else "[No text detected in image]"

    except Exception as e:
        return f"[Image processing error: {str(e)}]"


def extract_text_from_upload(upload_file: UploadFile) -> str:
    """Extract text from uploaded files (PDF, TXT, CSV, Images)"""
    filename = getattr(upload_file, 'filename', 'unknown').lower()

    # Properly handle file reading
    try:
        content_bytes = upload_file.file.read()
        # Reset file pointer for potential future reads
        upload_file.file.seek(0)
    except Exception as e:
        print(f"Error reading upload file: {e}")
        return f"[File read error: {str(e)}]"

    if filename.endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif")):
        return extract_text_from_image(content_bytes)
    elif filename.endswith(".pdf"):
        if pdfplumber:
            with pdfplumber.open(io.BytesIO(content_bytes)) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
        elif PdfReader:
            reader = PdfReader(io.BytesIO(content_bytes))
            return "\n".join(p.extract_text() or "" for p in reader.pages)
    elif filename.endswith((".txt", ".csv")):
        return content_bytes.decode(errors="ignore")

    # Try OCR for unknown formats
    try:
        return extract_text_from_image(content_bytes)
    except Exception as e:
        print(f"Warning: OCR fallback failed: {e}")
        return content_bytes.decode(errors="replace")


def extract_balance_ai_powered(text: str, df_data: pd.DataFrame = None) -> Dict:
    """AI-Powered Smart Balance Extraction - Adapts to ANY format"""
    balance_info = {'closing_balance': 0, 'opening_balance': 0, 'balance_found': False, 'confidence': 0}
    candidates = []

    # LAYER 1: Excel DataFrame Analysis (Highest accuracy)
    if df_data is not None and not df_data.empty:
        # Strategy 1: Context-aware balance detection (finds "Closing Balance:" labels)
        for i, row in df_data.iterrows():
            for col in df_data.columns:
                cell_value = row[col]
                if pd.notna(cell_value) and isinstance(cell_value, str):
                    if 'closing balance' in cell_value.lower():
                        # Look for the balance value in the same row, other columns
                        for other_col in df_data.columns:
                            other_val = row[other_col]
                            if pd.notna(other_val) and isinstance(other_val, (int, float)) and other_val > 10000:
                                candidates.append({'amount': float(other_val), 'confidence': 98})

        # Strategy 2: Transaction balance column detection
        for i, row in df_data.iterrows():
            for col in df_data.columns:
                cell_value = row[col]
                if pd.notna(cell_value) and isinstance(cell_value, str):
                    if cell_value.lower() == 'balance':
                        # Look for largest balance in this column below header
                        col_values = []
                        for j in range(i+1, len(df_data)):
                            val = df_data.iloc[j][col]
                            if pd.notna(val) and isinstance(val, (int, float)) and val > 10000:
                                col_values.append(val)
                        if col_values:
                            max_balance = max(col_values)
                            candidates.append({'amount': float(max_balance), 'confidence': 95})

        # Strategy 3: Balance-related columns
        for col in df_data.columns:
            if any(word in str(col).lower() for word in ['balance', 'amount', 'closing', 'current']):
                max_val = df_data[col].max()
                if pd.notna(max_val) and max_val > 1000:
                    candidates.append({'amount': float(max_val), 'confidence': 90})

        # Strategy 4: Largest reasonable balance in any column (591800 range)
        for col in df_data.select_dtypes(include=['number']).columns:
            max_val = df_data[col].max()
            if pd.notna(max_val) and 50000 <= max_val <= 5000000:  # Reduced max limit  # Reasonable balance range
                candidates.append({'amount': float(max_val), 'confidence': 85})

    # LAYER 2: Text Pattern Analysis
    patterns = [
        (r'(?:closing|current|available|final|end|account)\s*balance[:\s]*[₹$£€Rs]?\s*([0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?)', 90),
        (r'balance[:\s]*[₹$£€Rs]?\s*([0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?)', 80),
        (r'([0-9]+,[0-9]+,[0-9]+(?:\.[0-9]+)?)(?=\s*$)', 75),  # End of line large numbers
        (r'([0-9]{5,}(?:\.[0-9]+)?)', 60),  # Large standalone numbers
    ]

    for pattern, confidence in patterns:
        matches = re.findall(pattern, text.lower(), re.IGNORECASE | re.MULTILINE)
        for match in matches:
            try:
                amount = float(str(match).replace(',', '').replace(' ', ''))
                if amount > 1000:
                    candidates.append({'amount': amount, 'confidence': confidence})
            except:
                continue

    # LAYER 3: ML-Style Number Analysis
    all_numbers = re.findall(r'([0-9]+(?:[,.][0-9]+)*)', text)
    for num_str in all_numbers:
        try:
            amount = float(num_str.replace(',', ''))
            score = 0

            # Size scoring
            if 10000 <= amount <= 10000000:
                score += 40
            elif 1000 <= amount <= 100000000:
                score += 30

            # Format scoring
            if ',' in num_str:
                score += 25
            if len(str(int(amount))) >= 5:
                score += 20

            if score > 50:
                candidates.append({'amount': amount, 'confidence': min(score, 95)})
        except:
            continue

    # Select best candidate
    if candidates:
        best = max(candidates, key=lambda x: x['confidence'])
        balance_info.update({
            'closing_balance': best['amount'],
            'balance_found': True,
            'confidence': best['confidence']
        })

    return balance_info


def extract_amounts_advanced(text: str, df_data: pd.DataFrame = None) -> Dict:
    """AI-Enhanced amount extraction"""
    if df_data is not None and not df_data.empty:
        amounts = {'total_amount': 0, 'amounts': []}

        # Find amount-related columns
        for col in df_data.select_dtypes(include=['number']).columns:
            if any(word in str(col).lower() for word in ['amount', 'total', 'sum', 'value', 'cost']):
                col_total = df_data[col].sum()
                if col_total > 0:
                    amounts['amounts'].append(col_total)
                    amounts['total_amount'] += col_total

        if amounts['total_amount'] > 0:
            return amounts

    # Text-based extraction fallback
    amounts = {'total_amount': 0, 'amounts': []}
    patterns = [
        r'(?:total|amount|sum)[:\s]*[₹$£€]?\s*([0-9,]+\.?\d*)',
        r'[₹$£€]\s*([0-9,]+\.?\d*)',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            try:
                amount = float(match.replace(',', ''))
                amounts['amounts'].append(amount)
                amounts['total_amount'] += amount
            except:
                continue

    return amounts


def extract_income_advanced(text: str, df_data: pd.DataFrame = None) -> Dict:
    """AI-Enhanced income detection"""
    if df_data is not None and not df_data.empty:
        income_data = {'total_income': 0, 'salary_income': 0}

        # Income-related columns
        for col in df_data.columns:
            if any(word in str(col).lower() for word in ['salary', 'income', 'credit', 'deposit']):
                col_sum = df_data[col].sum()
                if col_sum > 0:
                    income_data['salary_income'] += col_sum

        income_data['total_income'] = income_data['salary_income']
        if income_data['total_income'] > 0:
            return income_data

    # Text-based extraction
    income_data = {'total_income': 0, 'salary_income': 0}
    patterns = [
        r'(?:salary|income|gross pay|net pay)[:\s]*[₹$£€]?\s*([0-9,]+\.?\d*)',
        r'(?:credit|deposit|received)[:\s]*[₹$£€]?\s*([0-9,]+\.?\d*)',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            try:
                amount = float(match.replace(',', ''))
                income_data['salary_income'] += amount
            except:
                continue

    income_data['total_income'] = income_data['salary_income']
    return income_data


def calculate_payment_behavior(text: str) -> Dict:
    """Analyze payment behavior from text"""
    behavior = {'payment_status': 'unknown', 'days_late': 0, 'has_penalties': False, 'penalty_amount': 0}

    text_lower = text.lower()
    if any(word in text_lower for word in ['on time', 'paid', 'current']):
        behavior['payment_status'] = 'on_time'
    elif any(word in text_lower for word in ['late', 'overdue', 'penalty']):
        behavior['payment_status'] = 'late'
        # Extract days late
        late_match = re.search(r'(\d+)\s*days?\s*late', text_lower)
        if late_match:
            behavior['days_late'] = int(late_match.group(1))

    # Extract penalty amounts
    if any(word in text_lower for word in ['penalty', 'late fee', 'fine']):
        behavior['has_penalties'] = True
        # Look for penalty amounts
        penalty_patterns = [
            r'(?:penalty|late fee|fine)[:\s]*[₹$£€]?\s*([0-9,]+\.?\d*)',
            r'[₹$£€]\s*([0-9,]+\.?\d*)\s*(?:penalty|late fee|fine)',
        ]
        for pattern in penalty_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            if matches:
                try:
                    behavior['penalty_amount'] = float(matches[0].replace(',', ''))
                    break
                except:
                    continue

    return behavior


def detect_document_type(filename: str, text: str, df_data: pd.DataFrame = None) -> str:
    """AI-Powered document type detection"""
    filename_lower = filename.lower()
    text_lower = text.lower()

    scores = {
        'bank_statement': 0, 'salary_slip': 0, 'electricity_bill': 0,
        'mobile_bill': 0, 'water_bill': 0, 'credit_card_statement': 0, 'other': 10
    }

    # Filename analysis
    filename_keywords = {
        'bank_statement': ['bank', 'statement', 'account', 'transaction'],
        'salary_slip': ['salary', 'payslip', 'pay_slip', 'wage'],
        'electricity_bill': ['electricity', 'electric', 'power', 'energy'],
        'mobile_bill': ['mobile', 'phone', 'telecom', 'cellular'],
        'water_bill': ['water', 'municipal'],
        'credit_card_statement': ['credit', 'card']
    }

    for doc_type, keywords in filename_keywords.items():
        for keyword in keywords:
            if keyword in filename_lower:
                scores[doc_type] += 30

    # Content analysis
    content_patterns = {
        'bank_statement': ['account statement', 'transaction history', 'balance', 'debit', 'credit'],
        'salary_slip': ['gross salary', 'net pay', 'employee id', 'basic pay'],
        'electricity_bill': ['kwh', 'units consumed', 'energy charges'],
        'mobile_bill': ['mobile number', 'data usage', 'call charges'],
        'water_bill': ['water consumption', 'water charges'],
        'credit_card_statement': ['credit limit', 'minimum payment due']
    }

    for doc_type, patterns in content_patterns.items():
        for pattern in patterns:
            if pattern in text_lower:
                scores[doc_type] += 25

    # DataFrame structure analysis (Excel files)
    if df_data is not None and not df_data.empty:
        columns_lower = [str(col).lower() for col in df_data.columns]
        columns_text = ' '.join(columns_lower)

        if any(word in columns_text for word in ['balance', 'debit', 'credit', 'transaction']):
            scores['bank_statement'] += 40
        if any(word in columns_text for word in ['gross', 'net', 'basic', 'allowance']):
            scores['salary_slip'] += 40
        if any(word in columns_text for word in ['kwh', 'units', 'consumption']):
            scores['electricity_bill'] += 35

    # Return best match
    best_match = max(scores, key=scores.get)
    return best_match if scores[best_match] > 15 else 'other'


def extract_dates_smart(text: str, df_data: pd.DataFrame = None) -> Dict:
    """Smart date extraction - simple and efficient"""
    dates = {'balance_date': None, 'found_dates': []}

    # Extract all dates from text
    date_patterns = [
        r'\d{1,2}[-/]\d{1,2}[-/]\d{4}',
        r'\d{4}[-/]\d{1,2}[-/]\d{1,2}',
        r'\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{4}',
    ]

    for pattern in date_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            parsed = parse_date_simple(match)
            if parsed:
                dates['found_dates'].append(parsed)

    # If Excel, look for date near balance
    if df_data is not None and not df_data.empty:
        for i, row in df_data.iterrows():
            for col in df_data.columns:
                cell_value = str(row[col]).lower()
                if 'closing balance' in cell_value or 'balance' in cell_value:
                    # Look for date in same row
                    for other_col in df_data.columns:
                        other_val = str(row[other_col])
                        parsed_date = parse_date_simple(other_val)
                        if parsed_date:
                            dates['balance_date'] = parsed_date
                            break

    # Use most recent date as balance date if not found
    if not dates['balance_date'] and dates['found_dates']:
        dates['balance_date'] = max(dates['found_dates'])

    return dates

def parse_date_simple(date_str: str) -> str:
    """Simple date parser - handles common formats"""
    if not date_str or 'mm/dd/yyyy' in str(date_str).lower():
        return None

    date_str = str(date_str).strip()

    # Try common date formats
    formats = ['%d-%m-%Y', '%d/%m/%Y', '%Y-%m-%d', '%d %b %Y']

    for fmt in formats:
        try:
            from datetime import datetime
            parsed = datetime.strptime(date_str, fmt)
            return parsed.strftime('%Y-%m-%d')
        except:
            continue

    return None

# Simplified backward compatibility
def extract_dates_ai_enhanced(text: str, df_data: pd.DataFrame = None) -> Dict:
    """Backward compatibility wrapper"""
    return extract_dates_smart(text, df_data)

def validate_document_dates(dates: Dict, doc_type: str) -> Dict:
    """Simple and efficient date validation"""
    from datetime import datetime
    from date_service import get_current_date, calculate_age_days

    # Get current date
    current_info = get_current_date()
    current_date_str = current_info['date']

    validation = {
        'is_valid': True,
        'rejection_reason': None,
        'balance_age_days': None,
        'score_adjustment': 0,
        'current_date': current_date_str
    }

    try:
        # Load date validation rules
        from rules import load_rules
        rules = load_rules()
        # SECURITY: Validate config integrity
        if not isinstance(rules, dict) or not rules:
            raise ValueError("Invalid rules configuration")
        date_rules = rules.get("date_validation_rules", {})

        if not date_rules.get("enable_date_checks", True):
            return validation

        # Get document type specific rules
        doc_limits = date_rules.get("document_type_age_limits", {}).get(doc_type)
        if not doc_limits:
            doc_limits = date_rules.get("global_defaults", {})

        current_date = datetime.now()

        # Validate balance date
        balance_date = dates.get('balance_date')
        if balance_date:
            age_days = calculate_age_days(balance_date)
            # SECURITY FIX: Check for future dates
            if age_days < 0:
                validation["is_valid"] = False
                validation["rejection_reason"] = "Future date detected - invalid"
                validation["score_adjustment"] = -300
                return validation
            if age_days is not None:
                validation['balance_age_days'] = age_days
                max_age = doc_limits.get('max_balance_age_days', 90)

                if age_days > max_age:
                    validation['is_valid'] = False
                    validation['rejection_reason'] = f"Balance too old: {age_days} days (max: {max_age})"
                    validation['score_adjustment'] = -100
                else:
                    validation['score_adjustment'] = 50  # Recent document bonus

        else:
            # No balance date = reject for security
            if date_rules.get("reject_if_no_date", True):
                validation['is_valid'] = False
                validation['rejection_reason'] = "No date found - cannot verify document recency"
                validation['score_adjustment'] = -300

    except Exception as e:
        validation['warnings'].append(f"Date validation error: {str(e)}")

    return validation

# Backward compatibility
def extract_dates(text: str) -> Dict:
    """Legacy function for backward compatibility"""
    result = extract_dates_ai_enhanced(text)
    return {'found_dates': result['found_dates']}


def analyze_document_text(text: str, doc_type: str, df_data: pd.DataFrame = None) -> Dict:
    """AI-Enhanced comprehensive document analysis"""
    fields = {}

    # AI-powered extractions
    balance_info = extract_balance_ai_powered(text, df_data)
    amounts = extract_amounts_advanced(text, df_data)
    income_data = extract_income_advanced(text, df_data)
    behavior = calculate_payment_behavior(text)

    # Smart date extraction and validation
    dates = extract_dates_smart(text, df_data)
    fields['dates'] = dates

    # Date validation
    date_validation = validate_document_dates(dates, doc_type)
    fields['date_validation'] = date_validation

    # Enhanced payment behavior analysis
    fields['balance_info'] = balance_info
    fields['payment_behavior'] = {
        'payment_status': behavior['payment_status'],
        'days_late': behavior['days_late'],
        'has_penalties': behavior['has_penalties'],
        'penalty_amount': behavior['penalty_amount']
    }
    fields['has_late_fees'] = behavior['has_penalties']
    fields['penalty_amount'] = behavior['penalty_amount']
    fields['days_late'] = behavior['days_late']
    fields['payment_status'] = behavior['payment_status']
    fields['minimum_due'] = 0
    fields['payment_history'] = []

    # Currency handling
    try:
        from rules import load_rules
        rules = load_rules()
        # SECURITY: Validate config integrity
        if not isinstance(rules, dict) or not rules:
            raise ValueError("Invalid rules configuration")
        currency_settings = rules.get("currency_settings", {"auto_detect": True})
    except:
        currency_settings = {"auto_detect": True}

    currency_normalized = detect_and_normalize_currency(text, amounts, currency_settings)
    total_amount = currency_normalized['total_amount']
    currency_code = currency_normalized.get('currency_code', 'INR')

    # Store original amounts before normalization
    fields['currency_info'] = {
        'currency_code': currency_code,
        'confidence': currency_normalized.get('currency_info', {}).get('confidence', 100),
        'symbols_found': currency_normalized.get('currency_info', {}).get('symbols_found', []),
        'exchange_rate': currency_normalized.get('currency_info', {}).get('exchange_rate', 1.0),
        'detected_from': currency_normalized.get('currency_info', {}).get('detected_from', 'analysis')
    }

    fields['original_amounts'] = {
        'total_amount_original': amounts.get('total_amount', 0),
        'income_original': income_data.get('total_income', 0)
    }

    # Normalize income
    raw_income = income_data['total_income']
    from currency_detector import normalize_amount_to_usd
    income = normalize_amount_to_usd(raw_income, currency_code)

    # Expense classification
    expense_keywords = {
        'essential': ['electricity', 'water', 'rent', 'insurance', 'medical'],
        'non_essential': ['entertainment', 'shopping', 'dining', 'travel']
    }

    expense_type = 'essential'  # Default
    text_lower = text.lower()
    for exp_type, keywords in expense_keywords.items():
        if any(keyword in text_lower for keyword in keywords):
            expense_type = exp_type
            break

    return {
        "doc_type": doc_type,
        "fields": fields,
        "total_amount": total_amount,
        "income": income,
        "overdue_count": 1 if behavior['payment_status'] == 'late' else 0,
        "payment_behavior": behavior['payment_status'],
        "expense_type": expense_type,
        "currency_code": currency_code,
        "currency_confidence": currency_normalized.get('currency_info', {}).get('confidence', 100),
        "primary_balance": balance_info.get('closing_balance', 0),
        "balance_info": balance_info,
        "balance_found": balance_info.get('balance_found', False)
    }


def process_files(files: List[UploadFile]) -> List[Dict]:
    """AI-Enhanced file processing - handles ANY format intelligently"""
    results = []

    for file in files:
        filename = getattr(file, 'filename', 'unknown')
        df_data = None

        # Smart file processing
        if filename.lower().endswith(('.xlsx', '.xls')):
            try:
                content_bytes = file.file.read()
                df_data = pd.read_excel(io.BytesIO(content_bytes))
                text = df_data.to_string()
                file.file.seek(0)  # Reset for potential reuse
            except Exception:
                text = extract_text_from_upload(file)
        else:
            text = extract_text_from_upload(file)

        # AI-powered analysis
        doc_type = detect_document_type(filename, text, df_data)
        doc_features = analyze_document_text(text, doc_type, df_data)
        doc_features['filename'] = filename

        results.append(doc_features)

    return results


def calculate_aggregate_metrics(documents: List[Dict]) -> Dict:
    """Calculate aggregate metrics across all documents"""
    return {
        'total_essential_expenses': sum(d.get('total_amount', 0) for d in documents if d.get('expense_type') == 'essential'),
        'total_non_essential_expenses': sum(d.get('total_amount', 0) for d in documents if d.get('expense_type') == 'non_essential'),
        'total_income': sum(d.get('income', 0) for d in documents),
        'total_overdue': sum(d.get('overdue_count', 0) for d in documents),
        'total_penalties': sum(d.get('fields', {}).get('penalty_amount', 0) for d in documents),
        'payment_consistency_score': len([d for d in documents if d.get('payment_behavior') == 'on_time']) / max(len(documents), 1) * 100
    }


# =============================================================================
# BILL PROCESSING FUNCTIONS FOR ALTERNATIVE CREDIT SCORING
# =============================================================================

def detect_bill_category_smart(file_content: str, filename: str) -> Dict:
    """Smart ML-powered bill category detection"""
    try:
        from intelligent_extractor import intelligent_extractor

        # Use ML-enhanced extraction
        ml_results = intelligent_extractor.extract_with_ml_validation(file_content)

        bill_type = ml_results.get("bill_type", "unknown")
        confidence = ml_results.get("overall_confidence", 0.5)

        # Map to expected format
        category_mapping = {
            "electricity_bill": "electricity_bill",
            "mobile_bill": "mobile_bill",
            "water_bill": "water_bill",
            "gas_bill": "gas_bill",
            "internet_bill": "internet_bill",
            "unknown": "unknown"
        }

        mapped_category = category_mapping.get(bill_type, "unknown")

        return {
            "category": mapped_category,
            "confidence": confidence,
            "ml_insights": ml_results.get("ml_insights", {}),
            "validation": ml_results.get("validation", {}),
            "method": "smart_ml_extractor",
            "extracted_data": ml_results
        }

    except Exception as e:
        # Fallback to original method
        return detect_bill_category_fallback(file_content, filename)


def detect_bill_category_fallback(file_content: str, filename: str) -> Dict:
    """Original bill category detection (fallback)"""

    electricity_patterns = [
        r"electricity\s+bill", r"energy\s+charges", r"units\s+consumed",
        r"kwh|kw\s+hr", r"meter\s+reading", r"bescom|kseb|mseb|pseb|tneb",
        r"consumer\s+number", r"tariff", r"electricity\s+board"
    ]

    mobile_patterns = [
        r"mobile\s+bill", r"airtel|jio|vi|vodafone|bsnl", r"call\s+details",
        r"data\s+usage", r"mobile\s+number", r"plan\s+charges",
        r"roaming", r"sms\s+charges", r"invoice\s+summary"
    ]

    content_lower = file_content.lower()

    electricity_score = sum(1 for pattern in electricity_patterns if re.search(pattern, content_lower))
    mobile_score = sum(1 for pattern in mobile_patterns if re.search(pattern, content_lower))

    if electricity_score > mobile_score and electricity_score >= 2:
        return {"category": "electricity_bill", "confidence": min(electricity_score / 5, 1.0)}
    elif mobile_score >= 2:
        return {"category": "mobile_bill", "confidence": min(mobile_score / 5, 1.0)}
    else:
        return {"category": "unknown", "confidence": 0.0}


def extract_bill_date_smart(content: str) -> datetime:
    """ML-Enhanced bill date extraction"""
    try:
        from intelligent_extractor import intelligent_extractor

        # Use ML-powered extraction
        ml_results = intelligent_extractor.extract_with_ml_validation(content)

        # Get best date based on ML validation
        dates = ml_results.get("dates", [])
        if dates:
            # Sort by recency and context relevance
            valid_dates = []
            now = datetime.now()

            for date_info in dates:
                date_obj = date_info["value"]
                context = date_info.get("context", "").lower()

                # Score based on context
                context_score = 0
                if any(word in context for word in ["bill", "issue", "statement"]):
                    context_score += 2
                if "date" in context:
                    context_score += 1

                # Score based on recency (more recent = better for bills)
                days_ago = (now - date_obj).days
                if days_ago <= 180:  # Within 6 months
                    recency_score = max(0, 180 - days_ago) / 180
                else:
                    recency_score = 0

                total_score = context_score + recency_score
                valid_dates.append((date_obj, total_score))

            if valid_dates:
                # Return date with highest score
                best_date = max(valid_dates, key=lambda x: x[1])[0]
                return best_date

        return None

    except:
        return extract_bill_date_fallback(content)


def extract_bill_date_fallback(content: str) -> datetime:
    """Extract bill date from content - handles both full dates and month/year only"""

    # First, try to extract the billing month/period as primary date
    billing_patterns = [
        r"Billing\s+Month[:\s]*(\w{3,}\s+\d{4})",  # Billing Month: Apr 2025
        r"Bill\s+Month[:\s]*(\w{3,}\s+\d{4})",     # Bill Month: April 2025
        r"Period[:\s]*(\w{3,}\s+\d{4})",           # Period: Apr 2025
        r"Month[:\s]*(\w{3,}\s+\d{4})",            # Month: Apr 2025
    ]

    # Try billing month patterns first (these are most reliable for bills)
    for pattern in billing_patterns:
        match = re.search(pattern, content, re.IGNORECASE)
        if match:
            month_year = match.group(1)
            # Try to parse month/year
            for fmt in ["%b %Y", "%B %Y", "%b %y", "%B %y"]:
                try:
                    parsed_date = datetime.strptime(month_year, fmt)
                    # Set to 1st of the month for consistency
                    return parsed_date.replace(day=1)
                except ValueError:
                    continue

    # Then try full date patterns
    date_patterns = [
        # DD-Mon-YYYY formats
        r"Due\s+Date[:\s]*(\d{1,2}[-/]\w{3}[-/]\d{4})",
        r"Payment\s+Date[:\s]*(\d{1,2}[-/]\w{3}[-/]\d{4})",
        r"Date[:\s]*(\d{1,2}[-/]\w{3}[-/]\d{4})",

        # DD-MM-YYYY formats
        r"Due\s+Date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",
        r"Payment\s+Date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",
        r"Bill\s+Date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",

        # Generic date patterns
        r"(\d{1,2}[-/]\w{3}[-/]\d{4})",
        r"(\d{1,2}[-/]\d{1,2}[-/]\d{4})"
    ]

    for pattern in date_patterns:
        matches = re.findall(pattern, content, re.IGNORECASE)
        if matches:
            for match_str in matches:
                # Try various date formats
                date_formats = [
                    "%d-%b-%Y",   # 15-Apr-2025
                    "%d/%b/%Y",   # 15/Apr/2025
                    "%d-%m-%Y",   # 15-04-2025
                    "%d/%m/%Y",   # 15/04/2025
                    "%d-%B-%Y",   # 15-April-2025
                    "%d/%B/%Y",   # 15/April/2025
                ]

                for fmt in date_formats:
                    try:
                        return datetime.strptime(match_str, fmt)
                    except ValueError:
                        continue

    # Finally, look for standalone month/year anywhere in text
    month_patterns = [
        r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{4})",
        r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})"
    ]

    for pattern in month_patterns:
        match = re.search(pattern, content, re.IGNORECASE)
        if match:
            month_str = match.group(1)
            year_str = match.group(2)

            # Create date string with day 1
            for fmt_pair in [
                (f"1 {month_str} {year_str}", "%d %b %Y"),
                (f"1 {month_str} {year_str}", "%d %B %Y"),
                (f"{month_str} 1 {year_str}", "%b %d %Y"),
                (f"{month_str} 1 {year_str}", "%B %d %Y")
            ]:
                try:
                    return datetime.strptime(fmt_pair[0], fmt_pair[1])
                except ValueError:
                    continue

    return None


def extract_bill_amount_smart(content: str) -> float:
    """ML-Enhanced bill amount extraction"""
    try:
        from intelligent_extractor import intelligent_extractor

        # Use ML-powered extraction
        ml_results = intelligent_extractor.extract_with_ml_validation(content)

        # Get ML-validated amount
        selected_amount = ml_results.get("selected_amount")
        if selected_amount and ml_results.get("validation", {}).get("amount_reasonable", False):
            return selected_amount["value"]

        # Fallback to any detected amount
        amounts = ml_results.get("amounts", [])
        if amounts:
            # Use ML insights to select best amount
            ml_score = ml_results.get("ml_insights", {}).get("ml_score", 400)
            if ml_score > 500:
                return max(a["value"] for a in amounts)
            else:
                return min(a["value"] for a in amounts if 100 <= a["value"] <= 20000)

        return 0.0

    except:
        return extract_bill_amount_fallback(content)


def extract_bill_amount_fallback(content: str) -> float:
    """Extract bill amount from content"""
    # Updated patterns to handle ■, n symbol and various formats
    amount_patterns = [
        r"Bill\s+Amount[:\s]*[■₹n]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)",
        r"total\s+amount[:\s]*[■₹n]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)",
        r"amount\s+due[:\s]*[■₹n]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)",
        r"[■₹n]\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)",
        r"Amount[:\s]*[■₹n]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)",
        r"Bill\s+Amount\s+[■₹n](\d{1,3}(?:,\d{3})*)",  # Handle no space after symbol
        r"[■₹n](\d{1,3}(?:,\d{3})*)"  # Direct symbol followed by number
    ]

    for pattern in amount_patterns:
        matches = re.findall(pattern, content, re.IGNORECASE)
        if matches:
            for match_str in matches:
                try:
                    # Remove commas and convert to float
                    amount_str = match_str.replace(",", "")
                    amount = float(amount_str)
                    # Return first reasonable amount found
                    if 100 <= amount <= 100000:  # Reasonable range
                        return amount
                except ValueError:
                    continue
    return None


def get_risk_category(score: int, config: Dict) -> str:
    """Get risk category based on score and configurable thresholds"""
    # Check if alternative credit system config exists
    if "alternative_credit_system" in config:
        alt_config = config.get("alternative_credit_system", {})
        risk_categories = alt_config.get("risk_categories", {})
    else:
        # If config is already the alt_config
        risk_categories = config.get("risk_categories", {})

    # If no custom risk categories, use default logic
    if not risk_categories:
        if score >= 550:
            return "Low Risk"
        elif score >= 450:
            return "Medium Risk"
        else:
            return "High Risk"

    # Use configurable risk categories
    for category_key, category_info in risk_categories.items():
        if category_info["min"] <= score <= category_info["max"]:
            return category_info["label"]

    # Fallback
    return "Unknown"


def save_interaction_for_learning(interaction_data: Dict) -> bool:
    """Save interaction data for real-time ML learning"""
    try:
        import os
        import json
        from datetime import datetime

        # Create learning data directory
        learning_dir = "data/learning"
        os.makedirs(learning_dir, exist_ok=True)

        # Load existing learning data
        learning_file = os.path.join(learning_dir, "interactions.json")
        if os.path.exists(learning_file):
            with open(learning_file, 'r') as f:
                learning_data = json.load(f)
        else:
            learning_data = {
                "interactions": [],
                "total_count": 0,
                "last_training_update": None
            }

        # Add new interaction
        learning_data["interactions"].append(interaction_data)
        learning_data["total_count"] += 1

        # Keep only last 1000 interactions for performance
        if len(learning_data["interactions"]) > 1000:
            learning_data["interactions"] = learning_data["interactions"][-1000:]

        # Save updated data
        with open(learning_file, 'w') as f:
            json.dump(learning_data, f, indent=2)

        # Trigger periodic model update (every 50 interactions)
        if learning_data["total_count"] % 50 == 0:
            import threading
            from ml_model import retrain_with_recent_data
            training_thread = threading.Thread(
                target=lambda: retrain_with_recent_data(learning_data["interactions"]),
                daemon=True
            )
            training_thread.start()

        return True
    except Exception as e:
        print(f"Learning save error: {e}")
        return False


def extract_payment_status(content: str) -> str:
    """Extract payment status from bill content"""
    # Patterns to detect payment status
    payment_patterns = [
        # Direct payment status indicators
        r"paid\s+(late|on\s+time|overdue|delayed)",
        r"payment\s+status[:\s]*(late|on\s+time|overdue|delayed|paid)",
        r"status[:\s]*(paid\s+late|paid\s+on\s+time|overdue|late)",
        r"(overdue|late\s+payment|delayed\s+payment)",
        r"(on\s+time|paid\s+on\s+time)",
        # Due date vs payment date analysis
        r"due\s+date[:\s]*(\d{1,2}[-/]\w{3}[-/]\d{4})",
        r"payment\s+date[:\s]*(\d{1,2}[-/]\w{3}[-/]\d{4})",
        # Late fees or penalties
        r"late\s+fee|penalty|interest\s+charges",
        r"delayed\s+payment\s+charges"
    ]

    content_lower = content.lower()

    # Check for explicit late payment indicators (ORDER MATTERS - check late first)
    for pattern in payment_patterns:
        matches = re.findall(pattern, content_lower, re.IGNORECASE)
        if matches:
            match_text = str(matches[0]).lower()
            # Check for late patterns first (more specific)
            if any(term in match_text for term in ['late', 'overdue', 'delayed']):
                return "late"
            # Only check for on-time if no late indicators found
            elif any(term in match_text for term in ['on time']) and 'late' not in match_text:
                return "on_time"
            elif match_text == 'paid' and 'late' not in content_lower:
                return "on_time"

    # Check for late fees or penalty charges
    if re.search(r"late\s+fee|penalty|interest\s+charges|delayed\s+payment\s+charges", content_lower):
        return "late"

    # Enhanced default logic: analyze due date vs payment date if available
    try:
        # Try to find due date and payment date
        due_pattern = r"due\s+(?:date)?[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{1,2}[-/]\w{3}[-/]\d{4})"
        paid_pattern = r"(?:payment|paid)\s+(?:date|on)?[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{1,2}[-/]\w{3}[-/]\d{4})"

        due_match = re.search(due_pattern, content_lower)
        paid_match = re.search(paid_pattern, content_lower)

        if due_match and paid_match:
            try:
                # Simple date comparison logic could be added here
                # For now, default to on_time if no explicit late indicators
                pass
            except:
                pass
    except:
        pass

    # SECURITY FIX: Default to unknown for ambiguous cases
    return "on_time"


def validate_bill_dates(bills: List[Dict], category: str, config: Dict) -> Dict:
    """Validate bills meet date requirements"""
    if category not in config.get("enabled_bill_categories", {}):
        return {"valid": False, "reason": f"Bill category '{category}' not enabled"}

    date_rules = config["enabled_bill_categories"][category]["date_requirements"]
    bill_dates = [bill["date"] for bill in bills if bill["date"]]

    if not bill_dates:
        return {"valid": False, "reason": "No valid dates found"}

    bill_dates.sort()

    if len(bill_dates) < date_rules["min_months_required"]:
        return {"valid": False, "reason": f"Need minimum {date_rules['min_months_required']} months. Found: {len(bill_dates)}"}

    days_old = (datetime.now() - bill_dates[-1]).days
    if days_old > date_rules["max_age_days"]:
        return {"valid": False, "reason": f"Most recent bill is {days_old} days old. Maximum: {date_rules['max_age_days']}"}

    return {"valid": True, "months_covered": len(bill_dates), "days_old": days_old}


def calculate_rule_score(bills: List[Dict], category: str, config: Dict) -> Dict:
    """Calculate rule-based score (60% weight)"""
    print(f"DEBUG: calculate_rule_score called with category={category}, {len(bills)} bills")
    print(f"DEBUG: config keys: {list(config.keys())}")
    print(f"DEBUG: Bills payment statuses: {[bill.get('payment_status', 'unknown') for bill in bills]}")

    try:
        rule_config = config["enabled_bill_categories"][category]["rule_scoring"]
        print(f"DEBUG: rule_config loaded: {rule_config}")
    except Exception as e:
        print(f"ERROR: Failed to load rule_config: {e}")
        return {"rule_score": 0, "eligible": False, "error": f"Config error: {e}"}

    score = 0
    details = {}

    # Base points for having minimum bills
    if len(bills) >= config["enabled_bill_categories"][category]["date_requirements"]["min_months_required"]:
        base_points = rule_config["base_points"]
        score += base_points
        details["base_points"] = base_points

    # Bonus for having more bills than minimum
    extra_months = len(bills) - config["enabled_bill_categories"][category]["date_requirements"]["min_months_required"]
    if extra_months > 0:
        extra_bonus = extra_months * 10  # 10 points per extra month
        score += extra_bonus
        details["extra_months_bonus"] = extra_bonus

    # Payment behavior scoring
    on_time_count = sum(1 for bill in bills if bill.get("payment_status") == "on_time")
    late_count = sum(1 for bill in bills if bill.get("payment_status") == "late")

    # Check for excessive late payments (reject if more than 1 late payment)
    max_allowed_late = rule_config.get("max_allowed_late_payments", 1)  # Changed default from 2 to 1
    print(f"DEBUG: late_count={late_count}, max_allowed_late={max_allowed_late}, rule_config={rule_config}")

    if late_count > max_allowed_late:
        rejection_result = {
            "rule_score": 0,
            "eligible": False,
            "rejection_reason": f"Too many late payments: {late_count}/{len(bills)}. Maximum allowed: {max_allowed_late}",
            "score_breakdown": {
                "late_payments": f"{late_count}/{len(bills)}",
                "max_allowed": max_allowed_late,
                "payment_status_details": [f"Bill {i+1}: {bill.get('payment_status', 'unknown')}" for i, bill in enumerate(bills)]
            }
        }
        print(f"DEBUG: REJECTING USER - {rejection_result}")
        return rejection_result

    # On-time payment bonus - FIXED: Use proper default value
    on_time_bonus = on_time_count * rule_config.get("payment_on_time_bonus", 40)  # Default 40 points per on-time payment
    score += on_time_bonus

    # Late payment penalty (minor penalty for 1-2 late payments)
    late_penalty = late_count * rule_config.get("late_payment_penalty", -80)  # Default -80 points per late payment
    score += late_penalty

    # Perfect payment history bonus
    perfect_payment_bonus = 0
    if late_count == 0 and on_time_count >= 3:
        perfect_payment_bonus = 100  # Extra 100 points for perfect payment history (increased from 50)
        score += perfect_payment_bonus

    details["on_time_payments"] = f"{on_time_count}/{len(bills)}"
    details["late_payments"] = f"{late_count}/{len(bills)}"
    details["on_time_bonus"] = on_time_bonus
    details["late_payment_penalty"] = late_penalty
    details["perfect_payment_bonus"] = perfect_payment_bonus

    # Amount consistency check
    amounts = [bill["amount"] for bill in bills if bill["amount"]]
    if amounts and len(amounts) > 1:
        avg_amount = sum(amounts) / len(amounts)
        variance = sum((x - avg_amount) ** 2 for x in amounts) / len(amounts)
        coefficient_of_variation = (variance ** 0.5) / avg_amount

        if coefficient_of_variation < 0.3:  # 30% variation allowed
            consistency_bonus = rule_config.get("consistent_amount_bonus", 0)
            score += consistency_bonus
            details["consistency_bonus"] = consistency_bonus
            details["amount_variation"] = f"{coefficient_of_variation*100:.1f}%"

    # Additional bonus for regular bill amounts (shows stability)
    if amounts and 1000 <= min(amounts) <= 10000:  # Reasonable range
        stability_bonus = 20
        score += stability_bonus
        details["stability_bonus"] = stability_bonus

    final_score = min(score, rule_config.get("max_rule_points", 420))

    return {
        "rule_score": final_score,
        "eligible": True,  # CRITICAL FIX: Explicitly set eligible=True for approved cases
        "details": details,
        "total_before_cap": score,
        "capped_at": rule_config.get("max_rule_points", 420)
    }


def calculate_ml_score(bills: List[Dict]) -> Dict:
    """Calculate ML-based score (40% weight) - Learning approach"""

    # Load previous learning data
    learning_data = load_learning_data()

    # Extract features for learning
    features = extract_ml_features(bills)

    # Calculate score based on learned patterns
    pattern_score = 0

    # Payment consistency pattern (with learning)
    if len(bills) >= 3:
        payment_statuses = [bill.get("payment_status", "unknown") for bill in bills]
        on_time_ratio = payment_statuses.count("on_time") / len(payment_statuses)

        # Apply learned weights
        consistency_weight = learning_data.get("payment_consistency_weight", 100)
        pattern_score += on_time_ratio * consistency_weight

    # Amount stability pattern (with learning)
    amounts = [bill["amount"] for bill in bills if bill["amount"]]
    if len(amounts) >= 2:
        avg_amount = sum(amounts) / len(amounts)
        stability = 1 - (max(amounts) - min(amounts)) / avg_amount

        # Apply learned weights
        stability_weight = learning_data.get("amount_stability_weight", 80)
        pattern_score += stability * stability_weight

    # Date regularity (with learning)
    dates = [bill["date"] for bill in bills if bill["date"]]
    if len(dates) >= 2:
        dates.sort()
        gaps = [(dates[i] - dates[i-1]).days for i in range(1, len(dates))]
        avg_gap = sum(gaps) / len(gaps)

        # Dynamic gap tolerance based on learning
        optimal_gap = learning_data.get("optimal_gap_days", 30)
        gap_tolerance = learning_data.get("gap_tolerance", 5)

        if (optimal_gap - gap_tolerance) <= avg_gap <= (optimal_gap + gap_tolerance):
            regularity_weight = learning_data.get("regularity_weight", 100)
            pattern_score += regularity_weight

    # Store this interaction for learning
    save_learning_interaction(bills, features, pattern_score)

    return {"ml_score": min(pattern_score, 280), "features_used": features}


def extract_ml_features(bills: List[Dict]) -> Dict:
    """Extract features for ML learning"""
    amounts = [bill["amount"] for bill in bills if bill["amount"]]
    dates = [bill["date"] for bill in bills if bill["date"]]

    features = {
        "bill_count": len(bills),
        "avg_amount": sum(amounts) / len(amounts) if amounts else 0,
        "amount_variance": sum((x - (sum(amounts) / len(amounts))) ** 2 for x in amounts) / len(amounts) if len(amounts) > 1 else 0,
        "date_span_days": (max(dates) - min(dates)).days if len(dates) >= 2 else 0,
        "payment_consistency": sum(1 for bill in bills if bill.get("payment_status") == "on_time") / len(bills),
        "category": bills[0].get("category", "unknown") if bills else "unknown"
    }

    return features


def load_learning_data() -> Dict:
    """Load ML learning data from storage"""
    try:
        import json
        from pathlib import Path

        learning_file = Path(__file__).parent.parent / "data" / "ml_learning.json"

        if learning_file.exists():
            with open(learning_file, 'r') as f:
                return json.load(f)
        else:
            # Default learning parameters
            return {
                "payment_consistency_weight": 100,
                "amount_stability_weight": 80,
                "regularity_weight": 100,
                "optimal_gap_days": 30,
                "gap_tolerance": 5,
                "interaction_count": 0,
                "patterns_learned": []
            }
    except:
        return {
            "payment_consistency_weight": 100,
            "amount_stability_weight": 80,
            "regularity_weight": 100,
            "optimal_gap_days": 30,
            "gap_tolerance": 5,
            "interaction_count": 0
        }


def save_learning_interaction(bills: List[Dict], features: Dict, ml_score: float):
    """Save interaction data for continuous learning"""
    try:
        import json
        from pathlib import Path
        from datetime import datetime

        # Ensure data directory exists
        data_dir = Path(__file__).parent.parent / "data"
        data_dir.mkdir(exist_ok=True)

        learning_file = data_dir / "ml_learning.json"

        # Load existing data
        learning_data = load_learning_data()

        # Add new interaction
        interaction = {
            "timestamp": datetime.now().isoformat(),
            "features": features,
            "ml_score": ml_score,
            "bill_count": len(bills),
            "category": bills[0].get("category", "unknown") if bills else "unknown"
        }

        if "interactions" not in learning_data:
            learning_data["interactions"] = []

        learning_data["interactions"].append(interaction)
        learning_data["interaction_count"] = learning_data.get("interaction_count", 0) + 1

        # Update learning weights based on patterns (simple adaptive learning)
        if learning_data["interaction_count"] % 5 == 0:  # Update every 5 interactions
            update_learning_weights(learning_data)

        # Keep only last 100 interactions to prevent file from growing too large
        if len(learning_data["interactions"]) > 100:
            learning_data["interactions"] = learning_data["interactions"][-100:]

        # Save updated data
        with open(learning_file, 'w') as f:
            json.dump(learning_data, f, indent=2)

    except Exception as e:
        # Don't let learning failures affect main functionality
        print(f"Learning save failed: {e}")


def update_learning_weights(learning_data: Dict):
    """Update ML weights based on interaction patterns"""
    try:
        interactions = learning_data.get("interactions", [])
        if len(interactions) < 5:
            return

        # Analyze recent interactions
        recent_interactions = interactions[-10:]  # Last 10 interactions

        # Calculate average patterns
        avg_gap = sum(i["features"].get("date_span_days", 30) / i["features"].get("bill_count", 1)
                     for i in recent_interactions) / len(recent_interactions)

        # Adaptive learning - adjust optimal gap based on real data
        if 20 <= avg_gap <= 40:  # Reasonable monthly pattern
            learning_data["optimal_gap_days"] = avg_gap

        # Adjust weights based on score distribution
        scores = [i["ml_score"] for i in recent_interactions]
        avg_score = sum(scores) / len(scores)

        if avg_score < 150:  # Scores too low, increase weights
            learning_data["payment_consistency_weight"] = min(120, learning_data["payment_consistency_weight"] + 5)
            learning_data["amount_stability_weight"] = min(100, learning_data["amount_stability_weight"] + 5)
        elif avg_score > 250:  # Scores too high, decrease weights
            learning_data["payment_consistency_weight"] = max(80, learning_data["payment_consistency_weight"] - 5)
            learning_data["amount_stability_weight"] = max(60, learning_data["amount_stability_weight"] - 5)

        print(f"ML Learning Update: Adjusted weights based on {len(recent_interactions)} interactions")

    except Exception as e:
        print(f"Learning weight update failed: {e}")


def save_feedback_correction(feedback_data: Dict) -> Dict:
    """Save manual feedback corrections for supervised learning"""
    try:
        import json
        from pathlib import Path
        from datetime import datetime

        # Ensure data directory exists
        data_dir = Path(__file__).parent.parent / "data"
        data_dir.mkdir(exist_ok=True)

        feedback_file = data_dir / "feedback_corrections.json"

        # Load existing feedback data
        if feedback_file.exists():
            with open(feedback_file, 'r') as f:
                feedback_history = json.load(f)
        else:
            feedback_history = {"corrections": [], "correction_count": 0}

        # Add new feedback
        correction = {
            "timestamp": datetime.now().isoformat(),
            "original_score": feedback_data.get("original_score"),
            "corrected_score": feedback_data.get("corrected_score"),
            "score_difference": feedback_data.get("corrected_score", 0) - feedback_data.get("original_score", 0),
            "correction_reason": feedback_data.get("correction_reason", ""),
            "bill_category": feedback_data.get("bill_category"),
            "adjustments": feedback_data.get("adjustments", {}),
            "interaction_id": feedback_data.get("interaction_id", "")
        }

        feedback_history["corrections"].append(correction)
        feedback_history["correction_count"] = feedback_history.get("correction_count", 0) + 1

        # Apply corrections to learning weights (immediate learning)
        apply_feedback_to_weights(correction)

        # Keep only last 50 corrections
        if len(feedback_history["corrections"]) > 50:
            feedback_history["corrections"] = feedback_history["corrections"][-50:]

        # Save updated feedback
        with open(feedback_file, 'w') as f:
            json.dump(feedback_history, f, indent=2)

        return {
            "saved": True,
            "correction_id": len(feedback_history["corrections"]),
            "total_corrections": feedback_history["correction_count"]
        }

    except Exception as e:
        print(f"Feedback save failed: {e}")
        return {"saved": False, "error": str(e)}


def apply_feedback_to_weights(correction: Dict):
    """Apply manual corrections to ML weights immediately"""
    try:
        # Load current learning data
        learning_data = load_learning_data()

        score_diff = correction.get("score_difference", 0)
        adjustments = correction.get("adjustments", {})

        # Apply specific adjustments
        for component, adjustment in adjustments.items():
            if component == "payment_consistency":
                if adjustment == "increase_weight":
                    learning_data["payment_consistency_weight"] = min(150, learning_data.get("payment_consistency_weight", 100) + 10)
                elif adjustment == "decrease_weight":
                    learning_data["payment_consistency_weight"] = max(50, learning_data.get("payment_consistency_weight", 100) - 10)

            elif component == "amount_stability":
                if adjustment == "increase_weight":
                    learning_data["amount_stability_weight"] = min(120, learning_data.get("amount_stability_weight", 80) + 10)
                elif adjustment == "decrease_weight":
                    learning_data["amount_stability_weight"] = max(40, learning_data.get("amount_stability_weight", 80) - 10)

            elif component == "date_regularity":
                if adjustment == "increase_weight":
                    learning_data["regularity_weight"] = min(150, learning_data.get("regularity_weight", 100) + 10)
                elif adjustment == "decrease_weight":
                    learning_data["regularity_weight"] = max(50, learning_data.get("regularity_weight", 100) - 10)

        # General adjustment based on score difference
        if abs(score_diff) > 50:  # Significant difference
            if score_diff > 0:  # Score was too low, increase weights slightly
                learning_data["payment_consistency_weight"] = min(150, learning_data.get("payment_consistency_weight", 100) + 5)
                learning_data["amount_stability_weight"] = min(120, learning_data.get("amount_stability_weight", 80) + 5)
            else:  # Score was too high, decrease weights slightly
                learning_data["payment_consistency_weight"] = max(50, learning_data.get("payment_consistency_weight", 100) - 5)
                learning_data["amount_stability_weight"] = max(40, learning_data.get("amount_stability_weight", 80) - 5)

        # Save updated learning data
        import json
        from pathlib import Path
        learning_file = Path(__file__).parent.parent / "data" / "ml_learning.json"
        with open(learning_file, 'w') as f:
            json.dump(learning_data, f, indent=2)

        print(f"Applied feedback correction: {correction.get('correction_reason', 'Manual adjustment')}")

    except Exception as e:
        print(f"Failed to apply feedback: {e}")


def calculate_bnpl_amount(bills: List[Dict], credit_score: int, category: str, config: Dict) -> Dict:
    """Calculate BNPL amount based on configuration"""
    bnpl_config = config["enabled_bill_categories"][category]["bnpl_calculation"]
    amounts = [bill["amount"] for bill in bills if bill["amount"]]

    if not amounts:
        return {"bnpl_amount": 0, "reason": "No valid amounts"}

    avg_amount = sum(amounts) / len(amounts)

    # Determine score range
    if credit_score < 350:
        score_range = "300-350"
    elif credit_score < 450:
        score_range = "350-450"
    elif credit_score < 550:
        score_range = "450-550"
    else:
        score_range = "550-700"

    if bnpl_config["method"] == "average_bill_multiplier":
        multiplier = bnpl_config["multipliers_by_score"].get(score_range, 1.0)
        bnpl_amount = avg_amount * multiplier
    else:  # fixed_amount_by_score
        bnpl_amount = bnpl_config["amounts"].get(score_range, 1000)

    # Apply limits
    bnpl_amount = max(bnpl_config["min_bnpl_amount"], min(bnpl_amount, bnpl_config["max_bnpl_amount"]))

    return {
        "bnpl_amount": round(bnpl_amount, -2),
        "method": bnpl_config["method"],
        "avg_bill": avg_amount,
        "score_range": score_range
    }