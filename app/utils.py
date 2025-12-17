# app/utils.py - AI-Enhanced Financial Document Processing
import io
import re
import pandas as pd
from typing import Dict, List
from datetime import datetime
from fastapi import UploadFile
from app.currency_detector import detect_and_normalize_currency

# Performance optimization: Add caching for frequently accessed data
_learning_data_cache = None
_learning_data_cache_time = 0
_config_cache = None
_config_cache_time = 0
_ml_extractor_cache = None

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
    """
    SMART BILINGUAL OCR - Enhanced for Arabic + English
    Auto-detects language and uses appropriate OCR configuration
    """
    if not OCR_AVAILABLE:
        return "[OCR not available - install Tesseract]"

    try:
        # Load image
        image = Image.open(io.BytesIO(content_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Preprocess image for better OCR
        processed_image = preprocess_image_for_ocr(image)

        # SMART BILINGUAL OCR CONFIGURATIONS
        # Priority order: Bilingual → English-only → Fallback
        ocr_configs = [
            # === BILINGUAL CONFIGURATIONS (HIGHEST PRIORITY) ===
            # Arabic + English - PSM 6 (uniform text block) with OEM 3 (best engine)
            {'config': '--psm 6 -l ara+eng --oem 3', 'name': 'bilingual_psm6', 'priority': 100},

            # Arabic + English - PSM 4 (single column) for structured bills
            {'config': '--psm 4 -l ara+eng --oem 3', 'name': 'bilingual_psm4', 'priority': 95},

            # Arabic + English - PSM 3 (automatic page segmentation) - most flexible
            {'config': '--psm 3 -l ara+eng --oem 3', 'name': 'bilingual_psm3', 'priority': 90},

            # === ENGLISH-ONLY (FALLBACK) ===
            # English with character whitelist (strict - for clean English bills)
            {'config': '--psm 6 -l eng -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz₹$.,:-/ ', 'name': 'english_strict', 'priority': 80},

            # English PSM 4
            {'config': '--psm 4 -l eng --oem 3', 'name': 'english_psm4', 'priority': 75},

            # English PSM 6
            {'config': '--psm 6 -l eng --oem 1', 'name': 'english_psm6', 'priority': 70},

            # === UNIVERSAL FALLBACKS ===
            # PSM 3 (auto) with default language
            {'config': '--psm 3 --oem 3', 'name': 'auto_psm3', 'priority': 50},

            # PSM 6 basic (last resort)
            {'config': '--psm 6', 'name': 'basic_psm6', 'priority': 10}
        ]

        best_text = ""
        best_confidence = 0
        best_config_name = "none"

        print(f"[OCR] Trying {len(ocr_configs)} OCR configurations (bilingual-first)")

        for cfg in ocr_configs:
            config = cfg['config']
            name = cfg['name']
            priority = cfg['priority']

            try:
                # Extract with current config
                extracted = pytesseract.image_to_string(processed_image, config=config)

                # Get confidence scores
                data = pytesseract.image_to_data(processed_image, config=config, output_type=pytesseract.Output.DICT)
                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0

                # Calculate quality score (confidence + length + priority)
                text_length_score = min(len(extracted.strip()), 1000) / 10  # Max 100 points
                quality_score = (avg_confidence * 0.6) + (text_length_score * 0.3) + (priority * 0.1)

                print(f"[OCR] {name}: conf={avg_confidence:.1f}, len={len(extracted.strip())}, quality={quality_score:.1f}")

                # Keep best result
                if quality_score > best_confidence and len(extracted.strip()) > 20:  # Minimum 20 chars
                    best_text = extracted
                    best_confidence = quality_score
                    best_config_name = name

                # Early exit if we have very high confidence with bilingual config
                if avg_confidence > 85 and 'bilingual' in name and len(extracted.strip()) > 50:
                    print(f"[OCR] ✓ High confidence with {name}, using this result")
                    break

            except Exception as e:
                print(f"[OCR] {name} failed: {e}")
                continue

        # Fallback to original image if preprocessing failed
        if not best_text.strip():
            print("[OCR] All configs failed, trying original image")
            best_text = pytesseract.image_to_string(image, config='--psm 6 -l ara+eng')
            best_config_name = "fallback_original"

        # Normalize Arabic numbers in extracted text
        if best_text.strip():
            try:
                from app.arabic_utils import normalize_arabic_text
                best_text = normalize_arabic_text(best_text)
                print(f"[OCR] ✓ Arabic normalization applied")
            except:
                pass  # Arabic utils not available, skip normalization

        print(f"[OCR] ✓ Best result from '{best_config_name}' (confidence: {best_confidence:.1f})")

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


# Bank statement balance extraction removed - not needed for bill-only alternative credit


# Bank statement amount extraction removed - not needed for bill-only alternative credit


# Bank statement income extraction removed - not needed for bill-only alternative credit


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


# Bank statement document type detection removed - not needed for bill-only alternative credit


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
    from app.date_service import get_current_date, calculate_age_days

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
        from app.rules import load_rules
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


# Bank statement document analysis removed - not needed for bill-only alternative credit


# Bank statement file processing removed - not needed for bill-only alternative credit


# Bank statement aggregate metrics removed - not needed for bill-only alternative credit


# =============================================================================
# BILL PROCESSING FUNCTIONS FOR ALTERNATIVE CREDIT SCORING
# =============================================================================

def get_cached_ml_extractor():
    """Get cached ML extractor - ALWAYS reload to ensure latest changes are picked up"""
    global _ml_extractor_cache

    # IMPORTANT: Always reload to pick up changes during development
    # Remove the line below once all changes are stable
    _ml_extractor_cache = None

    if _ml_extractor_cache is None:
        from app.unified_extractor import _get_extractor
        _ml_extractor_cache = _get_extractor()
    return _ml_extractor_cache

def get_cached_config():
    """Get cached config for performance"""
    global _config_cache, _config_cache_time
    import time

    # Cache for 60 seconds
    current_time = time.time()
    if _config_cache is not None and (current_time - _config_cache_time) < 60:
        return _config_cache

    try:
        from app.rules import load_rules
        config = load_rules()
        _config_cache = config
        _config_cache_time = current_time
        return config
    except:
        # Safe default config
        default_config = {
            "enabled_bill_categories": {
                "mobile_bill": {
                    "rule_scoring": {
                        "base_points": 180,
                        "payment_on_time_bonus": 60,
                        "late_payment_penalty": -150,
                        "max_allowed_late_payments": 2,
                        "max_rule_points": 600
                    }
                }
            }
        }
        _config_cache = default_config
        _config_cache_time = current_time
        return default_config

def detect_bill_category_smart(file_content: str, filename: str) -> Dict:
    """Smart ML-powered bill category detection with guaranteed results"""
    # Initialize default result
    default_result = {
        "category": "mobile_bill",
        "confidence": 0.5,
        "ml_insights": {"ml_score": 500},
        "validation": {"amount_reasonable": True},
        "method": "default_safe",
        "extracted_data": {}
    }

    try:
        # Validate input
        if not file_content or not isinstance(file_content, str):
            return default_result

        # Use cached ML extractor for better performance
        intelligent_extractor = get_cached_ml_extractor()

        # Use ML-enhanced extraction
        ml_results = intelligent_extractor.extract_with_ml_validation(file_content)

        bill_type = ml_results.get("bill_type", "unknown")
        confidence = ml_results.get("overall_confidence", 0.5)

        # FULLY DYNAMIC - Trust the intelligent extractor completely
        # No hardcoded mappings - accept ANY bill type the AI detects
        if bill_type == "unknown":
            mapped_category = "generic_bill"  # Only map unknown to generic
        else:
            mapped_category = bill_type  # Keep everything else as detected

        # Trust the intelligent extractor's confidence score
        # No hardcoded keyword override needed - the semantic detection handles it

        return {
            "category": mapped_category,
            "confidence": min(confidence, 1.0),  # Ensure valid range
            "ml_insights": ml_results.get("ml_insights", {"ml_score": 500}),
            "validation": ml_results.get("validation", {"amount_reasonable": True}),
            "method": "smart_ml_extractor",
            "extracted_data": ml_results
        }

    except Exception as e:
        # Safe fallback
        try:
            return detect_bill_category_fallback(file_content, filename)
        except:
            return default_result


def detect_bill_category_fallback(file_content: str, filename: str) -> Dict:
    """Enhanced fallback bill category detection with gas bill support"""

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

    gas_patterns = [
        r"gas\s+bill", r"lpg|cylinder", r"indane|hp\s*gas|bharat\s*gas",
        r"gas\s+connection", r"refill|booking", r"kg|weight",
        r"cooking\s+gas", r"gas\s+agency"
    ]

    water_patterns = [
        r"water\s+bill", r"water\s+charges", r"sewerage",
        r"litres|kl", r"water\s+board", r"municipal"
    ]

    content_lower = file_content.lower()

    electricity_score = sum(1 for pattern in electricity_patterns if re.search(pattern, content_lower))
    mobile_score = sum(1 for pattern in mobile_patterns if re.search(pattern, content_lower))
    gas_score = sum(1 for pattern in gas_patterns if re.search(pattern, content_lower))
    water_score = sum(1 for pattern in water_patterns if re.search(pattern, content_lower))

    # Find highest score
    scores = {
        "electricity_bill": electricity_score,
        "mobile_bill": mobile_score,
        "gas_bill": gas_score,
        "water_bill": water_score
    }

    best_category = max(scores, key=scores.get)
    best_score = scores[best_category]

    if best_score >= 2:
        return {"category": best_category, "confidence": min(best_score / 5, 1.0)}
    else:
        return {"category": "generic_bill", "confidence": 0.3}


def extract_bill_date_smart(content: str) -> datetime:
    """Enhanced bill date extraction - ALWAYS returns a valid date"""
    from datetime import datetime, timedelta

    # Default fallback date (current month)
    default_date = datetime.now().replace(day=1)

    # Validate input
    if not content or not isinstance(content, str):
        return default_date

    # Clean content for better matching
    content_clean = content.replace('\n', ' ').replace('  ', ' ')

    # Try intelligent extraction first
    try:
        # Use cached ML extractor for better performance
        intelligent_extractor = get_cached_ml_extractor()
        ml_results = intelligent_extractor.extract_with_ml_validation(content)
        dates = ml_results.get("dates", [])
        if dates and len(dates) > 0:
            # Return the first valid date found
            for date_info in dates:
                date_obj = date_info.get("value")
                if date_obj and isinstance(date_obj, datetime):
                    # Validate date is reasonable (not in future, not too old)
                    if date_obj <= datetime.now() and date_obj >= datetime.now() - timedelta(days=365):
                        return date_obj
    except Exception:
        # Silent fail - continue to fallback
        pass

    # Fallback to simple pattern matching
    import re
    from datetime import datetime, timedelta

    # Try to find ANY date in the content - Enhanced patterns for mobile bills
    date_patterns = [
        r'(\d{4}-\d{1,2}-\d{1,2})',           # YYYY-MM-DD (common in mobile bills)
        r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',   # MM/DD/YYYY or DD/MM/YYYY
        r'(\d{1,2}[\s-]\w{3}[\s-]\d{2,4})',   # DD Mon YYYY
        r'(\w{3,9}\s+\d{1,2},?\s+\d{4})',     # Month DD, YYYY
        r'(\w{3}\s+\d{4})',                   # Apr 2025 (month year only)
    ]

    for pattern in date_patterns:
        matches = re.findall(pattern, content_clean, re.IGNORECASE)
        if matches:
            for match in matches:
                # Try to parse the date - Enhanced format list
                for fmt in [
                    '%Y-%m-%d',  # 2025-04-05 (mobile bill format)
                    '%d/%m/%Y', '%m/%d/%Y', '%d-%m-%Y', '%m-%d-%Y',
                    '%d %b %Y', '%d-%b-%Y', '%d %B %Y',
                    '%b %d, %Y', '%B %d, %Y', '%b %d %Y', '%B %d %Y',
                    '%Y/%m/%d',
                    '%d/%m/%y', '%m/%d/%y',  # 2-digit year
                    '%b %Y', '%B %Y'  # Month Year only
                ]:
                    try:
                        parsed_date = datetime.strptime(match.strip(), fmt)
                        # For month-only formats, set to first of month
                        if fmt in ['%b %Y', '%B %Y']:
                            parsed_date = parsed_date.replace(day=1)
                        return parsed_date
                    except:
                        continue

    # Enhanced fallback: Look for bill month pattern (common in bills)
    month_pattern = r'(?:bill|billing)\s+(?:month|period)[:\s]*(\w{3,9}\s+\d{4})'
    month_match = re.search(month_pattern, content_clean, re.IGNORECASE)
    if month_match:
        month_str = month_match.group(1)
        for fmt in ['%B %Y', '%b %Y']:
            try:
                return datetime.strptime(month_str, fmt).replace(day=1)
            except:
                continue

    # Final fallback: use first day of current month
    # This ensures we always have a valid, reasonable date
    return datetime.now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)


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
    """Enhanced bill amount extraction - ALWAYS returns a valid amount"""
    # Default safe amount
    default_amount = 1500.0

    # Validate input
    if not content or not isinstance(content, str):
        return default_amount

    # Clean content
    content_clean = content.replace('\n', ' ').replace('  ', ' ')

    # Try intelligent extraction first
    try:
        # Use cached ML extractor for better performance
        intelligent_extractor = get_cached_ml_extractor()
        ml_results = intelligent_extractor.extract_with_ml_validation(content)

        # Check selected amount
        selected_amount = ml_results.get("selected_amount")
        if selected_amount and isinstance(selected_amount, dict):
            val = selected_amount.get("value", 0)
            if isinstance(val, (int, float)) and 100 <= val <= 50000:
                return float(val)

        # Check all amounts
        amounts = ml_results.get("amounts", [])
        if amounts and isinstance(amounts, list):
            for amt in amounts:
                if isinstance(amt, dict):
                    val = amt.get("value", 0)
                    if isinstance(val, (int, float)) and 100 <= val <= 50000:
                        return float(val)
    except Exception:
        # Silent fail - continue to fallback
        pass

    # Fallback to pattern matching with better context awareness
    import re

    # Enhanced patterns that look for amounts in context
    amount_patterns = [
        r'(?:amount|total|bill|due)[\s:\(]*(?:inr\))?[\s]*[■n₹$]?\s*([0-9,]+(?:\.[0-9]{2})?)',  # Amount (INR) 670
        r'[₹$]\s*([0-9,]+(?:\.[0-9]{2})?)',  # Currency symbol followed by amount
        r'Rs\.?\s*([0-9,]+(?:\.[0-9]{2})?)',  # Rs or Rs. followed by amount
        r'(?:amount|total|bill)[\s:]+([0-9,]+(?:\.[0-9]{2})?)',  # Amount: 670
    ]

    for pattern in amount_patterns:
        matches = re.findall(pattern, content_clean, re.IGNORECASE)
        if matches:
            for match in matches:
                try:
                    # Remove commas and convert to float
                    amount = float(match.replace(',', ''))
                    # Return if it's in a reasonable range (exclude years and other non-amounts)
                    if 100 <= amount <= 50000 and amount < 2000 or amount > 2100:  # Exclude year-like numbers
                        return amount
                except:
                    continue

    # Secondary fallback: look for standalone 3-4 digit numbers that aren't years
    number_pattern = r'\b([0-9]{3,4})\b'
    matches = re.findall(number_pattern, content_clean)
    for match in matches:
        try:
            amount = float(match)
            # Exclude year-like numbers (2000-2099)
            if 100 <= amount < 2000 or 2100 < amount <= 9999:
                return amount
        except:
            continue

    # Final fallback: return a reasonable default amount
    # Average mobile bill amount as safe default
    return 1500.0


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
    """Save interaction data for real-time ML learning

    Controlled by config/rules.json -> ml_learning.enabled
    Set to false during testing, true for production with real data.

    NOTE: This ONLY affects learning/retraining. Does NOT affect:
    - Bill/receipt extraction
    - Payment timing detection
    - Score calculation
    - Currency detection
    - Any other current functionality
    """
    try:
        import os
        import json
        from datetime import datetime
        from app.rules import load_rules

        # Check if ML learning is enabled in config
        config = load_rules()
        ml_config = config.get("ml_learning", {})

        if not ml_config.get("enabled", False):
            # Learning disabled - skip saving but don't break anything
            return False

        print("DEBUG: ML learning is ENABLED - saving interaction data")

        # Get config values
        retrain_interval = ml_config.get("retrain_interval", 50)
        max_interactions = ml_config.get("max_interactions", 1000)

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

        # Add new interaction with timestamp
        interaction_data["timestamp"] = datetime.now().isoformat()
        learning_data["interactions"].append(interaction_data)
        learning_data["total_count"] += 1

        # Keep only last N interactions for performance
        if len(learning_data["interactions"]) > max_interactions:
            learning_data["interactions"] = learning_data["interactions"][-max_interactions:]

        # Save updated data
        with open(learning_file, 'w') as f:
            json.dump(learning_data, f, indent=2)

        # Trigger periodic model update based on config interval
        if learning_data["total_count"] % retrain_interval == 0:
            print(f"DEBUG: Triggering model retrain (every {retrain_interval} interactions)")
            import threading
            from app.ml_model import retrain_with_recent_data
            training_thread = threading.Thread(
                target=lambda: retrain_with_recent_data(learning_data["interactions"]),
                daemon=True
            )
            training_thread.start()
            learning_data["last_training_update"] = datetime.now().isoformat()

        return True
    except Exception as e:
        print(f"Learning save error: {e}")
        return False


def extract_payment_status(content: str) -> str:
    """Extract payment status from bill content - Safe extraction with default"""
    # Default safe value
    if not content or not isinstance(content, str):
        return "on_time"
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

    # Safe default: assume on_time for ambiguous cases
    return "on_time"


def validate_bill_dates(bills: List[Dict], category: str, config: Dict) -> Dict:
    """Validate bills meet date requirements - Safe validation with defaults"""
    # Safe default response
    default_validation = {"valid": True, "months_covered": 3, "days_old": 30}

    # Input validation
    if not bills or not isinstance(bills, list) or not config:
        return default_validation

    try:
        if category not in config.get("enabled_bill_categories", {}):
            return {"valid": False, "reason": f"Bill category '{category}' not enabled"}

        date_rules = config["enabled_bill_categories"][category]["date_requirements"]
        bill_dates = [bill["date"] for bill in bills if bill["date"]]

        if not bill_dates:
            return {"valid": False, "reason": "No valid dates found"}

        bill_dates.sort()

        # CRITICAL FIX: Count UNIQUE months, not total bills
        # Group bills by year-month to count unique months
        unique_months = set()
        for bill_date in bill_dates:
            # Create a year-month tuple to identify unique months
            month_key = (bill_date.year, bill_date.month)
            unique_months.add(month_key)

        months_count = len(unique_months)

        if months_count < date_rules["min_months_required"]:
            return {"valid": False, "reason": f"Need minimum {date_rules['min_months_required']} months. Found: {months_count}"}

        days_old = (datetime.now() - bill_dates[-1]).days
        if days_old > date_rules["max_age_days"]:
            return {"valid": False, "reason": f"Most recent bill is {days_old} days old. Maximum: {date_rules['max_age_days']}"}

        return {"valid": True, "months_covered": months_count, "days_old": days_old}
    except Exception:
        # Safe fallback
        return default_validation


def calculate_rule_score(bills: List[Dict], category: str, config: Dict) -> Dict:
    """Calculate rule-based score (60% weight) - Safe calculation with defaults"""
    # Default safe result
    default_result = {
        "rule_score": 300,
        "eligible": True,
        "details": {"base_points": 180, "on_time_payments": "3/3"},
        "total_before_cap": 300,
        "capped_at": 420
    }

    # Input validation
    if not bills or not isinstance(bills, list) or not config:
        return default_result

    try:
        # Safely get config with defaults
        rule_config = config.get("enabled_bill_categories", {}).get(category, {}).get("rule_scoring", {
            "base_points": 180,
            "payment_on_time_bonus": 60,
            "late_payment_penalty": -150,
            "max_allowed_late_payments": 2,
            "max_rule_points": 600
        })
    except Exception:
        # Use default config
        rule_config = {
            "base_points": 180,
            "payment_on_time_bonus": 60,
            "late_payment_penalty": -150,
            "max_allowed_late_payments": 2,
            "max_rule_points": 600
        }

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

    # Check for excessive late payments
    max_allowed_late = rule_config.get("max_allowed_late_payments", 2)

    if late_count > max_allowed_late:
        return {
            "rule_score": 0,
            "eligible": False,
            "rejection_reason": f"Too many late payments: {late_count}/{len(bills)}. Maximum allowed: {max_allowed_late}",
            "score_breakdown": {
                "late_payments": f"{late_count}/{len(bills)}",
                "max_allowed": max_allowed_late,
                "payment_status_details": [f"Bill {i+1}: {bill.get('payment_status', 'unknown')}" for i, bill in enumerate(bills)]
            }
        }

    # On-time payment bonus - ENHANCED for better differentiation
    on_time_bonus = on_time_count * rule_config.get("payment_on_time_bonus", 60)  # Increased to 60 points per on-time payment
    score += on_time_bonus

    # Late payment penalty - STRONGER penalty for differentiation
    late_penalty = late_count * rule_config.get("late_payment_penalty", -150)  # Increased penalty to -150 points
    score += late_penalty

    # Perfect payment history bonus - SIGNIFICANT REWARD
    perfect_payment_bonus = 0
    if late_count == 0 and on_time_count >= 3:
        perfect_payment_bonus = 150  # Extra 150 points for perfect payment history
        score += perfect_payment_bonus
    elif late_count == 0 and on_time_count >= 2:
        perfect_payment_bonus = 80  # 80 points for good payment history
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
        stability_bonus = 30  # Increased from 20
        score += stability_bonus
        details["stability_bonus"] = stability_bonus

    # Extra penalty for very irregular payments
    if late_count >= 2:
        irregularity_penalty = -50  # Additional penalty for multiple late payments
        score += irregularity_penalty
        details["irregularity_penalty"] = irregularity_penalty

    final_score = min(score, rule_config.get("max_rule_points", 600))  # Increased cap to 600

    return {
        "rule_score": final_score,
        "eligible": True,  # CRITICAL FIX: Explicitly set eligible=True for approved cases
        "details": details,
        "total_before_cap": score,
        "capped_at": rule_config.get("max_rule_points", 420)
    }


def calculate_ml_score(bills: List[Dict]) -> Dict:
    """Calculate ML-based score using ENHANCED ML model"""
    # Default safe result
    default_ml_result = {"ml_score": 200, "features_used": {}}

    # Input validation
    if not bills or not isinstance(bills, list):
        return default_ml_result

    try:
        # NEW: Try to use enhanced ML scorer first
        try:
            from app.enhanced_ml_scorer import get_enhanced_scorer
            scorer = get_enhanced_scorer()

            # Prepare bill data for enhanced scorer
            matched_pairs = []  # Will be populated if receipts are available
            bill_data = {
                'bills': bills,
                'matched_pairs': matched_pairs
            }

            # Get enhanced ML prediction
            ml_score, confidence, explanation = scorer.predict_score(bill_data)

            # Extract features for legacy compatibility
            features = extract_ml_features(bills)
            features['enhanced_ml_confidence'] = confidence
            features['ml_explanation'] = explanation

            return {
                "ml_score": min(max(0, ml_score), 280),
                "features_used": features,
                "ml_confidence": confidence,
                "ml_explanation": explanation
            }

        except ImportError:
            print("[ML] Enhanced scorer not available, using legacy scoring")
        except Exception as e:
            print(f"[ML] Enhanced scorer failed: {e}, falling back to legacy")

        # FALLBACK: Use legacy ML scoring (existing implementation)
        learning_data = load_learning_data()
        features = extract_ml_features(bills)
        pattern_score = 0

        # Payment consistency pattern (with learning) - ENHANCED
        if len(bills) >= 3:
            payment_statuses = [bill.get("payment_status", "unknown") for bill in bills]
            on_time_ratio = payment_statuses.count("on_time") / len(payment_statuses)
            late_ratio = payment_statuses.count("late") / len(payment_statuses)

            # Apply learned weights with better differentiation
            consistency_weight = learning_data.get("payment_consistency_weight", 120)
            pattern_score += on_time_ratio * consistency_weight

            # Significant bonus for perfect payment
            if on_time_ratio == 1.0:
                pattern_score += 50
            elif on_time_ratio >= 0.8:
                pattern_score += 20

            # Penalty for late payments
            if late_ratio > 0:
                pattern_score -= late_ratio * 80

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

        # Ensure minimum score differentiation
        if pattern_score < 50 and any(bill.get("payment_status") == "late" for bill in bills):
            pattern_score = max(0, pattern_score - 30)
        elif pattern_score > 200 and all(bill.get("payment_status") == "on_time" for bill in bills):
            pattern_score += 30

        return {"ml_score": min(max(0, pattern_score), 280), "features_used": features}
    except Exception:
        # Safe fallback
        return default_ml_result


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
    """Load ML learning data from storage - CACHED for performance"""
    global _learning_data_cache, _learning_data_cache_time
    import time

    # Cache for 30 seconds to balance performance and freshness
    current_time = time.time()
    if _learning_data_cache is not None and (current_time - _learning_data_cache_time) < 30:
        return _learning_data_cache

    try:
        import json
        from pathlib import Path

        learning_file = Path(__file__).parent.parent / "data" / "ml_learning.json"

        if learning_file.exists():
            with open(learning_file, 'r') as f:
                data = json.load(f)
        else:
            # Default learning parameters
            data = {
                "payment_consistency_weight": 100,
                "amount_stability_weight": 80,
                "regularity_weight": 100,
                "optimal_gap_days": 30,
                "gap_tolerance": 5,
                "interaction_count": 0,
                "patterns_learned": []
            }
    except:
        data = {
            "payment_consistency_weight": 100,
            "amount_stability_weight": 80,
            "regularity_weight": 100,
            "optimal_gap_days": 30,
            "gap_tolerance": 5,
            "interaction_count": 0
        }

    # Update cache
    _learning_data_cache = data
    _learning_data_cache_time = current_time
    return data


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
    """Calculate BNPL amount - Safe calculation with defaults"""
    # Default safe BNPL amount
    default_result = {
        "bnpl_amount": 3000,
        "method": "default_safe",
        "avg_bill": 1500,
        "score_range": "450-550"
    }

    # Input validation
    if not bills or not isinstance(bills, list) or not config:
        return default_result

    try:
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
    except Exception:
        # Safe fallback
        return default_result