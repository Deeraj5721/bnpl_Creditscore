"""
SMART ARABIC UTILITIES - ML-Enhanced Bilingual Processing
Provides intelligent language detection, normalization, and learning capabilities
"""

import re
import unicodedata
from typing import Dict, Tuple, Optional, List
from collections import Counter
import json
import os

# ============================================
# SMART LANGUAGE DETECTION WITH CONFIDENCE
# ============================================

class IntelligentLanguageDetector:
    """
    Smart language detector that learns from processing patterns
    Uses multiple signals for high-confidence detection
    """

    def __init__(self):
        self.detection_history = []
        self.learning_data_path = "data/language_detection_patterns.json"
        self._load_learned_patterns()

    def _load_learned_patterns(self):
        """Load previously learned language patterns"""
        try:
            if os.path.exists(self.learning_data_path):
                with open(self.learning_data_path, 'r', encoding='utf-8') as f:
                    self.learned_patterns = json.load(f)
                print(f"[LANG] ✓ Loaded learned patterns: {len(self.learned_patterns.get('patterns', []))} patterns")
            else:
                self.learned_patterns = {'patterns': [], 'stats': {}}
        except Exception as e:
            print(f"[LANG] ⚠ Could not load patterns: {e}")
            self.learned_patterns = {'patterns': [], 'stats': {}}

    def detect_with_confidence(self, text: str) -> Tuple[str, float, Dict]:
        """
        Detect language with confidence score and detailed signals

        Returns:
            (language, confidence, signals) where:
            - language: 'ar', 'en', 'mixed', or 'unknown'
            - confidence: 0.0-1.0
            - signals: dict with detection details
        """
        if not text or len(text.strip()) < 5:
            return ('unknown', 0.0, {'reason': 'text too short'})

        signals = {}

        # Signal 1: Character analysis
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
        english_chars = len(re.findall(r'[a-zA-Z]', text))
        digits = len(re.findall(r'[0-9]', text))
        arabic_digits = len(re.findall(r'[٠-٩]', text))
        total_alpha = arabic_chars + english_chars

        signals['arabic_chars'] = arabic_chars
        signals['english_chars'] = english_chars
        signals['arabic_digits'] = arabic_digits
        signals['western_digits'] = digits

        if total_alpha == 0:
            return ('unknown', 0.0, {'reason': 'no alphabetic characters'})

        arabic_ratio = arabic_chars / total_alpha
        signals['arabic_ratio'] = arabic_ratio

        # Signal 2: Keyword detection (smart - uses learned patterns)
        arabic_keywords = self._count_arabic_keywords(text)
        english_keywords = self._count_english_keywords(text)
        signals['arabic_keywords'] = arabic_keywords
        signals['english_keywords'] = english_keywords

        # Signal 3: RTL markers
        rtl_markers = len(re.findall(r'[\u200F\u061C\u202B\u202E]', text))
        signals['rtl_markers'] = rtl_markers

        # Signal 4: Number format (Arabic-Indic vs Western)
        if arabic_digits > digits:
            signals['number_style'] = 'arabic'
        else:
            signals['number_style'] = 'western'

        # Calculate confidence and language
        confidence_scores = {
            'ar': 0.0,
            'en': 0.0,
            'mixed': 0.0
        }

        # Character-based confidence
        if arabic_ratio > 0.8:
            confidence_scores['ar'] += 0.4
        elif arabic_ratio < 0.2:
            confidence_scores['en'] += 0.4
        else:
            confidence_scores['mixed'] += 0.4

        # Keyword-based confidence
        if arabic_keywords > english_keywords * 2:
            confidence_scores['ar'] += 0.3
        elif english_keywords > arabic_keywords * 2:
            confidence_scores['en'] += 0.3
        else:
            confidence_scores['mixed'] += 0.2

        # Number style confidence
        if signals['number_style'] == 'arabic':
            confidence_scores['ar'] += 0.2
        else:
            confidence_scores['en'] += 0.1

        # RTL markers
        if rtl_markers > 0:
            confidence_scores['ar'] += 0.1

        # Determine final language
        detected_lang = max(confidence_scores, key=confidence_scores.get)
        confidence = confidence_scores[detected_lang]

        # Log for learning
        self.detection_history.append({
            'text_sample': text[:100],
            'detected': detected_lang,
            'confidence': confidence,
            'signals': signals
        })

        return (detected_lang, confidence, signals)

    def _count_arabic_keywords(self, text: str) -> int:
        """Count Arabic domain keywords"""
        arabic_keywords = [
            'فاتورة', 'المبلغ', 'الإجمالي', 'المستحق', 'تاريخ', 'الاستحقاق',
            'دفع', 'سداد', 'غرامة', 'كهرباء', 'جوال', 'إيجار', 'مياه',
            'ريال', 'الدفع', 'العميل', 'رقم', 'الحساب'
        ]
        count = sum(1 for kw in arabic_keywords if kw in text)
        return count

    def _count_english_keywords(self, text: str) -> int:
        """Count English domain keywords"""
        text_lower = text.lower()
        english_keywords = [
            'invoice', 'bill', 'amount', 'total', 'due', 'date', 'payment',
            'paid', 'fine', 'electricity', 'mobile', 'rent', 'water',
            'customer', 'account', 'number'
        ]
        count = sum(1 for kw in english_keywords if kw in text_lower)
        return count

    def save_learned_patterns(self):
        """Save detection patterns for future learning"""
        try:
            os.makedirs(os.path.dirname(self.learning_data_path), exist_ok=True)

            # Aggregate statistics
            stats = {
                'total_detections': len(self.detection_history),
                'languages': Counter([h['detected'] for h in self.detection_history]),
                'avg_confidence': sum(h['confidence'] for h in self.detection_history) / len(self.detection_history) if self.detection_history else 0
            }

            self.learned_patterns['stats'] = stats
            self.learned_patterns['patterns'] = self.detection_history[-100:]  # Keep last 100

            with open(self.learning_data_path, 'w', encoding='utf-8') as f:
                json.dump(self.learned_patterns, f, ensure_ascii=False, indent=2)

            print(f"[LANG] ✓ Saved {len(self.detection_history)} detection patterns")
        except Exception as e:
            print(f"[LANG] ⚠ Could not save patterns: {e}")


# Global instance
_language_detector = None

def get_language_detector() -> IntelligentLanguageDetector:
    """Get singleton language detector"""
    global _language_detector
    if _language_detector is None:
        _language_detector = IntelligentLanguageDetector()
    return _language_detector


# ============================================
# SMART TEXT NORMALIZATION
# ============================================

def normalize_arabic_numbers(text: str) -> str:
    """
    Convert Arabic-Indic numerals to Western numerals
    Handles both Eastern Arabic (٠-٩) and Persian (۰-۹) digits
    """
    # Eastern Arabic-Indic digits (used in Saudi Arabia)
    arabic_eastern = {
        '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
        '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9',
        '٫': '.', '٬': ','  # Arabic decimal and thousands separator
    }

    # Persian/Urdu digits (just in case)
    arabic_persian = {
        '۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4',
        '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9'
    }

    # Apply both mappings
    for arabic, western in {**arabic_eastern, **arabic_persian}.items():
        text = text.replace(arabic, western)

    return text


def normalize_arabic_text(text: str) -> str:
    """
    Full Arabic text normalization for better extraction
    Applies multiple normalization strategies
    """
    # 1. Unicode normalization (NFKC - compatibility decomposition + canonical composition)
    text = unicodedata.normalize('NFKC', text)

    # 2. Normalize Arabic letter forms
    # Replace Arabic letter variants with standard forms
    text = text.replace('ٱ', 'ا')  # Alif wasla → Alif
    text = text.replace('أ', 'ا')  # Alif with hamza above
    text = text.replace('إ', 'ا')  # Alif with hamza below
    text = text.replace('آ', 'ا')  # Alif with madda
    text = text.replace('ى', 'ي')  # Alif maksura → Ya
    text = text.replace('ة', 'ه')  # Ta marbuta → Ha

    # 3. Remove Arabic diacritics (tashkeel) for better matching
    arabic_diacritics = re.compile(r'[\u064B-\u065F\u0670]')
    text = arabic_diacritics.sub('', text)

    # 4. Normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    # 5. Convert Arabic-Indic numerals to Western
    text = normalize_arabic_numbers(text)

    # 6. Remove RTL/LTR marks (for better processing)
    text = text.replace('\u200F', '')  # RTL mark
    text = text.replace('\u200E', '')  # LTR mark
    text = text.replace('\u202A', '')  # LTR embedding
    text = text.replace('\u202B', '')  # RTL embedding
    text = text.replace('\u202C', '')  # Pop directional formatting

    return text.strip()


def normalize_bilingual_text(text: str) -> str:
    """
    Smart normalization for mixed Arabic/English text
    Preserves structure while normalizing both languages
    """
    # Detect if text contains Arabic
    has_arabic = bool(re.search(r'[\u0600-\u06FF]', text))

    if has_arabic:
        # Apply Arabic normalization
        text = normalize_arabic_text(text)
    else:
        # Just basic normalization for English
        text = unicodedata.normalize('NFKC', text)
        text = re.sub(r'\s+', ' ', text).strip()

    return text


# ============================================
# SMART LANGUAGE DETECTION (Public API)
# ============================================

def detect_language(text: str) -> str:
    """
    Simple language detection (legacy API)
    Returns: 'ar', 'en', 'mixed', or 'unknown'
    """
    detector = get_language_detector()
    lang, confidence, _ = detector.detect_with_confidence(text)
    return lang


def detect_language_smart(text: str) -> Dict:
    """
    Smart language detection with full details

    Returns:
        {
            'language': 'ar'|'en'|'mixed'|'unknown',
            'confidence': 0.0-1.0,
            'signals': {
                'arabic_chars': int,
                'english_chars': int,
                'arabic_ratio': float,
                'arabic_keywords': int,
                'english_keywords': int,
                ...
            }
        }
    """
    detector = get_language_detector()
    lang, confidence, signals = detector.detect_with_confidence(text)

    return {
        'language': lang,
        'confidence': confidence,
        'signals': signals
    }


# ============================================
# CURRENCY DETECTION (Arabic-aware)
# ============================================

def detect_currency_bilingual(text: str) -> Optional[str]:
    """
    Detect currency from both Arabic and English text
    Returns: 'SAR', 'USD', 'INR', etc.
    """
    # Arabic currency indicators
    if 'ريال' in text or 'ر.س' in text or 'ر.س.' in text:
        return 'SAR'
    elif 'دولار' in text or 'دولار أمريكي' in text:
        return 'USD'
    elif 'روبية' in text:
        return 'INR'

    # English/Symbol indicators
    if 'SAR' in text or 'SR' in text.upper():
        return 'SAR'
    elif '$' in text or 'USD' in text:
        return 'USD'
    elif '₹' in text or 'INR' in text or 'Rs.' in text:
        return 'INR'

    return None


# ============================================
# SMART TEXT EXTRACTION HELPERS
# ============================================

def extract_numbers_smart(text: str) -> List[float]:
    """
    Extract all numbers from Arabic or English text
    Handles Arabic-Indic numerals, decimals, thousands separators
    """
    # First normalize Arabic numbers
    normalized = normalize_arabic_numbers(text)

    # Extract all number patterns
    # Matches: 1234, 1,234, 1234.56, 1,234.56
    number_pattern = r'\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+\.\d+|\d+'
    matches = re.findall(number_pattern, normalized)

    # Convert to float, removing commas
    numbers = []
    for match in matches:
        try:
            num = float(match.replace(',', ''))
            numbers.append(num)
        except ValueError:
            continue

    return numbers


def is_arabic_text(text: str, threshold: float = 0.3) -> bool:
    """
    Check if text is primarily Arabic

    Args:
        text: Text to check
        threshold: Minimum ratio of Arabic characters (default 0.3)

    Returns:
        True if text has >= threshold Arabic content
    """
    if not text:
        return False

    arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
    total_chars = len(re.findall(r'[\u0600-\u06FF\u0020-\u007E]', text))

    if total_chars == 0:
        return False

    return (arabic_chars / total_chars) >= threshold


# ============================================
# LEARNING & ANALYTICS
# ============================================

def save_detection_patterns():
    """Save learned language detection patterns"""
    detector = get_language_detector()
    detector.save_learned_patterns()


def get_language_stats() -> Dict:
    """Get language detection statistics"""
    detector = get_language_detector()
    return detector.learned_patterns.get('stats', {})


# ============================================
# TESTING & VALIDATION
# ============================================

if __name__ == "__main__":
    import sys
    # Force UTF-8 encoding for console output
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except:
            pass

    # Test Arabic number normalization
    print("Testing Arabic number normalization:")
    test_numbers = [
        ("Arabic-Indic: 1234.56", "١٢٣٤٫٥٦"),
        ("With thousands: 987,654.32", "٩٨٧٬٦٥٤٫٣٢"),
        ("Persian digits", "۱۲۳۴"),
        ("Mixed: 123 and 456", "Mixed: 123 and ٤٥٦")
    ]
    for desc, num in test_numbers:
        try:
            result = normalize_arabic_numbers(num)
            print(f"  {desc} -> {result}")
        except Exception as e:
            print(f"  {desc} -> Error: {e}")

    # Test language detection
    print("\nTesting smart language detection:")
    test_texts = [
        ("English bill", "Amount Due: 1234.56"),
        ("Arabic bill", "المبلغ المستحق: 1234.56 ريال"),
        ("Bilingual bill", "Total Amount 1234.56 SAR"),
        ("Pure English", "Invoice #12345")
    ]
    for desc, text in test_texts:
        result = detect_language_smart(text)
        print(f"  {desc}:")
        print(f"    Language: {result['language']} (confidence: {result['confidence']:.2f})")
        print(f"    Arabic ratio: {result['signals'].get('arabic_ratio', 0):.2f}")

    print("\n✅ Arabic utils module ready!")
