# app/currency_detector.py
"""
Global Currency Detection and Normalization for BNPL API
"""
import re
from typing import Dict, Tuple, Optional

# Global currency mappings with symbols, codes, and exchange rates (relative to USD)
CURRENCY_DATABASE = {
    # Major currencies with symbols and patterns
    "USD": {
        "symbols": ["$", "US$", "USD", "US Dollar", "Dollar"],
        "patterns": [r"\$\s*[\d,]+\.?\d*", r"USD\s*[\d,]+\.?\d*", r"US\$\s*[\d,]+\.?\d*"],
        "rate": 1.0,  # Base currency
        "regions": ["US", "USA", "United States"]
    },
    "INR": {
        "symbols": ["₹", "Rs", "Rs.", "INR", "Rupee", "Rupees"],
        "patterns": [r"₹\s*[\d,]+\.?\d*", r"Rs\.?\s*[\d,]+\.?\d*", r"INR\s*[\d,]+\.?\d*"],
        "rate": 0.012,  # 1 INR = 0.012 USD (approximate)
        "regions": ["IN", "India", "IND"]
    },
    "EUR": {
        "symbols": ["€", "EUR", "Euro", "Euros"],
        "patterns": [r"€\s*[\d,]+\.?\d*", r"EUR\s*[\d,]+\.?\d*"],
        "rate": 1.08,  # 1 EUR = 1.08 USD (approximate)
        "regions": ["EU", "Europe", "DE", "FR", "IT", "ES"]
    },
    "GBP": {
        "symbols": ["£", "GBP", "Pound", "Pounds"],
        "patterns": [r"£\s*[\d,]+\.?\d*", r"GBP\s*[\d,]+\.?\d*"],
        "rate": 1.25,  # 1 GBP = 1.25 USD (approximate)
        "regions": ["UK", "GB", "United Kingdom", "Britain"]
    },
    "JPY": {
        "symbols": ["¥", "JPY", "Yen"],
        "patterns": [r"¥\s*[\d,]+\.?\d*", r"JPY\s*[\d,]+\.?\d*"],
        "rate": 0.0067,  # 1 JPY = 0.0067 USD (approximate)
        "regions": ["JP", "Japan", "JPN"]
    },
    "CAD": {
        "symbols": ["C$", "CAD", "Canadian Dollar"],
        "patterns": [r"C\$\s*[\d,]+\.?\d*", r"CAD\s*[\d,]+\.?\d*"],
        "rate": 0.74,  # 1 CAD = 0.74 USD (approximate)
        "regions": ["CA", "Canada", "CAN"]
    },
    "AUD": {
        "symbols": ["A$", "AUD", "Australian Dollar"],
        "patterns": [r"A\$\s*[\d,]+\.?\d*", r"AUD\s*[\d,]+\.?\d*"],
        "rate": 0.66,  # 1 AUD = 0.66 USD (approximate)
        "regions": ["AU", "Australia", "AUS"]
    },
    "CHF": {
        "symbols": ["CHF", "Swiss Franc"],
        "patterns": [r"CHF\s*[\d,]+\.?\d*"],
        "rate": 1.09,  # 1 CHF = 1.09 USD (approximate)
        "regions": ["CH", "Switzerland"]
    },
    "CNY": {
        "symbols": ["¥", "CNY", "Yuan", "RMB"],
        "patterns": [r"CNY\s*[\d,]+\.?\d*", r"RMB\s*[\d,]+\.?\d*"],
        "rate": 0.14,  # 1 CNY = 0.14 USD (approximate)
        "regions": ["CN", "China", "CHN"]
    },
    "BRL": {
        "symbols": ["R$", "BRL", "Real"],
        "patterns": [r"R\$\s*[\d,]+\.?\d*", r"BRL\s*[\d,]+\.?\d*"],
        "rate": 0.20,  # 1 BRL = 0.20 USD (approximate)
        "regions": ["BR", "Brazil", "BRA"]
    },
    "MXN": {
        "symbols": ["MX$", "MXN", "Peso"],
        "patterns": [r"MX\$\s*[\d,]+\.?\d*", r"MXN\s*[\d,]+\.?\d*"],
        "rate": 0.059,  # 1 MXN = 0.059 USD (approximate)
        "regions": ["MX", "Mexico", "MEX"]
    },
    "SGD": {
        "symbols": ["S$", "SGD", "Singapore Dollar"],
        "patterns": [r"S\$\s*[\d,]+\.?\d*", r"SGD\s*[\d,]+\.?\d*"],
        "rate": 0.74,  # 1 SGD = 0.74 USD (approximate)
        "regions": ["SG", "Singapore"]
    },
    "SAR": {
        "symbols": ["ر.س", "ريال", "SAR", "SR", "Riyal", "Riyals", "Saudi Riyal"],
        # More flexible patterns - amount can come before or after symbol
        "patterns": [
            r"ر\.س\s*[\d,]+\.?\d*",           # ر.س 150.00
            r"[\d,]+\.?\d*\s*ر\.س",           # 150.00 ر.س
            r"SAR\s*[\d,]+\.?\d*",            # SAR 150.00
            r"[\d,]+\.?\d*\s*SAR",            # 150.00 SAR
            r"SR\s*[\d,]+\.?\d*",             # SR 150.00
            r"ريال\s*[\d,]+\.?\d*",           # ريال 150.00
            r"[\d,]+\.?\d*\s*ريال",           # 150.00 ريال
        ],
        "rate": 0.27,  # 1 SAR = 0.27 USD (approximate)
        "regions": ["SA", "Saudi Arabia", "KSA", "Saudi", "المملكة العربية السعودية"]
    }
}


def detect_currency_from_text(text: str) -> Dict[str, any]:
    """
    Detect currency from document text
    Returns: {currency_code, confidence, symbols_found, region}

    IMPROVED: Better detection logic that:
    1. Prioritizes explicit currency symbols found in amounts
    2. Requires pattern matches (not just keyword matches) for higher confidence
    3. Handles Arabic documents properly
    """
    text_upper = text.upper()
    currency_matches = {}

    # FIRST: Check if document contains Arabic text (strong indicator for SAR)
    has_arabic = bool(re.search(r'[\u0600-\u06FF]', text))  # Arabic Unicode range
    if has_arabic:
        print(f"DEBUG Currency: Arabic text detected in document")

    # Check for each currency
    for currency_code, currency_info in CURRENCY_DATABASE.items():
        score = 0
        found_symbols = []
        has_pattern_match = False  # Track if we found actual currency patterns in amounts

        # Check for patterns FIRST (amounts with currency symbols) - MOST RELIABLE
        for pattern in currency_info["patterns"]:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                has_pattern_match = True
                score += len(matches) * 5  # Higher weight for amount patterns
                found_symbols.extend(matches[:3])  # Limit to first 3 matches

        # Check for standalone symbols/keywords
        for symbol in currency_info["symbols"]:
            if symbol in text:
                # Arabic symbols get high score if found
                if symbol in ["ر.س", "ريال"]:
                    score += 10  # High score for Arabic currency symbols
                    if symbol not in found_symbols:
                        found_symbols.append(symbol)
                elif symbol in ["₹", "$", "€", "£", "¥"]:
                    score += 3  # Common symbols
                    if symbol not in found_symbols:
                        found_symbols.append(symbol)
            elif symbol.upper() in text_upper:
                score += 1  # Keyword matches (SAR, USD, etc.)
                if symbol not in found_symbols:
                    found_symbols.append(symbol)

        # Check for regions mentioned
        for region in currency_info["regions"]:
            if region.upper() in text_upper or region in text:
                score += 2  # Region matches

        # BONUS: If Arabic text detected and this is SAR, give extra weight
        if has_arabic and currency_code == "SAR":
            score += 15  # Strong bonus for Arabic documents
            if "ر.س" not in found_symbols:
                found_symbols.append("ر.س")

        # Only include if we have meaningful matches
        # Require either a pattern match OR a score >= 5 (to avoid false positives)
        if score > 0 and (has_pattern_match or score >= 5):
            currency_matches[currency_code] = {
                "score": score,
                "symbols_found": found_symbols[:5],  # Limit symbols
                "confidence": min(score * 5, 100),  # Adjusted confidence calculation
                "has_pattern_match": has_pattern_match
            }

    # Return best match - prefer currencies with actual pattern matches
    if currency_matches:
        # Sort by: 1) has_pattern_match (True first), 2) score (descending)
        sorted_currencies = sorted(
            currency_matches.items(),
            key=lambda x: (x[1].get("has_pattern_match", False), x[1]["score"]),
            reverse=True
        )
        best_currency = sorted_currencies[0]
        currency_code = best_currency[0]
        match_info = best_currency[1]

        # Determine the best symbol to use based on what was found in the document
        symbols_found = match_info["symbols_found"]
        best_symbol = None

        # Note: has_arabic is already defined at function level (checks original text)

        if symbols_found:
            # Try to find a clean symbol (not a full amount string)
            # Priority: Arabic symbols first if Arabic text detected, then other symbols
            if has_arabic:
                # For Arabic documents, prioritize Arabic currency symbols
                arabic_priority = ["ر.س", "ريال"]
                for arabic_sym in arabic_priority:
                    for sym in symbols_found:
                        if arabic_sym in str(sym):
                            best_symbol = arabic_sym
                            break
                    if best_symbol:
                        break

            # If no Arabic symbol found (or not Arabic doc), check other symbols
            if not best_symbol:
                for sym in symbols_found:
                    sym_str = str(sym)
                    # Check for known currency symbols (preserve them exactly)
                    known_symbols = ["ر.س", "ريال", "₹", "$", "€", "£", "¥", "SAR", "SR", "USD", "Rs.", "Rs", "INR"]
                    for known in known_symbols:
                        if known in sym_str:
                            best_symbol = known
                            break
                    if best_symbol:
                        break

                    # Extract just the currency symbol from amount strings like "₹1500" or "SAR 100"
                    # Keep dots for currency symbols like Rs. and ر.س
                    clean_sym = re.sub(r'[\d,\s]+', '', sym_str).strip()
                    # Remove trailing dots only if not a known pattern
                    if clean_sym.endswith('..'):
                        clean_sym = clean_sym[:-1]
                    if clean_sym and len(clean_sym) <= 10:
                        best_symbol = clean_sym
                        break

            # If no clean symbol found, use the first one
            if not best_symbol and symbols_found:
                first_sym = str(symbols_found[0])
                clean_sym = re.sub(r'[\d,\s]+', '', first_sym).strip()
                if clean_sym:
                    best_symbol = clean_sym

        return {
            "currency_code": currency_code,
            "confidence": match_info["confidence"],
            "symbols_found": match_info["symbols_found"],
            "best_symbol": best_symbol,  # The actual symbol found in document
            "exchange_rate": CURRENCY_DATABASE[currency_code]["rate"],
            "detected_from": "text_analysis"
        }
    else:
        # Default - no currency detected, will use fallback in main.py
        return {
            "currency_code": None,  # Let main.py decide default
            "confidence": 0,
            "symbols_found": [],
            "best_symbol": None,
            "exchange_rate": 1.0,
            "detected_from": "none_detected"
        }


def extract_amounts_with_currency(text: str) -> list:
    """
    Extract amounts with their detected currencies
    Returns: [(amount, currency_code), ...]
    """
    amounts_found = []

    for currency_code, currency_info in CURRENCY_DATABASE.items():
        for pattern in currency_info["patterns"]:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                # Extract numeric value
                numeric_match = re.search(r'[\d,]+\.?\d*', match)
                if numeric_match:
                    amount_str = numeric_match.group().replace(',', '')
                    try:
                        amount = float(amount_str)
                        amounts_found.append((amount, currency_code))
                    except ValueError:
                        continue

    return amounts_found


def normalize_amount_to_usd(amount: float, currency_code: str) -> float:
    """
    Convert amount from local currency to USD for ML model
    """
    if currency_code in CURRENCY_DATABASE:
        exchange_rate = CURRENCY_DATABASE[currency_code]["rate"]
        return amount * exchange_rate
    else:
        # Unknown currency, assume USD
        return amount


def get_regional_income_threshold(currency_code: str) -> Dict[str, float]:
    """
    Get region-appropriate income thresholds based on currency
    """
    regional_thresholds = {
        "USD": {"min_income": 25000, "good_income": 75000},
        "INR": {"min_income": 300000, "good_income": 1200000},  # ~3.6k USD, ~14.4k USD
        "EUR": {"min_income": 20000, "good_income": 60000},
        "GBP": {"min_income": 18000, "good_income": 50000},
        "JPY": {"min_income": 3000000, "good_income": 8000000},  # ~20k USD, ~53k USD
        "CAD": {"min_income": 30000, "good_income": 80000},
        "AUD": {"min_income": 35000, "good_income": 90000},
        "CNY": {"min_income": 150000, "good_income": 500000},  # ~21k USD, ~70k USD
        "BRL": {"min_income": 120000, "good_income": 400000},  # ~24k USD, ~80k USD
        "MXN": {"min_income": 400000, "good_income": 1200000},  # ~23k USD, ~70k USD
        "SAR": {"min_income": 90000, "good_income": 280000}  # ~24k USD, ~74k USD
    }

    return regional_thresholds.get(currency_code, regional_thresholds["USD"])


def get_currency_info(currency_code: str) -> Dict:
    """Get detailed currency information"""
    return CURRENCY_DATABASE.get(currency_code, CURRENCY_DATABASE["USD"])


def get_currency_symbol(currency_code: str, detected_symbol: str = None) -> str:
    """
    Get the currency symbol for a given currency code

    Args:
        currency_code: The detected currency code (e.g., "SAR", "INR")
        detected_symbol: The actual symbol found in the document (optional)

    Returns:
        The most appropriate symbol to display:
        - If detected_symbol is provided and valid, use it
        - Otherwise, use a sensible default for the currency
    """
    # If we detected a specific symbol in the document, use it
    if detected_symbol:
        # Clean up the detected symbol
        detected_symbol = detected_symbol.strip()
        if detected_symbol and len(detected_symbol) <= 10:  # Reasonable length
            # Add space after symbol if it doesn't end with space and is alphabetic
            if detected_symbol[-1].isalpha() or detected_symbol in ["ر.س", "ريال"]:
                return detected_symbol + " "
            return detected_symbol

    # Fallback to default symbols based on currency code
    default_symbols = {
        "USD": "$",
        "INR": "₹",
        "EUR": "€",
        "GBP": "£",
        "JPY": "¥",
        "CAD": "C$",
        "AUD": "A$",
        "CHF": "CHF ",
        "CNY": "¥",
        "BRL": "R$",
        "MXN": "MX$",
        "SGD": "S$",
        "SAR": "ر.س ",  # Use Arabic symbol for SAR
    }

    return default_symbols.get(currency_code, currency_code + " ")


def detect_and_normalize_currency(text: str, amounts: Dict, currency_settings: Dict = None) -> Dict:
    """
    Main function to detect currency and normalize amounts
    Can use fixed currency for production efficiency
    Returns enhanced amounts dict with currency info
    """
    if currency_settings is None:
        currency_settings = {"auto_detect": True, "fixed_currency": "USD", "skip_normalization": False}

    # Check if using fixed currency (production mode)
    if not currency_settings.get("auto_detect", True):
        # Use fixed currency - faster for production
        currency_code = currency_settings.get("fixed_currency", "USD")
        currency_detection = {
            "currency_code": currency_code,
            "confidence": 100,
            "symbols_found": [],
            "exchange_rate": CURRENCY_DATABASE.get(currency_code, CURRENCY_DATABASE["USD"])["rate"],
            "detected_from": "fixed_configuration"
        }
    else:
        # Auto-detect currency from text
        currency_detection = detect_currency_from_text(text)
        currency_code = currency_detection["currency_code"]

    # Skip normalization if requested (when all data is in same currency)
    if currency_settings.get("skip_normalization", False):
        # Return amounts as-is, just add currency info
        normalized_amounts = amounts.copy()
        normalized_amounts.update({
            "currency_info": currency_detection,
            "currency_code": currency_code,
            "normalization_skipped": True
        })
        return normalized_amounts

    # Normalize amounts to USD for ML model
    normalized_amounts = {}
    for key, amount in amounts.items():
        if isinstance(amount, (int, float)) and amount > 0:
            normalized_amounts[key] = normalize_amount_to_usd(amount, currency_code)
            normalized_amounts[f"{key}_original"] = amount
        else:
            normalized_amounts[key] = amount

    # Add currency metadata
    normalized_amounts.update({
        "currency_info": currency_detection,
        "regional_thresholds": get_regional_income_threshold(currency_code),
        "currency_code": currency_code,
        "exchange_rate_used": currency_detection["exchange_rate"]
    })

    return normalized_amounts