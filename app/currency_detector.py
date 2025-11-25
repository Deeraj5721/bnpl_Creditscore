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
        "patterns": [r"ر\.س\s*[\d,]+\.?\d*", r"SAR\s*[\d,]+\.?\d*", r"SR\s*[\d,]+\.?\d*", r"ريال\s*[\d,]+\.?\d*"],
        "rate": 0.27,  # 1 SAR = 0.27 USD (approximate)
        "regions": ["SA", "Saudi Arabia", "KSA", "Saudi", "المملكة العربية السعودية"]
    }
}


def detect_currency_from_text(text: str) -> Dict[str, any]:
    """
    Detect currency from document text
    Returns: {currency_code, confidence, symbols_found, region}
    """
    text_upper = text.upper()
    currency_matches = {}

    # Check for each currency
    for currency_code, currency_info in CURRENCY_DATABASE.items():
        score = 0
        found_symbols = []

        # Check for symbols and keywords
        for symbol in currency_info["symbols"]:
            if symbol.upper() in text_upper:
                score += 2
                found_symbols.append(symbol)

        # Check for patterns (amounts with currency symbols)
        for pattern in currency_info["patterns"]:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                score += len(matches) * 3  # Higher weight for amount patterns
                found_symbols.extend(matches[:3])  # Limit to first 3 matches

        # Check for regions mentioned
        for region in currency_info["regions"]:
            if region.upper() in text_upper:
                score += 1

        if score > 0:
            currency_matches[currency_code] = {
                "score": score,
                "symbols_found": found_symbols[:5],  # Limit symbols
                "confidence": min(score * 10, 100)  # Cap confidence at 100%
            }

    # Return best match
    if currency_matches:
        best_currency = max(currency_matches.items(), key=lambda x: x[1]["score"])
        currency_code = best_currency[0]
        match_info = best_currency[1]

        return {
            "currency_code": currency_code,
            "confidence": match_info["confidence"],
            "symbols_found": match_info["symbols_found"],
            "exchange_rate": CURRENCY_DATABASE[currency_code]["rate"],
            "detected_from": "text_analysis"
        }
    else:
        # Default to USD if no currency detected
        return {
            "currency_code": "USD",
            "confidence": 0,
            "symbols_found": [],
            "exchange_rate": 1.0,
            "detected_from": "default"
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


def get_currency_symbol(currency_code: str) -> str:
    """Get the primary currency symbol for a given currency code"""
    currency_info = CURRENCY_DATABASE.get(currency_code, CURRENCY_DATABASE["USD"])
    symbols = currency_info.get("symbols", ["$"])
    # Return the first symbol (usually the native symbol)
    return symbols[0] if symbols else "$"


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