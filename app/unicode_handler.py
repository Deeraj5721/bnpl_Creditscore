"""
Unicode Handler - Safe printing and text processing for international symbols
Handles: ₹ (Rupee), € (Euro), £ (Pound), ¥ (Yen), $ (Dollar), etc.
"""
import sys
import unicodedata


def safe_print(text, fallback_encoding='ascii', errors='replace'):
    """
    Safely print text with Unicode symbols - no crashes on any console

    Args:
        text: Text to print (may contain ₹, €, £, ¥, etc.)
        fallback_encoding: Encoding to use if UTF-8 fails
        errors: How to handle encoding errors ('replace', 'ignore', 'strict')
    """
    try:
        print(text)
    except UnicodeEncodeError:
        # Fallback: replace Unicode symbols with ASCII equivalents
        try:
            safe_text = text.encode(fallback_encoding, errors=errors).decode(fallback_encoding)
            print(safe_text)
        except Exception:
            # Final fallback: remove all non-ASCII
            print(''.join(c if ord(c) < 128 else '?' for c in text))


def normalize_currency_symbol(text):
    """
    Normalize Unicode currency symbols to ASCII representations
    Useful for ML models that may struggle with Unicode

    Examples:
        ₹1000 → INR 1000
        €500 → EUR 500
        £300 → GBP 300
    """
    replacements = {
        '₹': 'INR ',
        '€': 'EUR ',
        '£': 'GBP ',
        '¥': 'JPY ',
        '$': 'USD ',
        '₩': 'KRW ',
        '₪': 'ILS ',
        '₱': 'PHP ',
        '฿': 'THB ',
    }

    for symbol, replacement in replacements.items():
        text = text.replace(symbol, replacement)

    return text


def remove_unicode_symbols(text):
    """
    Remove all Unicode symbols, keep only ASCII
    Use this for strict ASCII-only environments
    """
    return ''.join(c for c in text if ord(c) < 128)


def contains_unicode(text):
    """Check if text contains any Unicode (non-ASCII) characters"""
    return any(ord(c) >= 128 for c in text)


def get_unicode_info(char):
    """Get detailed information about a Unicode character"""
    try:
        return {
            'character': char,
            'name': unicodedata.name(char, 'UNKNOWN'),
            'codepoint': f'U+{ord(char):04X}',
            'category': unicodedata.category(char),
            'decimal': ord(char)
        }
    except Exception as e:
        return {'character': char, 'error': str(e)}


def safe_format_currency(amount, currency='INR', symbol='₹'):
    """
    Safely format currency with fallback to ASCII

    Args:
        amount: Numeric amount
        currency: Currency code (INR, USD, EUR, etc.)
        symbol: Unicode symbol (₹, $, €, etc.)

    Returns:
        Formatted string with symbol if possible, otherwise code
    """
    try:
        # Try with Unicode symbol
        formatted = f"{symbol}{amount:,.2f}"
        # Test if it can be encoded
        formatted.encode(sys.stdout.encoding or 'utf-8')
        return formatted
    except (UnicodeEncodeError, AttributeError):
        # Fallback to ASCII currency code
        return f"{currency} {amount:,.2f}"


def sanitize_for_ml(text):
    """
    Prepare text for ML processing - keeps meaning but removes encoding issues

    Strategy:
    1. Keep Unicode for actual ML processing (models handle it fine)
    2. Only normalize for display/logging
    """
    # ML models (TF-IDF, transformers) handle Unicode perfectly
    # No need to sanitize for ML - only for console output
    return text


def sanitize_for_display(text):
    """
    Prepare text for console display - removes encoding issues
    """
    return normalize_currency_symbol(text)


# Test function
if __name__ == "__main__":
    print("Testing Unicode Handler...")
    print("=" * 50)

    test_strings = [
        "Total Amount: ₹1,500.00",
        "Payment: €500.00",
        "Balance: £300.50",
        "Fee: ¥10,000",
        "Late Fee: ₹100.00 charged",
        "विलंब शुल्क: ₹100.00 (Hindi text with Rupee)",
    ]

    for test in test_strings:
        print(f"\nOriginal: {test}")
        safe_print(f"  Safe print: {test}")
        print(f"  Normalized: {normalize_currency_symbol(test)}")
        print(f"  Has Unicode: {contains_unicode(test)}")
        print(f"  ASCII only: {remove_unicode_symbols(test)}")

    print("\n" + "=" * 50)
    print("Testing currency formatting...")
    safe_print(safe_format_currency(1500.50, 'INR', '₹'))
    safe_print(safe_format_currency(500.00, 'EUR', '€'))
    safe_print(safe_format_currency(300.50, 'GBP', '£'))

    print("\n" + "=" * 50)
    print("Unicode character info:")
    for char in ['₹', '€', '£']:
        info = get_unicode_info(char)
        print(f"{info['character']} - {info['name']} ({info['codepoint']})")
