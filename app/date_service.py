# app/date_service.py - Simple and efficient date service
from datetime import datetime
from typing import Optional

def get_current_date() -> dict:
    """
    Get current date with source tracking
    Simple, efficient, and reliable
    """
    # Check for admin override (testing)
    override_date = _get_admin_override()
    if override_date:
        return {
            'date': override_date,
            'source': 'admin_override',
            'is_override': True
        }

    # Use system date (production)
    current_date = datetime.now()
    return {
        'date': current_date.strftime('%Y-%m-%d'),
        'source': 'system',
        'is_override': False
    }

def _get_admin_override() -> Optional[str]:
    """Check for admin date override in config"""
    try:
        from app.rules import load_rules
        rules = load_rules()
        override = rules.get("date_validation_rules", {}).get("admin_override_date")
        return override
    except:
        return None

def calculate_age_days(date_str: str) -> Optional[int]:
    """Calculate how many days old a date is"""
    if not date_str:
        return None

    try:
        current = get_current_date()['date']
        current_dt = datetime.strptime(current, '%Y-%m-%d')
        date_dt = datetime.strptime(date_str, '%Y-%m-%d')
        return (current_dt - date_dt).days
    except:
        return None