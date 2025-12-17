"""
REALISTIC SYNTHETIC DATA GENERATOR FOR BNPL MICROSERVICE
Generates realistic bills, receipts, and training data for ML models.

Usage:
    python tools/generate_realistic_data.py

Output:
    - data/synthetic_users/user_XXX/  (bill and receipt files)
    - data/synthetic_training.csv     (labeled training data)
    - data/synthetic_profiles.json    (user profiles with ground truth)
"""

import os
import sys
import json
import random
import csv
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import hashlib

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    "NUM_USERS": 500,
    "MONTHS_OF_HISTORY": 12,
    "BILL_TYPES": ["electricity", "mobile", "water", "gas"],
    "INCLUDE_OCR_ERRORS": True,
    "INCLUDE_ARABIC_BILLS": True,
    "OCR_ERROR_RATE": 0.05,  # 5% chance of OCR error per field
    "OUTPUT_DIR": "data/synthetic_users",
    "TRAINING_CSV": "data/synthetic_training.csv",
    "PROFILES_JSON": "data/synthetic_profiles.json",
}

# ============================================================================
# USER BEHAVIOR PROFILES
# ============================================================================

BEHAVIOR_PROFILES = {
    "excellent": {
        "weight": 0.30,  # 30% of users
        "payment_timing": (-10, -3),  # 3-10 days early
        "late_probability": 0.02,  # 2% chance of late payment
        "fine_probability": 0.01,
        "credit_label": "excellent",
    },
    "good": {
        "weight": 0.40,  # 40% of users
        "payment_timing": (-5, 2),  # 5 days early to 2 days late
        "late_probability": 0.10,  # 10% chance
        "fine_probability": 0.05,
        "credit_label": "good",
    },
    "average": {
        "weight": 0.20,  # 20% of users
        "payment_timing": (-2, 7),  # 2 days early to 7 days late
        "late_probability": 0.30,  # 30% chance
        "fine_probability": 0.15,
        "credit_label": "average",
    },
    "poor": {
        "weight": 0.10,  # 10% of users
        "payment_timing": (3, 30),  # 3-30 days late
        "late_probability": 0.70,  # 70% chance
        "fine_probability": 0.50,
        "credit_label": "poor",
    },
}

# ============================================================================
# BILL TEMPLATES - INDIAN PROVIDERS
# ============================================================================

ELECTRICITY_PROVIDERS = [
    {"name": "BESCOM", "region": "Karnataka", "format": "bescom"},
    {"name": "TANGEDCO", "region": "Tamil Nadu", "format": "tangedco"},
    {"name": "MSEDCL", "region": "Maharashtra", "format": "msedcl"},
    {"name": "UPPCL", "region": "Uttar Pradesh", "format": "uppcl"},
    {"name": "WBSEDCL", "region": "West Bengal", "format": "wbsedcl"},
]

MOBILE_PROVIDERS = [
    {"name": "Airtel", "format": "airtel"},
    {"name": "Jio", "format": "jio"},
    {"name": "Vi (Vodafone Idea)", "format": "vi"},
    {"name": "BSNL", "format": "bsnl"},
]

WATER_PROVIDERS = [
    {"name": "BWSSB", "region": "Bangalore"},
    {"name": "Chennai Metro Water", "region": "Chennai"},
    {"name": "Delhi Jal Board", "region": "Delhi"},
    {"name": "Municipal Corporation", "region": "Generic"},
]

GAS_PROVIDERS = [
    {"name": "Indane Gas", "format": "indane"},
    {"name": "HP Gas", "format": "hp"},
    {"name": "Bharat Gas", "format": "bharat"},
    {"name": "Mahanagar Gas", "format": "mgl"},
]

# Arabic providers (Saudi)
ARABIC_PROVIDERS = {
    "electricity": [
        {"name": "الشركة السعودية للكهرباء", "name_en": "Saudi Electricity Company (SEC)"},
    ],
    "mobile": [
        {"name": "شركة الاتصالات السعودية", "name_en": "STC"},
        {"name": "موبايلي", "name_en": "Mobily"},
        {"name": "زين", "name_en": "Zain"},
    ],
    "water": [
        {"name": "شركة المياه الوطنية", "name_en": "National Water Company (NWC)"},
    ],
}

# ============================================================================
# DATE FORMAT VARIATIONS
# ============================================================================

DATE_FORMATS = [
    "%d-%m-%Y",      # 15-04-2025
    "%d/%m/%Y",      # 15/04/2025
    "%d %b %Y",      # 15 Apr 2025
    "%d-%b-%Y",      # 15-Apr-2025
    "%B %d, %Y",     # April 15, 2025
    "%d.%m.%Y",      # 15.04.2025
    "%Y-%m-%d",      # 2025-04-15
]

# ============================================================================
# OCR ERROR SIMULATION
# ============================================================================

OCR_REPLACEMENTS = {
    "0": ["O", "o", "Q"],
    "1": ["l", "I", "|", "i"],
    "5": ["S", "s"],
    "8": ["B"],
    "6": ["G", "b"],
    "9": ["g", "q"],
    "2": ["Z", "z"],
    ".": [",", " "],
    "-": ["_", "—", "–"],
}


def apply_ocr_error(text: str, error_rate: float = 0.05) -> str:
    """Simulate OCR errors in text"""
    if not CONFIG["INCLUDE_OCR_ERRORS"]:
        return text

    result = []
    for char in text:
        if random.random() < error_rate and char in OCR_REPLACEMENTS:
            result.append(random.choice(OCR_REPLACEMENTS[char]))
        else:
            result.append(char)
    return "".join(result)


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class UserProfile:
    user_id: str
    name: str
    behavior: str
    region: str
    primary_bill_type: str
    credit_label: str
    total_bills: int = 0
    late_payments: int = 0
    on_time_payments: int = 0
    total_fines: float = 0.0


@dataclass
class BillRecord:
    user_id: str
    bill_type: str
    provider: str
    bill_date: datetime
    due_date: datetime
    amount: float
    units: Optional[float] = None
    consumer_number: str = ""
    filename: str = ""


@dataclass
class ReceiptRecord:
    user_id: str
    bill_type: str
    payment_date: datetime
    amount_paid: float
    original_amount: float
    fine_amount: float = 0.0
    transaction_id: str = ""
    payment_method: str = "UPI"
    filename: str = ""


@dataclass
class TrainingRecord:
    user_id: str
    bill_type: str
    amount: float
    due_date: str
    payment_date: str
    days_late: int
    has_fine: bool
    fine_amount: float
    credit_label: str
    payment_status: str  # on_time, late


# ============================================================================
# BILL GENERATORS
# ============================================================================

class BillGenerator:
    """Generates realistic bill content"""

    def __init__(self):
        self.consumer_numbers = {}

    def get_consumer_number(self, user_id: str, bill_type: str) -> str:
        """Get or create consistent consumer number for user"""
        key = f"{user_id}_{bill_type}"
        if key not in self.consumer_numbers:
            prefix = {"electricity": "ELEC", "mobile": "MOB", "water": "WAT", "gas": "GAS"}
            self.consumer_numbers[key] = f"{prefix.get(bill_type, 'BILL')}{random.randint(100000, 999999)}"
        return self.consumer_numbers[key]

    def generate_amount(self, bill_type: str, month: int) -> Tuple[float, Optional[float]]:
        """Generate realistic bill amount with seasonal variation"""
        base_amounts = {
            "electricity": (800, 2500),
            "mobile": (299, 999),
            "water": (200, 800),
            "gas": (400, 1200),
        }

        min_amt, max_amt = base_amounts.get(bill_type, (500, 1500))
        amount = random.uniform(min_amt, max_amt)

        # Seasonal variation for electricity (higher in summer)
        if bill_type == "electricity" and month in [4, 5, 6]:  # Apr-Jun
            amount *= random.uniform(1.2, 1.5)

        # Random monthly variation (±15%)
        amount *= random.uniform(0.85, 1.15)

        # Calculate units for electricity/water
        units = None
        if bill_type == "electricity":
            units = amount / random.uniform(5, 8)  # Rs 5-8 per unit
        elif bill_type == "water":
            units = amount / random.uniform(20, 40)  # Rs 20-40 per kL

        return round(amount, 2), round(units, 1) if units else None

    def format_date(self, dt: datetime) -> str:
        """Format date with random format variation"""
        fmt = random.choice(DATE_FORMATS)
        return dt.strftime(fmt)

    def generate_electricity_bill(self, record: BillRecord, provider: Dict) -> str:
        """Generate electricity bill content"""
        date_fmt = self.format_date(record.bill_date)
        due_fmt = self.format_date(record.due_date)

        # Random format variations
        templates = [
            # Template 1: Standard format
            f"""
========================================
{provider['name']}
ELECTRICITY BILL
========================================

Consumer Number: {record.consumer_number}
Billing Period: {record.bill_date.strftime('%B %Y')}

Bill Generation Date: {date_fmt}
Due Date: {due_fmt}

-----------------------------------------
CONSUMPTION DETAILS
-----------------------------------------
Units Consumed: {record.units:.1f} kWh
Rate: Rs. {record.amount / record.units:.2f} per kWh

-----------------------------------------
BILLING SUMMARY
-----------------------------------------
Energy Charges: Rs. {record.amount * 0.70:.2f}
Fixed Charges: Rs. {record.amount * 0.10:.2f}
Taxes (18%): Rs. {record.amount * 0.18:.2f}
Other Charges: Rs. {record.amount * 0.02:.2f}

Total Amount Payable: Rs. {record.amount:.2f}
-----------------------------------------

Please pay by {due_fmt} to avoid late fees.
""",
            # Template 2: Compact format
            f"""
{provider['name']} - Electricity Bill

Consumer No: {record.consumer_number}
Bill Date: {date_fmt}
Due Date: {due_fmt}

Units: {record.units:.1f} kWh
Bill Amount: Rs. {record.amount:.2f}

Pay online at {provider['name'].lower().replace(' ', '')}.com
""",
            # Template 3: Different layout
            f"""
=======================================
          {provider['name']}
          ELECTRICITY BILL
=======================================

Account Details:
  Consumer Number: {record.consumer_number}
  Name: Customer
  Region: {provider.get('region', 'India')}

Billing Information:
  Bill Date: {date_fmt}
  Due Date: {due_fmt}
  Billing Month: {record.bill_date.strftime('%b %Y')}

Usage Details:
  Previous Reading: {random.randint(1000, 5000)}
  Current Reading: {random.randint(5001, 10000)}
  Units Consumed: {record.units:.1f} kWh

Amount Details:
  Electricity Charges: Rs. {record.amount * 0.85:.2f}
  Government Taxes: Rs. {record.amount * 0.15:.2f}

  TOTAL AMOUNT PAYABLE: Rs. {record.amount:.2f}

=======================================
""",
        ]

        content = random.choice(templates)
        return apply_ocr_error(content, CONFIG["OCR_ERROR_RATE"])

    def generate_mobile_bill(self, record: BillRecord, provider: Dict) -> str:
        """Generate mobile bill content"""
        date_fmt = self.format_date(record.bill_date)
        due_fmt = self.format_date(record.due_date)

        data_usage = random.uniform(10, 100)  # GB
        call_mins = random.randint(100, 500)

        content = f"""
========================================
{provider['name']}
MOBILE BILL
========================================

Mobile Number: +91 {random.randint(70000, 99999)}{random.randint(10000, 99999)}
Account ID: {record.consumer_number}

Bill Date: {date_fmt}
Due Date: {due_fmt}
Billing Cycle: {record.bill_date.strftime('%B %Y')}

-----------------------------------------
USAGE SUMMARY
-----------------------------------------
Data Usage: {data_usage:.1f} GB
Voice Calls: {call_mins} minutes
SMS: {random.randint(10, 100)}

-----------------------------------------
CHARGES
-----------------------------------------
Plan Charges: Rs. {record.amount * 0.60:.2f}
Data Charges: Rs. {record.amount * 0.25:.2f}
Taxes & Fees: Rs. {record.amount * 0.15:.2f}

Total Amount Due: Rs. {record.amount:.2f}
-----------------------------------------

Pay via {provider['name']} app or website.
"""
        return apply_ocr_error(content, CONFIG["OCR_ERROR_RATE"])

    def generate_water_bill(self, record: BillRecord, provider: Dict) -> str:
        """Generate water bill content"""
        date_fmt = self.format_date(record.bill_date)
        due_fmt = self.format_date(record.due_date)

        content = f"""
========================================
{provider['name']}
WATER BILL
========================================

Connection Number: {record.consumer_number}
Bill Period: {record.bill_date.strftime('%B %Y')}

Bill Date: {date_fmt}
Due Date: {due_fmt}

-----------------------------------------
CONSUMPTION
-----------------------------------------
Water Consumed: {record.units:.1f} kL
Sewage Charges: Rs. {record.amount * 0.20:.2f}

-----------------------------------------
AMOUNT DETAILS
-----------------------------------------
Water Charges: Rs. {record.amount * 0.80:.2f}
Sewage: Rs. {record.amount * 0.15:.2f}
Service Tax: Rs. {record.amount * 0.05:.2f}

Total Amount Payable: Rs. {record.amount:.2f}
-----------------------------------------
"""
        return apply_ocr_error(content, CONFIG["OCR_ERROR_RATE"])

    def generate_gas_bill(self, record: BillRecord, provider: Dict) -> str:
        """Generate gas bill content"""
        date_fmt = self.format_date(record.bill_date)
        due_fmt = self.format_date(record.due_date)

        content = f"""
========================================
{provider['name']}
GAS BILL / LPG REFILL
========================================

Consumer ID: {record.consumer_number}
Cylinder Type: 14.2 Kg

Bill Date: {date_fmt}
Due Date: {due_fmt}

-----------------------------------------
CHARGES
-----------------------------------------
Cylinder Cost: Rs. {record.amount * 0.90:.2f}
Delivery Charges: Rs. {record.amount * 0.05:.2f}
GST: Rs. {record.amount * 0.05:.2f}

Total Amount: Rs. {record.amount:.2f}
-----------------------------------------

Booking ID: {random.randint(100000, 999999)}
"""
        return apply_ocr_error(content, CONFIG["OCR_ERROR_RATE"])

    def generate_arabic_bill(self, record: BillRecord, provider: Dict) -> str:
        """Generate Arabic bill (Saudi format)"""
        date_fmt = self.format_date(record.bill_date)
        due_fmt = self.format_date(record.due_date)

        content = f"""
========================================
{provider['name']}
{provider.get('name_en', '')}
فاتورة الخدمات
========================================

رقم الحساب: {record.consumer_number}
Account Number: {record.consumer_number}

تاريخ الفاتورة: {date_fmt}
Bill Date: {date_fmt}

تاريخ الاستحقاق: {due_fmt}
Due Date: {due_fmt}

-----------------------------------------
تفاصيل المبلغ / Amount Details
-----------------------------------------
المبلغ الأساسي: {record.amount * 0.85:.2f} ر.س
Basic Amount: SAR {record.amount * 0.85:.2f}

ضريبة القيمة المضافة (15%): {record.amount * 0.15:.2f} ر.س
VAT (15%): SAR {record.amount * 0.15:.2f}

-----------------------------------------
المبلغ الإجمالي المستحق: {record.amount:.2f} ر.س
Total Amount Due: SAR {record.amount:.2f}
-----------------------------------------

يرجى الدفع قبل تاريخ الاستحقاق
Please pay before due date
"""
        return content  # No OCR errors for Arabic


class ReceiptGenerator:
    """Generates realistic receipt content"""

    def generate_receipt(self, record: ReceiptRecord, bill_type: str, is_late: bool) -> str:
        """Generate payment receipt"""
        payment_methods = ["UPI", "Net Banking", "Debit Card", "Credit Card", "Cash"]
        method = random.choice(payment_methods)

        txn_id = f"TXN{datetime.now().strftime('%Y%m%d')}{random.randint(100000, 999999)}"

        fine_section = ""
        if record.fine_amount > 0:
            fine_section = f"""
Late Payment Fee: Rs. {record.fine_amount:.2f}
"""

        content = f"""
========================================
PAYMENT RECEIPT
========================================

Transaction ID: {txn_id}
Payment Date: {record.payment_date.strftime('%d-%b-%Y')}
Payment Time: {random.randint(8, 22)}:{random.randint(0, 59):02d}

-----------------------------------------
PAYMENT DETAILS
-----------------------------------------
Bill Type: {bill_type.title()}
Original Bill Amount: Rs. {record.original_amount:.2f}
{fine_section}
Total Amount Paid: Rs. {record.amount_paid:.2f}

Payment Method: {method}
Payment Status: SUCCESSFUL

-----------------------------------------

Thank you for your payment!
"""

        return apply_ocr_error(content, CONFIG["OCR_ERROR_RATE"])

    def generate_arabic_receipt(self, record: ReceiptRecord) -> str:
        """Generate Arabic receipt"""
        txn_id = f"TXN{datetime.now().strftime('%Y%m%d')}{random.randint(100000, 999999)}"

        fine_section = ""
        if record.fine_amount > 0:
            fine_section = f"""
غرامة التأخير: {record.fine_amount:.2f} ر.س
Late Fee: SAR {record.fine_amount:.2f}
"""

        content = f"""
========================================
إيصال الدفع
PAYMENT RECEIPT
========================================

رقم العملية: {txn_id}
Transaction ID: {txn_id}

تاريخ الدفع: {record.payment_date.strftime('%d-%b-%Y')}
Payment Date: {record.payment_date.strftime('%d-%b-%Y')}

-----------------------------------------
تفاصيل الدفع / Payment Details
-----------------------------------------
مبلغ الفاتورة الأصلي: {record.original_amount:.2f} ر.س
Original Amount: SAR {record.original_amount:.2f}
{fine_section}
المبلغ المدفوع: {record.amount_paid:.2f} ر.س
Amount Paid: SAR {record.amount_paid:.2f}

حالة الدفع: ناجح
Payment Status: SUCCESSFUL

-----------------------------------------
شكراً لك / Thank You
"""
        return content


# ============================================================================
# MAIN GENERATOR CLASS
# ============================================================================

class SyntheticDataGenerator:
    """Main class to generate all synthetic data"""

    def __init__(self, config: Dict = None):
        self.config = config or CONFIG
        self.bill_gen = BillGenerator()
        self.receipt_gen = ReceiptGenerator()
        self.users: List[UserProfile] = []
        self.training_data: List[TrainingRecord] = []

    def select_behavior_profile(self) -> str:
        """Select a behavior profile based on weights"""
        rand = random.random()
        cumulative = 0
        for profile_name, profile in BEHAVIOR_PROFILES.items():
            cumulative += profile["weight"]
            if rand <= cumulative:
                return profile_name
        return "average"

    def generate_user(self, user_num: int) -> UserProfile:
        """Generate a single user profile"""
        behavior = self.select_behavior_profile()
        profile = BEHAVIOR_PROFILES[behavior]

        regions = ["Karnataka", "Tamil Nadu", "Maharashtra", "Delhi", "West Bengal"]
        if self.config["INCLUDE_ARABIC_BILLS"] and random.random() < 0.15:
            regions.append("Saudi Arabia")

        return UserProfile(
            user_id=f"USER{user_num:04d}",
            name=f"Test User {user_num}",
            behavior=behavior,
            region=random.choice(regions),
            primary_bill_type=random.choice(self.config["BILL_TYPES"]),
            credit_label=profile["credit_label"],
        )

    def generate_bills_for_user(self, user: UserProfile) -> List[Tuple[BillRecord, ReceiptRecord, TrainingRecord]]:
        """Generate bills and receipts for a user"""
        records = []
        profile = BEHAVIOR_PROFILES[user.behavior]

        # Start from X months ago
        start_date = datetime.now() - timedelta(days=30 * self.config["MONTHS_OF_HISTORY"])

        for month_offset in range(self.config["MONTHS_OF_HISTORY"]):
            # Generate bill for each type user has
            bill_types = [user.primary_bill_type]
            if random.random() < 0.5:  # 50% chance of having secondary bill
                secondary = random.choice([t for t in self.config["BILL_TYPES"] if t != user.primary_bill_type])
                bill_types.append(secondary)

            for bill_type in bill_types:
                # Bill date (around 1st-10th of month)
                bill_date = start_date + timedelta(days=30 * month_offset + random.randint(1, 10))
                due_date = bill_date + timedelta(days=15)  # 15 days grace period

                # Generate amount
                amount, units = self.bill_gen.generate_amount(bill_type, bill_date.month)

                # Create bill record
                bill = BillRecord(
                    user_id=user.user_id,
                    bill_type=bill_type,
                    provider=self._get_provider_name(bill_type, user.region),
                    bill_date=bill_date,
                    due_date=due_date,
                    amount=amount,
                    units=units,
                    consumer_number=self.bill_gen.get_consumer_number(user.user_id, bill_type),
                )

                # Determine payment timing
                min_days, max_days = profile["payment_timing"]

                # Check if this payment will be late
                is_late = random.random() < profile["late_probability"]

                if is_late:
                    # Late payment: 1 to 30 days after due date
                    days_from_due = random.randint(1, max(max_days, 15))
                else:
                    # On-time payment: use profile range, ensure min <= max
                    early_min = min(min_days, 0)
                    early_max = min(max_days, 0)
                    if early_min > early_max:
                        early_min, early_max = early_max, early_min
                    days_from_due = random.randint(early_min, early_max)

                payment_date = due_date + timedelta(days=days_from_due)

                # Calculate fine
                fine_amount = 0.0
                if days_from_due > 0 and random.random() < profile["fine_probability"]:
                    fine_amount = round(amount * random.uniform(0.02, 0.05), 2)  # 2-5% fine

                # Create receipt record
                receipt = ReceiptRecord(
                    user_id=user.user_id,
                    bill_type=bill_type,
                    payment_date=payment_date,
                    amount_paid=amount + fine_amount,
                    original_amount=amount,
                    fine_amount=fine_amount,
                )

                # Create training record
                training = TrainingRecord(
                    user_id=user.user_id,
                    bill_type=bill_type,
                    amount=amount,
                    due_date=due_date.strftime("%Y-%m-%d"),
                    payment_date=payment_date.strftime("%Y-%m-%d"),
                    days_late=max(0, days_from_due),
                    has_fine=fine_amount > 0,
                    fine_amount=fine_amount,
                    credit_label=user.credit_label,
                    payment_status="late" if days_from_due > 0 else "on_time",
                )

                # Update user stats
                user.total_bills += 1
                if days_from_due > 0:
                    user.late_payments += 1
                else:
                    user.on_time_payments += 1
                user.total_fines += fine_amount

                records.append((bill, receipt, training))

        return records

    def _get_provider_name(self, bill_type: str, region: str) -> str:
        """Get appropriate provider based on bill type and region"""
        if region == "Saudi Arabia" and self.config["INCLUDE_ARABIC_BILLS"]:
            providers = ARABIC_PROVIDERS.get(bill_type, [{"name": "Provider"}])
            return random.choice(providers)["name"]

        providers_map = {
            "electricity": ELECTRICITY_PROVIDERS,
            "mobile": MOBILE_PROVIDERS,
            "water": WATER_PROVIDERS,
            "gas": GAS_PROVIDERS,
        }

        providers = providers_map.get(bill_type, [{"name": "Generic Provider"}])

        # Try to match region
        regional = [p for p in providers if p.get("region") == region]
        if regional:
            return regional[0]["name"]

        return random.choice(providers)["name"]

    def _get_provider_dict(self, bill_type: str, provider_name: str, region: str) -> Dict:
        """Get full provider dict"""
        if region == "Saudi Arabia":
            providers = ARABIC_PROVIDERS.get(bill_type, [])
            for p in providers:
                if p["name"] == provider_name:
                    return p
            return {"name": provider_name, "name_en": provider_name}

        providers_map = {
            "electricity": ELECTRICITY_PROVIDERS,
            "mobile": MOBILE_PROVIDERS,
            "water": WATER_PROVIDERS,
            "gas": GAS_PROVIDERS,
        }

        for p in providers_map.get(bill_type, []):
            if p["name"] == provider_name:
                return p

        return {"name": provider_name}

    def generate_bill_content(self, bill: BillRecord, region: str) -> str:
        """Generate bill file content"""
        provider = self._get_provider_dict(bill.bill_type, bill.provider, region)

        if region == "Saudi Arabia":
            return self.bill_gen.generate_arabic_bill(bill, provider)

        generators = {
            "electricity": self.bill_gen.generate_electricity_bill,
            "mobile": self.bill_gen.generate_mobile_bill,
            "water": self.bill_gen.generate_water_bill,
            "gas": self.bill_gen.generate_gas_bill,
        }

        gen_func = generators.get(bill.bill_type, self.bill_gen.generate_electricity_bill)
        return gen_func(bill, provider)

    def generate_receipt_content(self, receipt: ReceiptRecord, region: str) -> str:
        """Generate receipt file content"""
        if region == "Saudi Arabia":
            return self.receipt_gen.generate_arabic_receipt(receipt)

        is_late = receipt.fine_amount > 0
        return self.receipt_gen.generate_receipt(receipt, receipt.bill_type, is_late)

    def run(self):
        """Run the full generation process"""
        print("=" * 60)
        print("SYNTHETIC DATA GENERATOR")
        print("=" * 60)

        # Create output directories
        output_dir = self.config["OUTPUT_DIR"]
        os.makedirs(output_dir, exist_ok=True)

        print(f"\nGenerating {self.config['NUM_USERS']} users...")
        print(f"Months of history: {self.config['MONTHS_OF_HISTORY']}")
        print(f"Bill types: {self.config['BILL_TYPES']}")
        print(f"Include Arabic: {self.config['INCLUDE_ARABIC_BILLS']}")
        print(f"Include OCR errors: {self.config['INCLUDE_OCR_ERRORS']}")

        all_training_records = []

        for i in range(1, self.config["NUM_USERS"] + 1):
            # Generate user
            user = self.generate_user(i)
            self.users.append(user)

            # Create user directory
            user_dir = os.path.join(output_dir, user.user_id.lower())
            os.makedirs(user_dir, exist_ok=True)

            # Generate bills and receipts
            records = self.generate_bills_for_user(user)

            for bill, receipt, training in records:
                # Save bill file
                bill_filename = f"{bill.bill_type}_bill_{bill.bill_date.strftime('%Y_%m')}.txt"
                bill_path = os.path.join(user_dir, bill_filename)
                bill_content = self.generate_bill_content(bill, user.region)
                with open(bill_path, "w", encoding="utf-8") as f:
                    f.write(bill_content)

                # Save receipt file
                receipt_filename = f"{bill.bill_type}_receipt_{bill.bill_date.strftime('%Y_%m')}.txt"
                receipt_path = os.path.join(user_dir, receipt_filename)
                receipt_content = self.generate_receipt_content(receipt, user.region)
                with open(receipt_path, "w", encoding="utf-8") as f:
                    f.write(receipt_content)

                all_training_records.append(training)

            # Progress
            if i % 50 == 0:
                print(f"  Generated {i}/{self.config['NUM_USERS']} users...")

        # Save training CSV
        print(f"\nSaving training data to {self.config['TRAINING_CSV']}...")
        with open(self.config["TRAINING_CSV"], "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(all_training_records[0]).keys()))
            writer.writeheader()
            for record in all_training_records:
                writer.writerow(asdict(record))

        # Save user profiles
        print(f"Saving user profiles to {self.config['PROFILES_JSON']}...")
        profiles_data = [asdict(u) for u in self.users]
        with open(self.config["PROFILES_JSON"], "w", encoding="utf-8") as f:
            json.dump(profiles_data, f, indent=2, default=str)

        # Print summary
        print("\n" + "=" * 60)
        print("GENERATION COMPLETE")
        print("=" * 60)

        total_bills = sum(u.total_bills for u in self.users)
        total_late = sum(u.late_payments for u in self.users)
        total_fines = sum(u.total_fines for u in self.users)

        print(f"\nUsers generated: {len(self.users)}")
        print(f"Total bills: {total_bills}")
        print(f"Total receipts: {total_bills}")
        print(f"Late payments: {total_late} ({100*total_late/total_bills:.1f}%)")
        print(f"Total fines: Rs. {total_fines:.2f}")

        print("\nBehavior distribution:")
        for behavior in BEHAVIOR_PROFILES:
            count = sum(1 for u in self.users if u.behavior == behavior)
            print(f"  {behavior}: {count} users ({100*count/len(self.users):.1f}%)")

        print(f"\nOutput files:")
        print(f"  - {output_dir}/ ({len(self.users)} user folders)")
        print(f"  - {self.config['TRAINING_CSV']} ({len(all_training_records)} records)")
        print(f"  - {self.config['PROFILES_JSON']}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Allow command line config overrides
    if len(sys.argv) > 1:
        try:
            CONFIG["NUM_USERS"] = int(sys.argv[1])
        except:
            pass

    if len(sys.argv) > 2:
        try:
            CONFIG["MONTHS_OF_HISTORY"] = int(sys.argv[2])
        except:
            pass

    generator = SyntheticDataGenerator(CONFIG)
    generator.run()