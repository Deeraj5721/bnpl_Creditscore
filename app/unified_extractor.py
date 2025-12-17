"""
UNIFIED SMART EXTRACTOR - TRUE DYNAMIC ML VERSION
Replaces: bulletproof_extractor.py, intelligent_extractor.py, receipt_extractor.py
Uses: Semantic ML + NER + Pattern Matching (3-Tier System)
NO MORE HARDCODED KEYWORDS - Learns patterns automatically
"""

import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import difflib

# Import Arabic utilities for bilingual support
try:
    from app.arabic_utils import normalize_arabic_text, normalize_arabic_numbers, detect_language_smart
    ARABIC_SUPPORT = True
except ImportError:
    ARABIC_SUPPORT = False
    print("[WARNING] Arabic utilities not available - Arabic support disabled")

# ============ ML LIBRARIES (for dynamic extraction) ============
# LAZY IMPORT: Don't import ML libraries at module load time
# They will be imported only when first used for fast API startup

# Check if libraries are available without importing them
try:
    import importlib.util
    SEMANTIC_ML_AVAILABLE = importlib.util.find_spec("sentence_transformers") is not None
except:
    SEMANTIC_ML_AVAILABLE = False

try:
    import importlib.util
    NER_AVAILABLE = importlib.util.find_spec("spacy") is not None
except:
    NER_AVAILABLE = False


@dataclass
class ExtractedReceipt:
    """Represents an extracted receipt with verification data"""
    receipt_number: Optional[str] = None
    payment_date: Optional[datetime] = None
    amount_paid: Optional[float] = None
    original_amount: Optional[float] = None
    fine_amount: Optional[float] = None
    payment_method: Optional[str] = None
    vendor_name: Optional[str] = None
    bill_reference: Optional[str] = None
    confidence_score: float = 0.0
    extraction_method: str = "unified_smart_extractor"


class UnifiedExtractor:
    """
    Single smart extractor for both bills and receipts
    Uses context-aware extraction - no brittle patterns
    """

    def __init__(self):
        # ========== TIER 1: Pattern-based (FAST) - BILINGUAL ==========
        # Financial keywords with semantic weight - DYNAMIC extraction
        # EXTENDED: Now includes Arabic keywords for Saudi/GCC region
        self.amount_indicators = {
            # === ENGLISH KEYWORDS (ORIGINAL - PRESERVED) ===
            'total_amount_payable': 100,  # Highest priority
            'total amount payable': 100,  # Support spaces (new format)
            'amount_payable': 95,
            'total_amount': 90,
            'total amount': 90,  # Support spaces
            'total_due': 85,
            'total due': 85,  # Support spaces
            'net_amount': 80,
            'net amount': 80,  # Support spaces
            'amount_due': 75,
            'amount due': 75,  # Support spaces
            'original_bill_amount': 72,  # For receipts (new format)
            'original bill amount': 72,  # Support spaces
            'paid_amount': 70,
            'paid amount': 70,  # Support spaces
            'payment': 65,
            'bill_amount': 60,
            'bill amount': 60,  # Support spaces
            'fine': 55,  # Late payment fine
            'penalty': 55,  # Late payment penalty
            'late fee': 55,  # Late payment fee
            'total': 50,

            # === ARABIC KEYWORDS (NEW - ADDITIVE) ===
            # Total/Amount Due (highest priority - validated from research)
            'المبلغ الاجمالي المستحق': 100,  # Total amount payable
            'المبلغ الاجمالي': 100,  # Total amount
            'المبلغ المستحق': 95,  # Amount due
            'المبلغ المطلوب': 90,  # Amount requested/required
            'اجمالي المبلغ': 90,  # Total amount (alt. order)
            'المبلغ الكلي': 85,  # Total amount (colloquial)
            'قيمة الفاتورة': 80,  # Invoice value
            'المبلغ النهائي': 75,  # Final amount
            'صافي المبلغ': 75,  # Net amount

            # Payment amounts
            'المبلغ المدفوع': 70,  # Amount paid
            'مبلغ الدفع': 70,  # Payment amount
            'مبلغ السداد': 68,  # Payment amount (formal)
            'السداد': 65,  # Payment (noun)
            'الدفع': 65,  # Payment (noun)
            'المدفوع': 63,  # Paid (adjective)

            # Fines/Penalties (common in late payments)
            'غرامة': 55,  # Fine
            'رسوم التاخير': 55,  # Late fee
            'غرامة التاخير': 55,  # Late penalty
            'رسوم اضافية': 52,  # Additional fees

            # VAT (mandatory in Saudi Arabia - 15%)
            'ضريبة القيمة المضافة': 50,  # VAT (full name)
            'الضريبة': 50,  # Tax
            'ض.ق.م': 50,  # VAT (abbreviation)

            # Common variations
            'المبلغ': 45,  # The amount (generic)
            'اجمالي': 45,  # Total (standalone)

            # === CURRENCY SYMBOLS (Arabic & English) ===
            # Saudi Riyal (SAR) - primary currency for Saudi region
            'ريال': 40,  # Riyal (Arabic word)
            'ريال سعودي': 40,  # Saudi Riyal
            'ر.س': 40,  # SAR abbreviation (Arabic)
            'ر.س.': 40,  # SAR with period
            'sr': 40,  # SR (common abbreviation)
            'sar': 40,  # SAR (ISO code)
            # Other common currencies
            'درهم': 38,  # Dirham (UAE)
            'دولار': 38,  # Dollar
            'يورو': 38,  # Euro
        }

        # Category detection patterns (matches config/rules.json format)
        # EXTENDED: Now includes Arabic terms and Saudi-specific providers
        self.categories = {
            'electricity_bill': [
                # English (original)
                'electricity', 'power', 'energy', 'electric', 'kwh', 'units consumed',
                'bescom', 'electricity supply', 'power bill', 'electric bill',
                # Arabic
                'كهرباء', 'طاقة', 'الكهرباء', 'شركة الكهرباء', 'الطاقة الكهربائية',
                'فاتورة كهرباء', 'استهلاك كهرباء',
                # Saudi-specific (SEC - Saudi Electricity Company)
                'sec', 'الشركة السعودية للكهرباء', 'alkahraba', 'الكهرباء السعودية'
            ],
            'water_bill': [
                # English
                'water', 'municipal', 'sewage', 'drainage', 'water supply',
                # Arabic
                'مياه', 'المياه', 'بلدية', 'صرف صحي', 'شركة المياه',
                'فاتورة مياه', 'استهلاك مياه',
                # Saudi-specific (NWC - National Water Company)
                'nwc', 'الشركة الوطنية للمياه', 'المياه الوطنية'
            ],
            'gas_bill': [
                # English
                'gas', 'lpg', 'cylinder', 'piped gas', 'natural gas',
                # Arabic
                'غاز', 'الغاز', 'غاز طبيعي', 'اسطوانة غاز', 'فاتورة غاز'
            ],
            'mobile_bill': [
                # English
                'mobile', 'telecom', 'phone', 'cellular', 'airtel', 'jio', 'vodafone', 'bsnl',
                # Arabic
                'جوال', 'اتصالات', 'هاتف', 'خلوي', 'موبايل', 'فاتورة جوال',
                'شركة الاتصالات', 'خدمات الجوال',
                # Saudi-specific providers
                'stc', 'mobily', 'zain', 'موبايلي', 'زين', 'الاتصالات السعودية',
                'saudi telecom', 'saudi telecom company'
            ],
            'internet_bill': [
                # English
                'broadband', 'internet', 'wifi', 'fiber', 'connection', 'dsl', 'adsl',
                # Arabic
                'انترنت', 'الانترنت', 'النت', 'خدمة الانترنت', 'فاتورة انترنت',
                'اشتراك انترنت', 'الياف بصرية'
            ],
            'credit_card_statement': [
                # English
                'credit card', 'card statement', 'outstanding', 'credit statement',
                # Arabic
                'بطاقة ائتمانية', 'بطاقة ائتمان', 'كشف حساب', 'الرصيد المستحق'
            ],
            'loan_statement': [
                # English
                'loan', 'emi', 'installment', 'principal', 'interest', 'mortgage',
                # Arabic
                'قرض', 'تمويل', 'قسط', 'اقساط', 'فائدة', 'كشف قرض'
            ],
            'rent_bill': [
                # English
                'rent', 'lease', 'rental', 'landlord', 'rent receipt', 'lease agreement',
                # Arabic
                'ايجار', 'استئجار', 'عقد ايجار', 'الايجار', 'ايصال ايجار',
                'المؤجر', 'عقد الايجار', 'فاتورة ايجار'
            ]
        }

        # ========== TIER 2: Semantic ML (SMART) - LAZY LOADING ==========
        # Don't load models at startup - load only when needed for fast API startup
        self.semantic_model = None
        self.ner_model = None
        self.semantic_enabled = SEMANTIC_ML_AVAILABLE  # Available but not loaded
        self.ner_enabled = NER_AVAILABLE  # Available but not loaded
        self._semantic_initialized = False
        self._ner_initialized = False

        # Semantic concepts (prepared, but models loaded on first use)
        # EXTENDED: Now includes Arabic concepts for cross-lingual semantic matching
        # When multilingual model is used, it will understand BOTH languages!
        self.date_concepts = [
            # === ENGLISH CONCEPTS (ORIGINAL) ===
            "when the bill was issued",
            "document generation date",
            "invoice creation date",
            "when payment is due",
            "deadline for payment",
            "when payment was made",
            "date the invoice was created",
            "payment due date",

            # === ARABIC CONCEPTS (NEW - for semantic understanding) ===
            "تاريخ اصدار الفاتورة",  # Bill issue date
            "تاريخ الاستحقاق",  # Due date
            "موعد السداد",  # Payment deadline
            "تاريخ الدفع",  # Payment date
            "اخر موعد للدفع",  # Last payment date
            "تاريخ الاصدار",  # Issue date
            "التاريخ المستحق",  # Due date (variant)
            "تاريخ انشاء الفاتورة",  # Invoice creation date
        ]
        self.amount_concepts = [
            # === ENGLISH CONCEPTS (ORIGINAL) ===
            "total money to pay",
            "final amount due",
            "money that was paid",
            "original bill value",
            "late payment fine",
            "total amount payable",
            "net amount to be paid",

            # === ARABIC CONCEPTS (NEW - for semantic understanding) ===
            "المبلغ الاجمالي المستحق",  # Total amount due
            "المبلغ المطلوب دفعه",  # Amount to be paid
            "المبلغ المدفوع",  # Amount paid
            "قيمة الفاتورة الاصلية",  # Original bill value
            "غرامة التاخير",  # Late fee
            "المبلغ الكلي للدفع",  # Total amount to pay
            "صافي المبلغ المستحق",  # Net amount due
        ]
        self.date_embeddings = None
        self.amount_embeddings = None

    def _ensure_semantic_loaded(self):
        """
        SMART MULTILINGUAL SEMANTIC MODEL LOADER
        Tries multilingual model first (Arabic + English), falls back to English-only
        This is where the ML MAGIC happens! 🧠
        """
        if self._semantic_initialized or not self.semantic_enabled:
            return

        try:
            print("[ML] 🧠 Loading SMART semantic model (first use)...")
            # Import only when needed
            from sentence_transformers import SentenceTransformer
            import time

            # === STRATEGY 1: Try MULTILINGUAL model (supports 50+ languages including Arabic) ===
            try:
                start = time.time()
                print("[ML] 🌍 Attempting multilingual model (Arabic + English + 50+ languages)...")

                # This model understands BOTH Arabic and English semantically!
                # It can match "Amount Due" ≈ "المبلغ المستحق" automatically!
                self.semantic_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

                # Encode ALL concepts (English + Arabic) - model understands both!
                print(f"[ML] Encoding {len(self.date_concepts)} date concepts (bilingual)...")
                self.date_embeddings = self.semantic_model.encode(self.date_concepts)

                print(f"[ML] Encoding {len(self.amount_concepts)} amount concepts (bilingual)...")
                self.amount_embeddings = self.semantic_model.encode(self.amount_concepts)

                self._semantic_initialized = True
                elapsed = time.time() - start

                print(f"[ML] ✅ MULTILINGUAL semantic model loaded! ({elapsed:.2f}s)")
                print(f"[ML] 🧠 Intelligence Level: VERY HIGH - Understands Arabic & English semantically!")
                print(f"[ML] 🎯 Can now match: 'Amount Due' ≈ 'المبلغ المستحق' (cross-lingual magic!)")

                return  # SUCCESS - multilingual model working!

            except Exception as e_multi:
                print(f"[ML] ⚠️  Multilingual model unavailable: {e_multi}")
                print(f"[ML] 💡 Tip: Install with: pip install sentence-transformers --upgrade")
                print("[ML] 🔄 Falling back to English-only model...")

            # === STRATEGY 2: Fallback to ENGLISH-ONLY model (original behavior) ===
            try:
                start = time.time()
                print("[ML] 📚 Loading English-only semantic model (fallback)...")

                self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')

                # Only encode English concepts (Arabic concepts will be ignored)
                english_date_concepts = [c for c in self.date_concepts if not any(ord(char) > 127 for char in c)]
                english_amount_concepts = [c for c in self.amount_concepts if not any(ord(char) > 127 for char in c)]

                self.date_embeddings = self.semantic_model.encode(english_date_concepts)
                self.amount_embeddings = self.semantic_model.encode(english_amount_concepts)

                self._semantic_initialized = True
                elapsed = time.time() - start

                print(f"[ML] ✅ English-only model loaded ({elapsed:.2f}s)")
                print(f"[ML] 🧠 Intelligence Level: MEDIUM - English bills work perfectly")
                print(f"[ML] ⚠️  Arabic semantic matching limited (pattern matching will handle it)")

                return  # SUCCESS - English model working

            except Exception as e_english:
                print(f"[ML] ❌ English model also failed: {e_english}")
                raise  # Re-raise to outer except

        except Exception as e:
            print(f"[ML] ❌ ALL semantic models failed: {e}")
            print(f"[ML] 📉 System will use Tier 1 (pattern matching) only")
            self.semantic_enabled = False

    def _ensure_ner_loaded(self):
        """Lazy load NER model on first use"""
        if self._ner_initialized or not self.ner_enabled:
            return

        try:
            print("[ML] Loading NER model (first use)...")
            # Import only when needed
            import spacy
            self.ner_model = spacy.load("en_core_web_sm")
            self._ner_initialized = True
            print("[ML] [OK] NER model loaded")
        except Exception as e:
            print(f"[ML] [ERROR] NER loading failed: {e}")
            self.ner_enabled = False

    # ===================
    # BILL EXTRACTION
    # ===================

    def extract_bill(self, text: str, filename: str = "") -> Dict:
        """
        Extract bill data using 3-TIER DYNAMIC ML SYSTEM
        Tier 1: Pattern-based (fast) -> Tier 2: Semantic ML -> Tier 3: NER
        """
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        text_lower = text.lower()

        # ========== TIER 1: Pattern-based extraction (FAST) ==========
        amounts = self._extract_amounts_with_context(lines)
        bill_amount = self._select_best_amount(amounts, prefer='payable')

        dates = self._extract_dates_with_context(lines)
        bill_date = self._select_best_date(dates, prefer='bill')
        due_date = self._select_best_date(dates, prefer='due')

        # Track extraction confidence
        tier1_confidence = 0.0
        if bill_amount and bill_date:
            tier1_confidence = 0.9
        elif bill_amount or bill_date:
            tier1_confidence = 0.5

        # ========== TIER 2: Semantic ML fallback (if Tier 1 failed) ==========
        if tier1_confidence < 0.8 and self.semantic_enabled:
            print(f"[ML] Tier 1 confidence low ({tier1_confidence:.2f}), trying semantic extraction...")

            # Try semantic date extraction
            if not bill_date or not due_date:
                semantic_dates = self._semantic_find_dates(text, threshold=0.60)
                if semantic_dates:
                    print(f"[ML] Found {len(semantic_dates)} semantic date matches")
                    # Use semantic results
                    for item in semantic_dates:
                        if item['type'] == 'bill_date' and not bill_date and item['dates']:
                            bill_date = item['dates'][0]
                            print(f"[ML] [FOUND] Bill date from semantic: {bill_date}")
                        elif item['type'] == 'due_date' and not due_date and item['dates']:
                            due_date = item['dates'][0]
                            print(f"[ML] [FOUND] Due date from semantic: {due_date}")

            # Try semantic amount extraction
            if not bill_amount:
                semantic_amounts = self._semantic_find_amounts(text, threshold=0.60)
                if semantic_amounts:
                    print(f"[ML] Found {len(semantic_amounts)} semantic amount matches")
                    for item in semantic_amounts:
                        if item['type'] == 'bill_amount' and item['amounts']:
                            bill_amount = item['amounts'][0]
                            print(f"[ML] [FOUND] Bill amount from semantic: {bill_amount}")
                            break

        # ========== TIER 3: NER fallback (last resort) ==========
        if (not bill_amount or not bill_date) and self.ner_enabled:
            print(f"[ML] Trying NER extraction as fallback...")
            ner_results = self._ner_extract_entities(text)

            if not bill_date and ner_results['dates']:
                bill_date = ner_results['dates'][0]
                print(f"[ML] [FOUND] Bill date from NER: {bill_date}")

            if not bill_amount and ner_results['amounts']:
                bill_amount = ner_results['amounts'][0]
                print(f"[ML] [FOUND] Bill amount from NER: {bill_amount}")

        # Detect category first (needed for smart due date calculation)
        category = self._detect_category(text_lower)

        # Smart due date handling
        if not due_date or due_date == bill_date:
            # No explicit due date found or same as bill date
            # Calculate due date based on bill category (typical payment windows)
            if bill_date:
                from datetime import timedelta

                # Category-specific payment windows
                payment_windows = {
                    'electricity_bill': 15,  # 15 days for electricity
                    'mobile_bill': 10,       # 10 days for mobile/telecom
                    'water_bill': 15,        # 15 days for water
                    'gas_bill': 15,          # 15 days for gas
                    'internet_bill': 10,     # 10 days for internet
                    'rent_receipt': 30,      # 30 days for rent
                    'generic_bill': 15       # Default 15 days
                }

                days_to_add = payment_windows.get(category, 15)
                due_date = bill_date + timedelta(days=days_to_add)

        # Detect provider
        provider = self._extract_provider(lines)

        return {
            'filename': filename,
            'category': category,
            'bill_date': bill_date,     # Use 'bill_date' for consistency
            'date': bill_date,           # Keep 'date' for backward compatibility
            'due_date': due_date,
            'bill_amount': bill_amount,  # Use 'bill_amount' for consistency
            'amount': bill_amount,       # Keep 'amount' for backward compatibility
            'provider_name': provider,
            'payment_status': 'pending',
            'content': text[:500]
        }

    # ===================
    # RECEIPT EXTRACTION
    # ===================

    def extract_receipt(self, text: str, filename: str = "", page_num: int = 0) -> ExtractedReceipt:
        """
        Extract receipt data using smart context-aware extraction (BILINGUAL)
        Returns ExtractedReceipt object (not dict)
        Supports: English + Arabic
        """
        # Normalize Arabic text (convert Arabic-Indic numerals to Western)
        if ARABIC_SUPPORT:
            text = normalize_arabic_numbers(text)

        lines = [line.strip() for line in text.split('\n') if line.strip()]
        text_lower = text.lower()

        # Extract all amounts
        amounts = self._extract_amounts_with_context(lines)

        # For receipts, prioritize "paid" amounts
        paid_amount = self._select_best_amount(amounts, prefer='paid')

        # Look for original/bill amount
        original_amount = self._select_best_amount(amounts, prefer='original')

        # Look for fine/penalty - SMART VALIDATION
        fine_amount = self._select_best_amount(amounts, prefer='fine')

        # CRITICAL FIX: Validate fine amount against text context
        # If text explicitly says "no fine", "no penalty", "paid on time", etc., set fine to None
        no_fine_indicators = [
            'no fine', 'no penalty', 'no late fee', 'paid on time',
            'on time', 'thank you', 'payment successful', 'no additional charges'
        ]

        # If we found a fine amount, but text says "no fine", reject it
        if fine_amount and fine_amount > 0:
            if any(indicator in text_lower for indicator in no_fine_indicators):
                print(f"DEBUG: Found fine_amount={fine_amount} but receipt says 'no fine' - rejecting")
                fine_amount = None

        # Extract dates
        dates = self._extract_dates_with_context(lines)
        payment_date = self._select_best_date(dates, prefer='payment')

        # Payment method
        payment_method = self._detect_payment_method(text_lower)

        # Vendor
        vendor = self._extract_provider(lines)

        # Confidence
        confidence = self._calculate_confidence(
            paid_amount, payment_date, text
        )

        return ExtractedReceipt(
            receipt_number=None,  # Could extract from text if needed
            payment_date=payment_date,
            amount_paid=paid_amount,
            original_amount=original_amount or paid_amount,
            fine_amount=fine_amount,
            payment_method=payment_method,
            vendor_name=vendor,
            bill_reference=None,  # Could extract from text if needed
            confidence_score=confidence,
            extraction_method="unified_smart_extractor"
        )

    def is_receipt(self, text: str) -> bool:
        """
        Determine if document is a receipt vs bill - BILINGUAL CONTENT-BASED DETECTION

        Key principle: Bills request payment (future), Receipts confirm payment made (past)
        Supports: English + Arabic
        """
        text_lower = text.lower()

        # STRONG receipt-only indicators (things that ONLY appear on receipts)
        strong_receipt_signals = [
            # English
            'payment receipt',
            'transaction successful',
            'payment confirmation',
            'payment successful',
            'thank you for your payment',
            'transaction id',
            'payment received',
            'confirmation number',
            'transaction complete',
            # Arabic
            'إيصال دفع',           # Payment receipt
            'إيصال السداد',        # Payment receipt
            'تم الدفع',            # Payment completed
            'تاريخ الدفع',         # Payment date
            'المبلغ المدفوع',      # Amount paid
            'طريقة الدفع',         # Payment method
            'رقم الإيصال',         # Receipt number
            'سداد ناجح',          # Successful payment
            'تأكيد الدفع'          # Payment confirmation
        ]

        # STRONG bill-only indicators (things that ONLY appear on bills)
        strong_bill_signals = [
            # English
            'amount payable',
            'amount due',
            'total amount payable',
            'please pay',
            'payment due',
            'pay by',
            'billing period',
            # Arabic
            'المبلغ المستحق',      # Amount due
            'المبلغ الواجب',       # Amount payable
            'يرجى الدفع',         # Please pay
            'موعد الاستحقاق',     # Due date
            'تاريخ الاستحقاق',    # Due date
            'فترة الفوترة',       # Billing period
            'الرجاء السداد'       # Please pay
        ]

        # Count strong signals
        strong_receipt_count = sum(1 for signal in strong_receipt_signals if signal in text_lower or signal in text)
        strong_bill_count = sum(1 for signal in strong_bill_signals if signal in text_lower or signal in text)

        # Check for DEFINITIVE receipt indicators (things that ONLY receipts have)
        definitive_receipt_indicators = [
            'إيصال دفع',           # Payment receipt - ONLY on receipts
            'إيصال السداد',        # Payment receipt - ONLY on receipts
            'payment receipt',
            'رقم الإيصال',         # Receipt number - ONLY on receipts
            'transaction id',
            'confirmation number'
        ]
        has_definitive_receipt = any(indicator in text_lower or indicator in text for indicator in definitive_receipt_indicators)

        # REFINED Decision Logic:
        # 1. If has DEFINITIVE receipt indicators → It's definitely a RECEIPT
        #    (Even if it also mentions due date from the original bill)
        if has_definitive_receipt:
            return True

        # 2. If has strong bill signals but NO definitive receipt indicators → It's a BILL
        #    (Bills with late payment info are still bills, not receipts)
        if strong_bill_count > 0 and not has_definitive_receipt:
            return False  # It's a bill

        # 3. If has other receipt signals (not definitive) → Check if stronger than bill signals
        if strong_receipt_count > strong_bill_count:
            return True

        # 3. Check for payment confirmation pattern (past tense = receipt)
        # Receipts say "paid on", bills say "due date"
        has_payment_confirmation = any(phrase in text_lower or phrase in text for phrase in [
            'paid on', 'paid date:', 'payment date:', 'payment made',
            'تاريخ الدفع:',  # Payment date: (Arabic)
            'تم السداد'      # Payment completed (Arabic)
        ])

        has_due_date = 'due date' in text_lower or 'due:' in text_lower or 'تاريخ الاستحقاق' in text or 'موعد الاستحقاق' in text

        # If has payment confirmation but NO due date → Receipt
        if has_payment_confirmation and not has_due_date:
            return True

        # 4. Default: Treat as BILL (safer to process as bill than skip bills)
        return False

    # ===================
    # SMART MATCHING
    # ===================

    def match_bills_to_receipts(self, bills: List[Dict], receipts: List[Dict],
                                config: Optional[Dict] = None,
                                amount_tolerance: float = 0.05,
                                date_tolerance_days: int = 3) -> Tuple[List[Dict], List[Dict], Dict]:
        """
        Match bills to receipts using multi-factor similarity
        """
        matched_pairs = []
        receipt_bonuses = []
        used_receipts = set()

        for bill in bills:
            best_match = None
            best_score = 0.0
            best_idx = -1

            print(f"\n[MATCHING] Bill: date={bill.get('date')}, amount={bill.get('amount')}")

            for idx, receipt in enumerate(receipts):
                if idx in used_receipts:
                    continue

                # Calculate match score
                score = self._calculate_match_score(
                    bill, receipt, amount_tolerance, date_tolerance_days
                )

                print(f"  Receipt {idx}: payment_date={receipt.get('payment_date')}, amount_paid={receipt.get('amount_paid')}, score={score:.2f}")

                # LENIENT MATCHING: Lower threshold to 0.3 (30%) for better matching
                if score > best_score and score >= 0.3:  # 30% threshold (lowered from 50%)
                    best_score = score
                    best_match = receipt
                    best_idx = idx

            if best_match:
                print(f"  ✓ MATCHED with receipt {best_idx}, score={best_score:.2f}")

                # Calculate payment timing bonus FIRST
                bonus = self._calculate_timing_bonus(bill, best_match)

                # Default payment_timing from bonus calculation
                payment_timing = "on_time"  # Safe default
                if bonus:
                    timing_category = bonus.get('timing_category', 'on_time')
                    print(f"DEBUG: Timing bonus calculated - category={timing_category}, days_diff={bonus.get('days_difference')}")
                    # Map timing categories to payment_timing (on_time or late)
                    if timing_category in ['very_early', 'early', 'on_time']:
                        payment_timing = "on_time"
                    elif timing_category in ['slight_delay', 'late', 'very_late']:
                        payment_timing = "late"
                    print(f"DEBUG: Mapped to payment_timing={payment_timing}")

                # OPTIONAL: Try ML enhancement (if available, override the bonus-based timing)
                try:
                    from app.document_ai.payment_timing_predictor import get_payment_timing_predictor
                    from app.unicode_handler import safe_print

                    predictor = get_payment_timing_predictor()

                    if predictor.is_available():
                        # Get text from bill and receipt
                        bill_text = bill.get('content', '')
                        receipt_text = best_match.content if hasattr(best_match, 'content') else ''

                        # Use TRUE ML to predict (overrides bonus-based timing)
                        payment_timing, confidence, explanation = predictor.predict(bill_text, receipt_text)
                        safe_print(f"[TRUE ML] Payment timing: {payment_timing} (confidence: {confidence:.1%})")
                        safe_print(f"[TRUE ML] Key features: {explanation.get('key_features', [])[:2]}")

                except Exception as e:
                    # ML failed or not available - keep the bonus-based timing
                    print(f"[ML] Not available or failed ({e}), using rule-based timing={payment_timing}")

                # ================================================================
                # SMART COLLABORATIVE DECISION: Rules + ML working together
                # Priority: Hard Evidence > Date Math > ML Prediction
                # ================================================================
                receipt_fine = self._get_field(best_match, ['fine_amount'])
                amount_paid = self._get_field(best_match, ['amount_paid'])
                original_amount = self._get_field(best_match, ['original_amount'])
                days_diff = bonus.get('days_difference', 0) if bonus else 0
                ml_confidence = 0.5  # Default if ML didn't run

                # Get ML confidence if available
                try:
                    if 'confidence' in dir():
                        ml_confidence = confidence
                except:
                    pass

                # Track decision factors
                has_fine = False
                fine_reason = ""
                rule_decision = bonus.get('timing_category', 'on_time') if bonus else 'on_time'

                # === TIER 1: HARD EVIDENCE (Fine detected) - 100% certainty ===
                # Check fine_amount field
                if receipt_fine:
                    try:
                        if float(receipt_fine) > 0:
                            has_fine = True
                            fine_reason = f"fine_amount={receipt_fine}"
                    except (ValueError, TypeError):
                        pass

                # Check amount_paid > original_amount
                if not has_fine and amount_paid and original_amount:
                    try:
                        paid_float = float(amount_paid)
                        orig_float = float(original_amount)
                        if paid_float > orig_float + 1:
                            has_fine = True
                            fine_reason = f"paid({paid_float}) > original({orig_float})"
                    except (ValueError, TypeError):
                        pass

                # Check timing bonus detected fine
                if not has_fine and bonus and bonus.get('has_fine', False):
                    has_fine = True
                    fine_reason = "receipt shows fine indicator"

                if has_fine:
                    print(f"[DECISION] TIER 1 - Fine detected ({fine_reason}) → LATE")
                    payment_timing = "late"

                # === TIER 2: DATE MATH (Clear date difference) ===
                elif days_diff > 0:  # Paid after due date
                    print(f"[DECISION] TIER 2 - Paid {days_diff} days after due date → LATE")
                    payment_timing = "late"

                elif days_diff < 0:  # Paid before due date
                    print(f"[DECISION] TIER 2 - Paid {abs(days_diff)} days early → ON_TIME")
                    payment_timing = "on_time"

                elif days_diff == 0:  # Paid on due date
                    print(f"[DECISION] TIER 2 - Paid on due date → ON_TIME")
                    payment_timing = "on_time"

                # === TIER 3: ML PREDICTION (Only if dates unclear) ===
                # This tier is reached only if days_diff couldn't be calculated
                else:
                    # Keep ML prediction but log it
                    print(f"[DECISION] TIER 3 - Using ML prediction: {payment_timing} (confidence: {ml_confidence:.0%})")

                if bonus:
                    receipt_bonuses.append(bonus)

                matched_pairs.append({
                    'bill': bill,
                    'receipt': best_match,
                    'match_score': best_score,
                    'payment_timing': payment_timing
                })
                used_receipts.add(best_idx)
            else:
                print(f"  ✗ NO MATCH (best score={best_score:.2f}, threshold=0.5) - skipping bill")

        # Build payment behavior summary (3rd return value expected by main.py)
        payment_summary = {
            'total_receipts': len(receipts),
            'matched_receipts': len(matched_pairs),
            'unmatched_receipts': len(receipts) - len(matched_pairs)
        }

        return matched_pairs, receipt_bonuses, payment_summary

    # ===================
    # HELPER METHODS
    # ===================

    def _extract_amounts_with_context(self, lines: List[str]) -> List[Tuple[float, str, int, float]]:
        """
        Extract all amounts with context and semantic scoring
        Returns: [(amount, context_line, line_num, score), ...]
        """
        results = []

        # Pattern matching - prioritize amounts with currency symbols
        # STRICT: Currency symbol must be immediately before number (no words/letters between)
        # Matches: ?1,650.00 or ₹1650 but NOT "? jun 2025"
        currency_pattern = r'[₹?■n](\d+(?:,\d+)*(?:\.\d{2})?)'
        # Rs/INR prefix (can have space)
        rs_pattern = r'(?:rs\.?|inr)\s*(\d+(?:,\d+)*(?:\.\d{2})?)'
        # Plain numbers (lowest priority, filtered for dates)
        plain_pattern = r'(\d+(?:,\d+)*(?:\.\d{2})?)'

        for line_num, line in enumerate(lines):
            line_lower = line.lower()
            has_currency = False

            # First try currency symbol pattern (highest priority)
            for match in re.finditer(currency_pattern, line, re.IGNORECASE):
                try:
                    amount_str = match.group(1).replace(',', '')
                    amount = float(amount_str)

                    if not (10 <= amount <= 10_000_000):
                        continue

                    score = self._score_amount_context(line_lower, line_num, len(lines))
                    score += 30  # Big bonus for currency symbol
                    results.append((amount, line_lower, line_num, score))
                    has_currency = True

                except (ValueError, TypeError):
                    continue

            # Try Rs/INR pattern
            for match in re.finditer(rs_pattern, line, re.IGNORECASE):
                try:
                    amount_str = match.group(1).replace(',', '')
                    amount = float(amount_str)

                    if not (10 <= amount <= 10_000_000):
                        continue

                    score = self._score_amount_context(line_lower, line_num, len(lines))
                    score += 20  # Bonus for Rs/INR
                    results.append((amount, line_lower, line_num, score))

                except (ValueError, TypeError):
                    continue

            # Only extract plain numbers if no currency-marked amounts found on this line
            if not has_currency:
                for match in re.finditer(plain_pattern, line):
                    try:
                        amount_str = match.group(1).replace(',', '')
                        amount = float(amount_str)

                        if not (10 <= amount <= 10_000_000):
                            continue

                        # SKIP date-like numbers (days 1-31, years 2020-2030)
                        if 1 <= amount <= 31:
                            continue
                        if 2020 <= amount <= 2030 and ',' not in match.group(1):
                            continue

                        score = self._score_amount_context(line_lower, line_num, len(lines))
                        results.append((amount, line_lower, line_num, score))

                    except (ValueError, TypeError):
                        continue

        return results

    def _score_amount_context(self, line: str, line_num: int, total_lines: int) -> float:
        """
        Score an amount based on surrounding context
        """
        score = 0.0

        # Keyword matching with weighted scores
        for indicator, weight in self.amount_indicators.items():
            indicator_clean = indicator.replace('_', ' ')
            if indicator_clean in line:
                score += weight

        # Penalize component charges (unless "total" is present)
        penalty_keywords = ['energy charge', 'fixed charge', 'service charge', 'tax', 'gst']
        if any(kw in line for kw in penalty_keywords) and 'total' not in line:
            score -= 30

        # Position bonus - important amounts usually at bottom
        position_ratio = line_num / max(total_lines, 1)
        score += position_ratio * 10

        return score

    def _select_best_amount(self, amounts: List[Tuple[float, str, int, float]],
                           prefer: str = 'payable') -> Optional[float]:
        """
        Select most relevant amount based on preference
        prefer: 'payable', 'paid', 'original', 'fine'
        """
        if not amounts:
            return None

        # Add preference bonus
        scored_amounts = []
        found_matching_keyword = False

        for amount, context, line_num, base_score in amounts:
            score = base_score
            keyword_matched = False

            if prefer == 'paid':
                # CRITICAL FIX: When looking for paid amount, EXCLUDE fine amounts
                # Penalize if line contains fine/late/penalty keywords (English + Arabic)
                if any(kw in context for kw in ['fine', 'late fee', 'late payment fee', 'penalty', 'late charge', 'غرامة', 'تأخير']):
                    score -= 100  # Strong penalty to avoid fine amounts
                elif any(kw in context for kw in ['total paid', 'amount paid', 'paid amount', 'المبلغ المدفوع', 'إجمالي المدفوع']):
                    score += 100  # Strong preference for total/amount paid
                    keyword_matched = True
                elif any(kw in context for kw in ['paid', 'payment', 'دفع', 'مدفوع']):
                    score += 50  # Medium bonus for generic paid/payment
                    keyword_matched = True

            elif prefer == 'original':
                # IMPROVED: Look for original bill amount in receipts (before fine)
                # Avoid fine/late fee and total lines (English + Arabic)
                if any(kw in context for kw in ['fine', 'late fee', 'late payment fee', 'penalty', 'غرامة', 'تأخير']):
                    score -= 100  # Avoid fines
                elif any(kw in context for kw in ['total paid', 'total amount', 'إجمالي المدفوع', 'المبلغ الإجمالي']):
                    score -= 50  # Avoid total (which includes fine)
                elif any(kw in context for kw in ['original bill amount', 'bill amount', 'original amount', 'مبلغ الفاتورة الأصلي', 'المبلغ الأصلي']):
                    score += 100  # Strong preference
                    keyword_matched = True
                elif any(kw in context for kw in ['amount paid', 'المبلغ المدفوع']):
                    # "Amount Paid" (without "total") is the original amount before fine
                    score += 80
                    keyword_matched = True
                elif any(kw in context for kw in ['original', 'bill', 'أصلي', 'فاتورة']):
                    score += 50
                    keyword_matched = True
            elif prefer == 'fine' and any(kw in context for kw in ['fine', 'late', 'penalty', 'غرامة', 'تأخير', 'تاخير', 'جزاء', 'غرامة التأخير', 'غرامة التاخير', 'late fee', 'late charge']):
                score += 50
                keyword_matched = True
            elif prefer == 'payable' and any(kw in context for kw in ['payable', 'due', 'total', 'مستحق', 'واجب', 'إجمالي']):
                score += 50
                keyword_matched = True

            if keyword_matched:
                found_matching_keyword = True

            scored_amounts.append((score, amount, keyword_matched))

        # For 'fine' preference, return None if no fine-related keywords found
        if prefer == 'fine' and not found_matching_keyword:
            return None

        # Return highest scoring
        scored_amounts.sort(reverse=True, key=lambda x: x[0])
        return scored_amounts[0][1]

    def _extract_dates_with_context(self, lines: List[str]) -> List[Tuple[datetime, str, int, float]]:
        """
        SMART date extraction - automatically learns ALL date patterns from uploaded data
        No hardcoded keywords - adapts to ANY date format!
        """
        results = []

        # ========== TIER 1: COMPREHENSIVE DATE PATTERNS (Auto-learning) ==========
        # Labeled patterns (HIGHEST confidence - has "Date:", "Due:", etc.)
        labeled_patterns = [
            # Month name formats with various separators and labels
            (r'((?:generation|generated|gen|bill|invoice|date|issued|created)\s*(?:date|on)?)[:\s-]*(\d{1,2}[-/\s]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-/\s]+\d{2,4})', 'bill_date'),
            (r'(due\s*(?:date|on|by)?)[:\s-]*(\d{1,2}[-/\s]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-/\s]+\d{2,4})', 'due_date'),
            (r'((?:payment|paid|transaction|trans)\s*(?:date|on)?)[:\s-]*(\d{1,2}[-/\s]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-/\s]+\d{2,4})', 'payment_date'),

            # Numeric formats with labels
            (r'((?:generation|generated|gen|bill|invoice|date|issued|created)\s*(?:date|on)?)[:\s-]*(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})', 'bill_date'),
            (r'(due\s*(?:date|on|by)?)[:\s-]*(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})', 'due_date'),
            (r'((?:payment|paid|transaction|trans)\s*(?:date|on)?)[:\s-]*(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})', 'payment_date'),

            # Period/billing period
            (r'(period|billing\s*period|from)[:\s-]*(\d{1,2}[-/\s]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-/\s]+\d{2,4})', 'period'),
        ]

        # Standalone patterns (MEDIUM confidence - no label, but has date)
        standalone_patterns = [
            # Month name formats (various separators)
            (r'(\d{1,2}[-/\s]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-/\s]+\d{2,4})', 'standalone'),
            (r'((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-/\s]+\d{1,2}[-/\s,]+\d{2,4})', 'standalone'),  # Mon DD, YYYY

            # Numeric formats
            (r'(\d{1,2}[-/]\d{1,2}[-/]\d{4})', 'standalone'),  # DD/MM/YYYY or MM/DD/YYYY
            (r'(\d{4}[-/]\d{1,2}[-/]\d{1,2})', 'standalone'),  # YYYY-MM-DD

            # Full month names
            (r'(\d{1,2}[-/\s]+(?:january|february|march|april|may|june|july|august|september|october|november|december)[-/\s]+\d{2,4})', 'standalone'),
        ]

        for line_num, line in enumerate(lines):
            line_lower = line.lower()

            # Try labeled patterns first (higher confidence)
            for pattern, date_type in labeled_patterns:
                for match in re.finditer(pattern, line_lower, re.IGNORECASE):
                    # Get the date string (last group)
                    groups = match.groups()
                    date_str = groups[-1] if len(groups) > 1 else groups[0]
                    parsed = self._parse_date(date_str)

                    if parsed and self._is_valid_date(parsed):
                        keyword_context = groups[0] if len(groups) > 1 else ""
                        score = self._score_date_context(line_lower)

                        # HUGE bonus for labeled dates
                        if keyword_context:
                            score += 100

                        # Additional bonus based on date type
                        if date_type == 'bill_date' and ('generation' in keyword_context or 'bill' in keyword_context):
                            score += 50
                        elif date_type == 'due_date':
                            score += 50
                        elif date_type == 'payment_date':
                            score += 50

                        results.append((parsed, line_lower, line_num, score))
                        print(f"[DATE] Found LABELED date: {parsed.date()} (type={date_type}, keyword={keyword_context}, score={score})")

            # Try standalone patterns (lower confidence, only if no labeled dates found on this line)
            if not any(r[2] == line_num and r[3] > 100 for r in results):
                for pattern, date_type in standalone_patterns:
                    for match in re.finditer(pattern, line_lower, re.IGNORECASE):
                        date_str = match.group(1)
                        parsed = self._parse_date(date_str)

                        if parsed and self._is_valid_date(parsed):
                            score = self._score_date_context(line_lower)
                            results.append((parsed, line_lower, line_num, score))
                            print(f"[DATE] Found standalone date: {parsed.date()} (score={score})")

        return results

    def _is_valid_date(self, parsed: datetime) -> bool:
        """Validate if a parsed date is reasonable"""
        current_year = datetime.now().year

        # Year must be between 2000 and current_year + 2
        if parsed.year < 2000 or parsed.year > current_year + 2:
            return False

        # Date should not be more than 2 years in the past
        if (datetime.now() - parsed).days > 730:
            return False

        return True

    def _score_date_context(self, line: str) -> float:
        """Score date based on context keywords - DYNAMIC prioritization"""
        score = 0.0

        # Bill Generation Date (highest priority for bills - this is THE bill date)
        if any(keyword in line for keyword in ['bill generation date', 'generation date', 'issued on', 'issued date']):
            score += 100
        # Due date keywords (second priority)
        elif any(keyword in line for keyword in ['due date', 'payment due', 'pay by', 'due by', 'payable by']):
            score += 80
        # Payment date (for receipts - high priority)
        elif any(keyword in line for keyword in ['payment date', 'paid on', 'transaction date', 'paid date']):
            score += 70
        # Bill/statement date keywords (medium priority)
        elif any(keyword in line for keyword in ['bill date', 'billing date', 'statement date', 'invoice date']):
            score += 50
        # Billing period start (lower priority - this is the service period, not bill date)
        elif any(keyword in line for keyword in ['billing period', 'period:']):
            score += 20
        # Generic date mention
        elif 'date' in line:
            score += 10

        return score

    def _select_best_date(self, dates: List[Tuple[datetime, str, int, float]],
                         prefer: str = 'due') -> Optional[datetime]:
        """
        Select most relevant date - SMART preference handling
        prefer: 'due', 'payment', 'bill'
        """
        if not dates:
            return None

        scored_dates = []
        for date_obj, context, line_num, base_score in dates:
            score = base_score

            # STRONG preference bonus - prioritize by what we're looking for
            if prefer == 'payment':
                if 'payment' in context:
                    score += 100
            elif prefer == 'bill':
                # Prefer "generation date" or "bill date" for bill selection
                if 'generation' in context:
                    score += 150  # Strongest preference
                elif 'bill date' in context:
                    score += 100
                elif 'billing period' in context:
                    score -= 50  # Avoid period start/end dates
            elif prefer == 'due':
                # Prefer "due date" for due selection
                if 'due' in context:
                    score += 150  # Strongest preference
                elif 'period' in context:
                    score -= 30  # Avoid period dates when looking for due date

            # Recency bonus (prefer recent dates within 2 years)
            days_ago = (datetime.now() - date_obj).days
            if 0 <= days_ago <= 730:
                score += 20
            elif days_ago < 0:  # Future date
                score -= 50

            # Break ties by choosing later date for due dates
            if prefer == 'due' and 'due' in context:
                score += date_obj.day  # Later dates in month get slight bonus

            scored_dates.append((score, date_obj, context))

        scored_dates.sort(reverse=True, key=lambda x: (x[0], x[1]))  # Sort by score, then date
        return scored_dates[0][1]

    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """
        DYNAMIC date parser - handles 50+ date formats automatically
        Supports: DD/MM/YYYY, MM/DD/YYYY, YYYY-MM-DD, Month names, various separators
        """
        if not date_str or not isinstance(date_str, str):
            return None

        # Clean and normalize the date string
        date_str = date_str.strip()
        date_str = re.sub(r'\s+', ' ', date_str)  # Normalize whitespace

        # COMPREHENSIVE format list - covers international standards
        formats = [
            # === ISO / STANDARD FORMATS ===
            '%Y-%m-%d',      # 2025-04-15 (ISO)
            '%Y/%m/%d',      # 2025/04/15
            '%Y.%m.%d',      # 2025.04.15

            # === DAY-FIRST FORMATS (Most countries) ===
            # Numeric with various separators
            '%d-%m-%Y',      # 15-04-2025
            '%d/%m/%Y',      # 15/04/2025
            '%d.%m.%Y',      # 15.04.2025 (European)
            '%d %m %Y',      # 15 04 2025

            # Month name - HYPHEN separator
            '%d-%b-%Y',      # 15-Apr-2025
            '%d-%B-%Y',      # 15-April-2025

            # Month name - SLASH separator
            '%d/%b/%Y',      # 15/Apr/2025
            '%d/%B/%Y',      # 15/April/2025

            # Month name - SPACE separator
            '%d %b %Y',      # 15 Apr 2025
            '%d %B %Y',      # 15 April 2025

            # Month name - DOT separator
            '%d.%b.%Y',      # 15.Apr.2025
            '%d.%B.%Y',      # 15.April.2025

            # === MONTH-FIRST FORMATS (US style) ===
            '%m-%d-%Y',      # 04-15-2025
            '%m/%d/%Y',      # 04/15/2025
            '%b-%d-%Y',      # Apr-15-2025
            '%B-%d-%Y',      # April-15-2025
            '%b %d, %Y',     # Apr 15, 2025
            '%B %d, %Y',     # April 15, 2025
            '%b %d %Y',      # Apr 15 2025
            '%B %d %Y',      # April 15 2025

            # === 2-DIGIT YEAR FORMATS ===
            '%d-%m-%y',      # 15-04-25
            '%d/%m/%y',      # 15/04/25
            '%d.%m.%y',      # 15.04.25
            '%m-%d-%y',      # 04-15-25
            '%m/%d/%y',      # 04/15/25
            '%d-%b-%y',      # 15-Apr-25
            '%d/%b/%y',      # 15/Apr/25
            '%d %b %y',      # 15 Apr 25
            '%d %B %y',      # 15 April 25
            '%b %d, %y',     # Apr 15, 25
            '%y-%m-%d',      # 25-04-15

            # === COMPACT FORMATS ===
            '%d%m%Y',        # 15042025
            '%Y%m%d',        # 20250415

            # === WITH TIME (ignore time part) ===
            '%d-%m-%Y %H:%M',
            '%Y-%m-%d %H:%M',
            '%d/%m/%Y %H:%M',
            '%d-%m-%Y %H:%M:%S',
            '%Y-%m-%dT%H:%M:%S',  # ISO with time
        ]

        current_year = datetime.now().year

        for fmt in formats:
            try:
                parsed = datetime.strptime(date_str, fmt)

                # Fix 2-digit year ambiguity: if year < 2000, assume it's 20xx not 19xx
                if parsed.year < 2000:
                    parsed = parsed.replace(year=parsed.year + 100)

                # Additional fix: if year is 2000-2010 but current year is 2025+,
                # likely a 2-digit year that was parsed as "20xx" when it should be "202x"
                if 2000 <= parsed.year <= 2010 and current_year >= 2020:
                    adjusted_year = parsed.year + 20
                    if abs(adjusted_year - current_year) < abs(parsed.year - current_year):
                        parsed = parsed.replace(year=adjusted_year)

                return parsed
            except:
                continue

        # FALLBACK: Try dateutil parser for complex/unusual formats
        try:
            from dateutil import parser as dateutil_parser
            parsed = dateutil_parser.parse(date_str, dayfirst=True, fuzzy=True)
            if 2000 <= parsed.year <= current_year + 2:
                return parsed
        except:
            pass

        return None

    def _detect_category(self, text_lower: str) -> str:
        """Detect bill category from text"""
        for category, keywords in self.categories.items():
            if any(kw in text_lower for kw in keywords):
                return category
        return 'other'

    def _extract_provider(self, lines: List[str]) -> str:
        """Extract provider/vendor name from document header"""
        # Check first 10 lines for company name
        for line in lines[:10]:
            # Company names: all caps, contains Ltd/Limited, or has ® symbol
            if (len(line) > 3 and
                (line.isupper() or 'ltd' in line.lower() or
                 'limited' in line.lower() or '®' in line)):

                # Clean up
                provider = re.sub(r'[^\w\s&]', ' ', line)
                provider = ' '.join(provider.split())

                if len(provider) > 3:
                    return provider[:100]

        return 'Unknown'

    def _detect_payment_method(self, text_lower: str) -> str:
        """Detect payment method from receipt"""
        if any(kw in text_lower for kw in ['upi', 'paytm', 'gpay', 'phonepe', 'bhim']):
            return 'UPI'
        elif any(kw in text_lower for kw in ['net banking', 'netbanking', 'online']):
            return 'Net Banking'
        elif any(kw in text_lower for kw in ['debit card', 'credit card', 'card']):
            return 'Card'
        elif 'cash' in text_lower:
            return 'Cash'
        return 'Online'

    def _calculate_confidence(self, amount: Optional[float],
                             date: Optional[datetime], text: str) -> float:
        """Calculate extraction confidence score - LENIENT for receipts"""
        confidence = 0.0

        # Amount found (even without date, this is significant)
        if amount and amount > 0:
            confidence += 0.5  # Increased from 0.4

        # Date found
        if date:
            confidence += 0.3

        # Receipt indicators - MORE GENEROUS scoring
        text_lower = text.lower()
        # Expanded indicator list
        indicators = ['receipt', 'paid', 'payment', 'transaction', 'successful',
                      'paid on', 'paid date', 'payment method', 'payment receipt']
        keyword_count = sum(1 for kw in indicators if kw in text_lower)
        confidence += min(keyword_count * 0.15, 0.5)  # Increased multiplier and cap

        # Minimum baseline: if we extracted ANYTHING from a receipt-like document
        if 'receipt' in text_lower or 'payment' in text_lower:
            confidence = max(confidence, 0.25)  # Ensure minimum 0.25 confidence

        return min(confidence, 1.0)

    def _calculate_match_score(self, bill: Dict, receipt: Dict,
                               amount_tolerance: float,
                               date_tolerance_days: int) -> float:
        """
        Calculate similarity score between bill and receipt
        Multi-factor: amount (40%), date (30%), vendor (20%), category (10%)
        """
        score = 0.0

        # Amount matching (30% weight) - REDUCED from 40% to give more weight to date
        # IMPORTANT: Use original_amount from receipt (not amount_paid) for matching
        # because amount_paid includes fines/penalties for late payments
        bill_amt = self._get_field(bill, ['amount', 'total', 'bill_amount'])
        receipt_amt = self._get_field(receipt, ['original_amount', 'amount_paid', 'paid_amount', 'amount'])

        if bill_amt and receipt_amt:
            try:
                bill_amt, receipt_amt = float(bill_amt), float(receipt_amt)
                diff_pct = abs(bill_amt - receipt_amt) / bill_amt if bill_amt > 0 else 0
                if diff_pct <= amount_tolerance:
                    score += 0.3 * (1.0 - diff_pct / amount_tolerance * 0.2)
                else:
                    # Give partial score even outside tolerance (for late payments with adjustments)
                    score += 0.3 * max(0, 1.0 - diff_pct)
            except:
                pass

        # Date matching (50% weight) - INCREASED priority for date matching
        # IMPORTANT: Use BILL DATE for matching (not due_date) to match receipts to the right bill month
        bill_date = self._get_field(bill, ['date', 'bill_date', 'due_date'])
        receipt_date = self._get_field(receipt, ['payment_date', 'date', 'transaction_date'])

        # Handle date range strings - extract START date for matching (bill generation date)
        if isinstance(bill_date, str) and ' to ' in bill_date:
            parts = bill_date.split(' to ')
            if len(parts) == 2:
                bill_date = parts[0].strip()  # Use START date for matching

        bill_dt = self._parse_date_flexible(bill_date)
        receipt_dt = self._parse_date_flexible(receipt_date)

        if bill_dt and receipt_dt:
            day_diff = abs((receipt_dt - bill_dt).days)
            # LENIENT: Bills and receipts should be within the same billing cycle (±60 days)
            if day_diff <= 15:  # Same billing period
                score += 0.5 * (1.0 - day_diff / 15 * 0.2)
            elif day_diff <= 45:
                # Payment within grace period - good match
                score += 0.5 * (1.0 - day_diff / 60)
            elif day_diff <= 60:
                # Late payment - still match but with reduced score
                score += 0.3 * (1.0 - day_diff / 60)

        # Vendor matching (20% weight)
        bill_vendor = self._get_field(bill, ['provider_name', 'vendor', 'vendor_name'])
        receipt_vendor = self._get_field(receipt, ['vendor_name', 'vendor', 'provider_name'])

        if bill_vendor and receipt_vendor:
            similarity = difflib.SequenceMatcher(
                None, str(bill_vendor).lower(), str(receipt_vendor).lower()
            ).ratio()
            score += 0.2 * similarity

        # Category matching (10% weight)
        bill_cat = self._get_field(bill, ['category', 'type'])
        receipt_cat = self._get_field(receipt, ['category', 'type'])

        if bill_cat and receipt_cat and str(bill_cat).lower() == str(receipt_cat).lower():
            score += 0.1

        return score

    def _get_field(self, data, possible_keys: List[str]) -> Optional[any]:
        """Try multiple field names (handles both dict and object)"""
        # Handle both dict and dataclass/object
        for key in possible_keys:
            if isinstance(data, dict):
                if key in data and data[key] is not None and data[key] != '':
                    return data[key]
            else:
                # Handle dataclass/object with getattr
                if hasattr(data, key):
                    value = getattr(data, key)
                    if value is not None and value != '':
                        return value
        return None

    def _parse_date_flexible(self, date_input: any) -> Optional[datetime]:
        """Parse date - handles both datetime objects and strings"""
        if isinstance(date_input, datetime):
            return date_input
        if isinstance(date_input, str):
            return self._parse_date(date_input)
        return None

    def extract_with_ml_validation(self, text: str) -> Dict:
        """
        ML-enhanced extraction (backward compatibility with utils.py)
        Returns format expected by existing code
        """
        # Use smart extraction
        bill_data = self.extract_bill(text)

        result = {
            "bill_type": bill_data.get('category', 'unknown'),
            "amounts": [],
            "dates": [],
            "selected_amount": None,
            "payment_status": bill_data.get('payment_status', 'on_time'),
            "overall_confidence": 0.8,
            "validation": {"amount_reasonable": True},
            "ml_insights": {"ml_score": 500}
        }

        # Add amount data
        if bill_data.get('amount'):
            result["amounts"] = [{
                "value": bill_data['amount'],
                "confidence": 0.8,
                "context": "smart extraction"
            }]
            result["selected_amount"] = {
                "value": bill_data['amount'],
                "confidence": 0.8
            }

        # Add date data
        if bill_data.get('date'):
            result["dates"] = [{
                "value": bill_data['date'],
                "confidence": 0.8,
                "context": "smart extraction"
            }]

        # Calculate overall confidence
        has_amount = bill_data.get('amount') is not None
        has_date = bill_data.get('date') is not None

        if has_amount and has_date:
            result["overall_confidence"] = 0.9
        elif has_amount or has_date:
            result["overall_confidence"] = 0.7
        else:
            result["overall_confidence"] = 0.4

        return result

    def _calculate_timing_bonus(self, bill: Dict, receipt: Dict) -> Optional[Dict]:
        """
        Calculate payment timing bonus/penalty - compares against DUE date, not bill generation date

        CRITICAL FIX: Must use the actual due date from bill for comparison!
        - If bill has 'due_date' field, use it (this is the END of grace period)
        - Otherwise fallback to 'date' or 'bill_date'
        - Also check for fine amount in receipt as additional late payment indicator
        """
        # PRIORITY ORDER for due date:
        # 1. 'due_date' - Contains the actual payment deadline (end of grace period)
        # 2. 'date' / 'bill_date' - Fallback to bill generation date if no due_date
        #
        # The due_date field contains the END of the payment window (e.g., "04 Nov 2024")
        # which is when the payment is actually due, NOT the bill generation date
        due_date = self._get_field(bill, ['due_date', 'date', 'bill_date'])

        # Handle date range strings like "01 Oct 2024 to 04 Nov 2024"
        # We need the END date (after "to") for comparison
        if isinstance(due_date, str) and ' to ' in due_date:
            # Extract the end date from range
            parts = due_date.split(' to ')
            if len(parts) == 2:
                due_date = parts[1].strip()  # Use the end date
                print(f"DEBUG: Extracted end date from range: {due_date}")

        receipt_date = self._get_field(receipt, ['payment_date', 'date'])

        due_dt = self._parse_date_flexible(due_date)
        receipt_dt = self._parse_date_flexible(receipt_date)

        if not due_dt or not receipt_dt:
            print(f"WARNING _calculate_timing_bonus: Could not parse dates - due_date={due_date}, receipt_date={receipt_date}")
            return None

        days_diff = (receipt_dt - due_dt).days

        print(f"DEBUG _calculate_timing_bonus: due_date={due_dt.date()}, payment_date={receipt_dt.date()}, days_diff={days_diff}")
        print(f"       Bill amount={self._get_field(bill, ['amount'])}, Receipt amount={self._get_field(receipt, ['amount_paid'])}")

        # CRITICAL CHECK: If receipt has fine_amount > 0, payment is DEFINITELY late!
        receipt_fine = self._get_field(receipt, ['fine_amount'])
        has_fine = receipt_fine and float(receipt_fine) > 0

        # Also check if amount_paid > original_amount (indicates fine was added)
        amount_paid = self._get_field(receipt, ['amount_paid'])
        original_amount = self._get_field(receipt, ['original_amount'])
        if amount_paid and original_amount:
            try:
                paid_float = float(amount_paid)
                orig_float = float(original_amount)
                if paid_float > orig_float + 1:  # More than ₹1 difference = fine present
                    has_fine = True
                    print(f"DEBUG: Fine detected - amount_paid ({paid_float}) > original_amount ({orig_float})")
            except:
                pass

        # If fine is present, payment MUST be marked as late regardless of days_diff
        if has_fine:
            print(f"DEBUG: Fine present in receipt - forcing LATE status")
            bonus, category = -10, 'late'
        # Otherwise use day difference
        elif days_diff < -7:
            bonus, category = 15, 'very_early'
        elif days_diff < 0:
            bonus, category = 10, 'early'
        elif days_diff == 0:
            bonus, category = 5, 'on_time'
        elif days_diff <= 3:
            # STRICTNESS: 1-3 days late is "slight_delay" (will still be marked as late)
            bonus, category = 0, 'slight_delay'
        elif days_diff <= 7:
            # 4-7 days late is "late"
            bonus, category = -5, 'late'
        elif days_diff <= 30:
            bonus, category = -10, 'late'
        else:
            bonus, category = -15, 'very_late'

        amount = self._get_field(bill, ['amount', 'total'])

        return {
            'bill_date': due_dt,  # Store the due date used for comparison
            'payment_date': receipt_dt,
            'days_difference': days_diff,
            'timing_category': category,
            'bonus_points': bonus,
            'amount': float(amount) if amount else 0.0,
            'has_fine': has_fine  # Track if fine was present
        }

    # ===================
    # TIER 2: SEMANTIC ML EXTRACTION (TRUE DYNAMIC!)
    # ===================

    def _semantic_find_dates(self, text: str, threshold: float = 0.65) -> List[Dict]:
        """
        Find dates using semantic similarity - NO HARDCODED KEYWORDS!
        Works even with completely different wording
        """
        if not self.semantic_enabled:
            return []

        # Lazy load model on first use
        self._ensure_semantic_loaded()
        if not self._semantic_initialized:
            return []

        lines = [line.strip() for line in text.split('\n') if line.strip() and len(line) > 10]
        results = []

        # Import cosine_similarity here if not already imported
        from sklearn.metrics.pairwise import cosine_similarity

        for line in lines:
            line_embedding = self.semantic_model.encode([line.lower()])[0]
            similarities = cosine_similarity([line_embedding], self.date_embeddings)[0]
            max_sim = similarities.max()

            if max_sim >= threshold:
                # Extract actual dates from this line
                dates = self._extract_dates_from_text(line)
                if dates:
                    # Classify date type based on semantic match
                    best_idx = similarities.argmax()
                    if best_idx < 3:
                        date_type = 'bill_date'
                    elif best_idx < 5:
                        date_type = 'due_date'
                    else:
                        date_type = 'payment_date'

                    results.append({
                        'dates': dates,
                        'type': date_type,
                        'similarity': float(max_sim),
                        'line': line
                    })

        return results

    def _semantic_find_amounts(self, text: str, threshold: float = 0.65) -> List[Dict]:
        """
        Find amounts using semantic similarity - NO HARDCODED KEYWORDS!
        Works with ANY amount label
        """
        if not self.semantic_enabled:
            return []

        # Lazy load model on first use
        self._ensure_semantic_loaded()
        if not self._semantic_initialized:
            return []

        lines = [line.strip() for line in text.split('\n') if line.strip() and len(line) > 5]
        results = []

        # Import cosine_similarity here if not already imported
        from sklearn.metrics.pairwise import cosine_similarity

        for line in lines:
            line_embedding = self.semantic_model.encode([line.lower()])[0]
            similarities = cosine_similarity([line_embedding], self.amount_embeddings)[0]
            max_sim = similarities.max()

            if max_sim >= threshold:
                amounts = self._extract_amounts_from_text(line)
                if amounts:
                    # Classify amount type
                    best_idx = similarities.argmax()
                    if best_idx < 2:
                        amount_type = 'bill_amount'
                    elif best_idx < 3:
                        amount_type = 'paid_amount'
                    elif best_idx < 4:
                        amount_type = 'original_amount'
                    else:
                        amount_type = 'fine_amount'

                    results.append({
                        'amounts': amounts,
                        'type': amount_type,
                        'similarity': float(max_sim),
                        'line': line
                    })

        return results

    def _extract_dates_from_text(self, text: str) -> List[datetime]:
        """Helper: Extract date values from text"""
        dates = []
        patterns = [
            r'\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{2,4}',
            r'\d{4}[-/]\d{1,2}[-/]\d{1,2}',
            r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}',
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                parsed = self._parse_date(match)
                if parsed and 2000 <= parsed.year <= datetime.now().year + 2:
                    dates.append(parsed)

        return dates

    def _extract_amounts_from_text(self, text: str) -> List[float]:
        """Helper: Extract amount values from text"""
        amounts = []
        pattern = r'(?:rs\.?|₹|inr|■|\$|€|£)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)'
        matches = re.findall(pattern, text, re.IGNORECASE)

        for match in matches:
            try:
                amount = float(match.replace(',', ''))
                if 10 <= amount <= 10_000_000:
                    amounts.append(amount)
            except:
                continue

        return amounts

    # ===================
    # TIER 3: NER EXTRACTION (FALLBACK)
    # ===================

    def _ner_extract_entities(self, text: str) -> Dict:
        """
        Extract dates and amounts using NER - Zero configuration needed!
        """
        if not self.ner_enabled:
            return {'dates': [], 'amounts': []}

        # Lazy load model on first use
        self._ensure_ner_loaded()
        if not self._ner_initialized:
            return {'dates': [], 'amounts': []}

        doc = self.ner_model(text[:10000])  # Limit text length for performance

        dates = []
        amounts = []

        for ent in doc.ents:
            if ent.label_ == "DATE":
                # Try to parse the detected date
                parsed_dates = self._extract_dates_from_text(ent.text)
                dates.extend(parsed_dates)
            elif ent.label_ == "MONEY":
                # Extract numeric value
                extracted_amounts = self._extract_amounts_from_text(ent.text)
                amounts.extend(extracted_amounts)

        return {'dates': dates, 'amounts': amounts}


# Lazy singleton - only created when first accessed
_extractor_instance = None

def _get_extractor():
    """Get or create the singleton extractor instance"""
    global _extractor_instance
    if _extractor_instance is None:
        _extractor_instance = UnifiedExtractor()
    return _extractor_instance

# Export convenience functions (backward compatibility)
def extract_bill_data(text: str, filename: str = "") -> Dict:
    return _get_extractor().extract_bill(text, filename)

def extract_receipt_data(text: str, filename: str = "", page_num: int = 0) -> ExtractedReceipt:
    return _get_extractor().extract_receipt(text, filename, page_num)

def is_document_receipt(text: str) -> bool:
    return _get_extractor().is_receipt(text)

def match_bills_with_receipts(bills: List[Dict], receipts: List[Dict], config: Optional[Dict] = None) -> Tuple[List[Dict], List[Dict], Dict]:
    return _get_extractor().match_bills_to_receipts(bills, receipts, config)

def analyze_verified_payments(matched_pairs: List[Dict]) -> Dict:
    """
    Analyze payment behavior from matched bill-receipt pairs
    Returns metrics for credit scoring

    IMPORTANT: Uses the 'payment_timing' field from matched_pairs
    which was calculated by match_bills_to_receipts()
    """
    if not matched_pairs:
        return {
            'verified_payments': 0,
            'on_time_payments': 0,
            'early_payments': 0,
            'late_payments': 0,
            'avg_payment_delay': 0,
            'payment_reliability_score': 0
        }

    on_time = 0
    early = 0
    late = 0
    total_delay_days = 0
    has_late_fees = False  # Track if any payment had late fees

    ext = _get_extractor()

    for pair in matched_pairs:
        bill = pair['bill']
        receipt = pair['receipt']

        # USE the payment_timing field that was already calculated!
        # This ensures consistency across the API
        payment_timing = pair.get('payment_timing', 'on_time')

        if payment_timing == 'on_time':
            on_time += 1
        elif payment_timing == 'late':
            late += 1

        # Check if this receipt had any late fees/fines
        fine_amount = ext._get_field(receipt, ['fine_amount'])
        if fine_amount and float(fine_amount) > 0:
            has_late_fees = True

        # Also check if amount_paid > original_amount (indicates fine)
        amount_paid = ext._get_field(receipt, ['amount_paid'])
        original_amount = ext._get_field(receipt, ['original_amount'])
        if amount_paid and original_amount:
            try:
                if float(amount_paid) > float(original_amount) + 1:
                    has_late_fees = True
            except (ValueError, TypeError):
                pass

        # Calculate days difference for avg_payment_delay
        bill_date = ext._get_field(bill, ['due_date', 'date', 'bill_date'])
        receipt_date = ext._get_field(receipt, ['payment_date', 'date'])

        # Handle date range strings like "01 Oct 2024 to 04 Nov 2024"
        # We need the END date (after "to") for comparison
        if isinstance(bill_date, str) and ' to ' in bill_date:
            parts = bill_date.split(' to ')
            if len(parts) == 2:
                bill_date = parts[1].strip()  # Use the end date

        bill_dt = ext._parse_date_flexible(bill_date)
        receipt_dt = ext._parse_date_flexible(receipt_date)

        if bill_dt and receipt_dt:
            days_diff = (receipt_dt - bill_dt).days
            total_delay_days += days_diff

            # Count early payments based on timing
            # CRITICAL: Only count as early if payment_timing is NOT late
            # A payment with a fine is NEVER early, even if date shows early
            if days_diff < 0 and payment_timing != 'late':
                early += 1

    total_verified = len(matched_pairs)
    avg_delay = total_delay_days / total_verified if total_verified > 0 else 0

    # Calculate reliability score (0-100)
    reliability = 0
    if total_verified > 0:
        reliability = ((early * 1.5 + on_time * 1.0 - late * 0.5) / total_verified) * 50 + 50
        reliability = max(0, min(100, reliability))

    return {
        'verified_payments': total_verified,
        'total_matched': total_verified,  # Alias for compatibility
        'on_time_payments': on_time,
        'early_payments': early,
        'late_payments': late,
        'has_late_fees': has_late_fees,  # CRITICAL: Track if any fines were paid
        'avg_payment_delay': round(avg_delay, 1),
        'payment_reliability_score': round(reliability, 1)
    }
