# app/intelligent_extractor.py - AI-Powered Document Understanding
import re
import json
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass


@dataclass
class ExtractedField:
    """Represents an extracted field with confidence scoring"""
    field_name: str
    value: any
    confidence: float
    extraction_method: str
    context: str = ""


class IntelligentDocumentExtractor:
    """ML-Powered Document Understanding System"""

    def __init__(self):
        self.config = self._load_config()
        self.learned_patterns = self._load_learned_patterns()
        self.bill_patterns = self._load_bill_patterns()
        self.field_extractors = self._initialize_extractors()

    def _load_config(self) -> Dict:
        """Load configuration for dynamic bill types"""
        try:
            import json
            with open('config/rules.json', 'r') as f:
                return json.load(f)
        except:
            return {}

    def _load_learned_patterns(self) -> Dict:
        """Load learned patterns for bill detection"""
        try:
            import json
            with open('data/learned_bill_patterns.json', 'r') as f:
                return json.load(f)
        except:
            return {}

    def _load_bill_patterns(self) -> Dict:
        """Load pre-trained patterns for different bill types"""
        patterns = {
            "electricity_bill": {
                "keywords": ["electricity", "power", "energy", "kwh", "units", "meter", "current", "voltage"],
                "amount_patterns": [
                    r"total\s+amount[:\s]*(?:rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
                    r"bill\s+amount[:\s]*(?:rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
                    r"amount\s+due[:\s]*(?:rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
                    r"current\s+charges[:\s]*(?:rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)"
                ],
                "date_patterns": [
                    r"bill\s+date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",
                    r"billing\s+date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",
                    r"issue\s+date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})"
                ],
                "payment_status_indicators": [
                    r"payment\s+status[:\s]*(paid|unpaid|pending|overdue)",
                    r"status[:\s]*(paid|unpaid|pending|overdue)",
                    r"(paid\s+on\s+time|payment\s+delayed|overdue)"
                ]
            },
            "mobile_bill": {
                "keywords": ["mobile", "phone", "cellular", "airtime", "data", "sms", "call"],
                "amount_patterns": [
                    r"amount\s*\(inr\)\s*[■n]\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",  # Match "Amount (INR) ■670" or "Amount (INR) n670"
                    r"[■n]\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",  # Match "■670" or "n670"
                    r"total\s+bill[:\s]*(?:rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
                    r"amount\s+payable[:\s]*(?:rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
                    r"bill\s+amount[:\s]*(?:rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)"
                ],
                "date_patterns": [
                    r"bill\s+date[:\s]*(\d{4}-\d{1,2}-\d{1,2})",  # 2025-04-05
                    r"bill\s+date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",  # 05/04/2025 or 05-04-2025
                    r"due\s+date[:\s]*(\d{4}-\d{1,2}-\d{1,2})",  # Due Date: 2025-04-15
                    r"due\s+date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",
                    r"statement\s+date[:\s]*(\d{4}-\d{1,2}-\d{1,2})",
                    r"statement\s+date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",
                    r"payment\s+date[:\s]*(\d{4}-\d{1,2}-\d{1,2})",  # Payment Date: 2025-04-13
                    r"payment\s+date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",
                    r"(\d{4}-\d{1,2}-\d{1,2})",  # Generic YYYY-MM-DD
                    r"(\d{1,2}[-/]\d{1,2}[-/]\d{4})",  # Generic DD/MM/YYYY or DD-MM-YYYY
                    r"(\d{1,2}\s+[a-zA-Z]{3,9}\s+\d{4})",  # 15 April 2025 or 15 Apr 2025
                    r"([a-zA-Z]{3,9}\s+\d{1,2},?\s+\d{4})"  # April 15, 2025 or Apr 15 2025
                ],
                "payment_status_indicators": [
                    r"payment\s+status[:\s]*(on-time|paid|unpaid|pending|overdue)",
                    r"status[:\s]*(on-time|paid|unpaid|pending|overdue)"
                ]
            },
            "water_bill": {
                "keywords": ["water", "sewerage", "drainage", "municipal", "corporation"],
                "amount_patterns": [
                    r"total\s+amount[:\s]*(?:rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
                    r"water\s+charges[:\s]*(?:rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)"
                ]
            }
        }

        # Add dynamic bill types from config
        dynamic_bills = self.config.get("alternative_credit_system", {}).get("dynamic_bill_types", {})
        for bill_type, config in dynamic_bills.items():
            if bill_type not in ["description", "example_format"] and config.get("enabled", False):
                patterns[bill_type] = {
                    "keywords": config.get("keywords", []),
                    "amount_patterns": config.get("amount_patterns", []),
                    "date_patterns": config.get("date_patterns", [])
                }

        return patterns

    def _initialize_extractors(self) -> Dict:
        """Initialize ML-based field extractors"""
        return {
            "amount": self._extract_amount_intelligent,
            "date": self._extract_date_intelligent,
            "payment_status": self._extract_payment_status_intelligent,
            "bill_type": self._classify_bill_type_ml,
            "due_date": self._extract_due_date_intelligent
        }

    def extract_all_fields(self, text: str) -> Dict[str, ExtractedField]:
        """Extract all fields using ML-powered analysis"""
        results = {}

        # Preprocess text for better extraction
        processed_text = self._preprocess_text(text)

        # Classify bill type first (helps with targeted extraction)
        bill_type = self._classify_bill_type_ml(processed_text)
        results["bill_type"] = bill_type

        # Extract fields based on bill type
        for field_name, extractor in self.field_extractors.items():
            if field_name != "bill_type":  # Already extracted
                try:
                    field_result = extractor(processed_text, bill_type.value)
                    if field_result:
                        results[field_name] = field_result
                except Exception as e:
                    # Log error but continue extraction
                    results[field_name] = ExtractedField(
                        field_name=field_name,
                        value=None,
                        confidence=0.0,
                        extraction_method="error",
                        context=f"Error: {str(e)}"
                    )

        return results

    def _preprocess_text(self, text: str) -> str:
        """Clean and normalize text for better extraction"""
        # Remove extra whitespace
        cleaned = re.sub(r'\s+', ' ', text)

        # Normalize currency symbols
        cleaned = re.sub(r'(?:rs\.?|rupees?)', '₹', cleaned, flags=re.IGNORECASE)

        # Fix common OCR errors
        ocr_fixes = {
            'O': '0',  # OCR often confuses O with 0 in numbers
            'l': '1',  # lowercase l confused with 1
            'S': '5',  # S confused with 5 in amounts
        }

        # Apply fixes only in numeric contexts
        cleaned = re.sub(r'(\d+)[Ol](\d+)', lambda m: m.group(0).replace('O', '0').replace('l', '1'), cleaned)

        return cleaned

    def _extract_amount_intelligent(self, text: str, bill_type: str) -> Optional[ExtractedField]:
        """ML-Enhanced amount extraction with context awareness"""
        patterns = []

        # Get bill-specific patterns
        if bill_type in self.bill_patterns and "amount_patterns" in self.bill_patterns[bill_type]:
            patterns.extend(self.bill_patterns[bill_type]["amount_patterns"])

        # Add generic patterns (including special symbols like ■ or n from OCR)
        patterns.extend([
            r"amount\s*\(inr\)\s*[■n]\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",  # Amount (INR) ■670 or Amount (INR) n670
            r"[■n]\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",  # ■670 or n670
            r"(?:total|amount|bill|due|payable)[:\s]*(?:rs\.?|₹)?\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
            r"₹\s*(\d+(?:,\d{3})*(?:\.\d{2})?)",
            r"(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:rs\.?|₹|only)"
        ])

        candidates = []

        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                amount_str = match.group(1)
                try:
                    # Clean and convert amount
                    amount = float(amount_str.replace(',', ''))

                    # Calculate confidence based on context
                    context = text[max(0, match.start()-50):match.end()+50]
                    confidence = self._calculate_amount_confidence(amount, context, bill_type)

                    candidates.append({
                        'amount': amount,
                        'confidence': confidence,
                        'context': context.strip(),
                        'method': f'pattern_{patterns.index(pattern)}'
                    })
                except ValueError:
                    continue

        # Return best candidate
        if candidates:
            best = max(candidates, key=lambda x: x['confidence'])
            return ExtractedField(
                field_name="amount",
                value=best['amount'],
                confidence=best['confidence'],
                extraction_method=best['method'],
                context=best['context']
            )

        return None

    def _calculate_amount_confidence(self, amount: float, context: str, bill_type: str) -> float:
        """Calculate confidence score for extracted amount"""
        confidence = 0.5  # Base confidence

        # Amount range validation
        if bill_type == "electricity_bill":
            if 500 <= amount <= 50000:
                confidence += 0.3
        elif bill_type == "mobile_bill":
            if 100 <= amount <= 10000:
                confidence += 0.3
        elif bill_type == "water_bill":
            if 200 <= amount <= 20000:
                confidence += 0.3

        # Context validation
        positive_indicators = ["total", "amount", "due", "payable", "bill"]
        negative_indicators = ["previous", "balance", "advance", "deposit"]

        context_lower = context.lower()
        for indicator in positive_indicators:
            if indicator in context_lower:
                confidence += 0.1

        for indicator in negative_indicators:
            if indicator in context_lower:
                confidence -= 0.2

        return min(1.0, max(0.0, confidence))

    def _extract_date_intelligent(self, text: str, bill_type: str) -> Optional[ExtractedField]:
        """Smart date extraction with validation using dynamic patterns"""
        # Get bill-specific date patterns
        date_patterns = []
        if bill_type in self.bill_patterns and "date_patterns" in self.bill_patterns[bill_type]:
            date_patterns.extend(self.bill_patterns[bill_type]["date_patterns"])

        # Add generic date patterns as fallback
        date_patterns.extend([
            r"(?:bill|issue|statement)\s+date[:\s]*(\d{4}-\d{1,2}-\d{1,2})",  # YYYY-MM-DD
            r"(?:bill|issue|statement)\s+date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",  # DD/MM/YYYY
            r"(?:due|payment)\s+date[:\s]*(\d{4}-\d{1,2}-\d{1,2})",  # YYYY-MM-DD
            r"(?:due|payment)\s+date[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",  # DD/MM/YYYY
            r"(\d{4}-\d{1,2}-\d{1,2})",  # Generic YYYY-MM-DD
            r"(\d{1,2}[-/]\d{1,2}[-/]\d{4})"  # Generic DD/MM/YYYY
        ])

        candidates = []

        for pattern in date_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                date_str = match.group(1)
                try:
                    # Try multiple date formats - including YYYY-MM-DD format from mobile bills
                    for fmt in ['%Y-%m-%d', '%d-%m-%Y', '%d/%m/%Y', '%m/%d/%Y', '%Y/%m/%d']:
                        try:
                            parsed_date = datetime.strptime(date_str, fmt)

                            # Validate date reasonableness
                            now = datetime.now()
                            if parsed_date <= now and parsed_date >= now - timedelta(days=365):
                                context = text[max(0, match.start()-30):match.end()+30]
                                confidence = self._calculate_date_confidence(parsed_date, context)

                                candidates.append({
                                    'date': parsed_date,
                                    'confidence': confidence,
                                    'context': context.strip(),
                                    'method': f'format_{fmt}'
                                })
                                break
                        except ValueError:
                            continue
                except:
                    continue

        if candidates:
            best = max(candidates, key=lambda x: x['confidence'])
            return ExtractedField(
                field_name="date",
                value=best['date'],
                confidence=best['confidence'],
                extraction_method=best['method'],
                context=best['context']
            )

        return None

    def _calculate_date_confidence(self, date: datetime, context: str) -> float:
        """Calculate confidence for extracted date"""
        confidence = 0.6

        # Recent dates are more likely to be bill dates
        days_ago = (datetime.now() - date).days
        if days_ago <= 90:
            confidence += 0.3
        elif days_ago <= 180:
            confidence += 0.1

        # Context validation
        if any(word in context.lower() for word in ['bill', 'date', 'issue', 'statement']):
            confidence += 0.2

        return min(1.0, confidence)

    def _extract_payment_status_intelligent(self, text: str, bill_type: str) -> Optional[ExtractedField]:
        """AI-powered payment status detection"""
        status_patterns = [
            (r"(?:payment\s+)?status[:\s]*(paid|unpaid|pending|overdue|late)", 0.9),
            (r"(paid\s+on\s+time|payment\s+delayed|overdue|late\s+payment)", 0.8),
            (r"(late\s+fee|penalty|interest\s+charges)", 0.7),  # Indicates late payment
            (r"payment\s+received", 0.6)  # Indicates paid
        ]

        for pattern, base_confidence in status_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                status_text = match.group(1).lower()

                # Determine status
                if any(word in status_text for word in ['paid', 'received']) and 'late' not in status_text:
                    status = "on_time"
                elif any(word in status_text for word in ['late', 'overdue', 'delayed', 'penalty']):
                    status = "late"
                else:
                    status = "unknown"

                return ExtractedField(
                    field_name="payment_status",
                    value=status,
                    confidence=base_confidence,
                    extraction_method="pattern_matching",
                    context=match.group(0)
                )

        # Default to on_time if no explicit late indicators
        return ExtractedField(
            field_name="payment_status",
            value="on_time",
            confidence=0.4,
            extraction_method="default",
            context="No explicit status found"
        )

    def _classify_bill_type_ml(self, text: str) -> ExtractedField:
        """Enhanced ML-based bill type classification with dynamic and learned patterns"""
        text_lower = text.lower()
        scores = {}

        # Check predefined patterns
        for bill_type, config in self.bill_patterns.items():
            score = 0
            keyword_matches = 0

            # Keyword scoring
            for keyword in config["keywords"]:
                count = text_lower.count(keyword.lower())
                score += count * 2
                if count > 0:
                    keyword_matches += 1

            # Bonus for multiple keyword matches
            if keyword_matches >= 2:
                score += 5

            scores[bill_type] = score

        # Check learned patterns
        for bill_type, learned_data in self.learned_patterns.items():
            if bill_type not in scores:
                scores[bill_type] = 0

            # Score based on learned frequent terms
            for term, frequency in learned_data.get("frequent_terms", {}).items():
                if term in text_lower:
                    scores[bill_type] += frequency * 0.5

        # Check for generic bill indicators
        generic_indicators = ["bill", "invoice", "statement", "amount", "due", "payment", "total"]
        generic_score = sum(2 for indicator in generic_indicators if indicator in text_lower)

        # Check if it has bill structure but unknown type
        if generic_score >= 6 and max(scores.values()) if scores else 0 < 3:
            scores["generic_bill"] = generic_score

        # Determine best match
        if scores:
            best_type = max(scores, key=scores.get)
            max_score = scores[best_type]

            if max_score > 0:
                confidence = min(0.95, max_score / 10.0)

                # Learn from this detection for future improvement
                if confidence > 0.7:
                    self._learn_bill_pattern(text, best_type)

                return ExtractedField(
                    field_name="bill_type",
                    value=best_type,
                    confidence=confidence,
                    extraction_method="enhanced_ml_classification",
                    context=f"Scores: {scores}"
                )

        # Default to unknown
        return ExtractedField(
            field_name="bill_type",
            value="unknown",
            confidence=0.2,
            extraction_method="default",
            context="No clear bill type indicators"
        )

    def _extract_due_date_intelligent(self, text: str, bill_type: str) -> Optional[ExtractedField]:
        """Extract due date with smart validation"""
        due_patterns = [
            r"due\s+(?:date|by)[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",
            r"pay\s+by[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})",
            r"payment\s+due[:\s]*(\d{1,2}[-/]\d{1,2}[-/]\d{4})"
        ]

        for pattern in due_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                date_str = match.group(1)
                try:
                    for fmt in ['%d-%m-%Y', '%d/%m/%Y']:
                        try:
                            due_date = datetime.strptime(date_str, fmt)

                            # Due dates should be in the future or recent past
                            now = datetime.now()
                            if due_date >= now - timedelta(days=60):
                                return ExtractedField(
                                    field_name="due_date",
                                    value=due_date,
                                    confidence=0.8,
                                    extraction_method="pattern_matching",
                                    context=match.group(0)
                                )
                        except ValueError:
                            continue
                except:
                    continue

        return None

    def _learn_bill_pattern(self, text: str, bill_type: str):
        """Learn patterns from successfully detected bills for future improvement"""
        try:
            import os
            import json

            text_lower = text.lower()

            # Extract frequent terms (2-3 word phrases)
            words = text_lower.split()
            phrases = {}
            for i in range(len(words) - 2):
                phrase = ' '.join(words[i:i+3])
                if len(phrase) > 10 and len(phrase) < 50:
                    phrases[phrase] = phrases.get(phrase, 0) + 1

            # Update learned patterns
            if bill_type not in self.learned_patterns:
                self.learned_patterns[bill_type] = {
                    "frequent_terms": {},
                    "patterns": [],
                    "sample_count": 0
                }

            # Update frequent terms
            for phrase, count in phrases.items():
                if count > 1:  # Only learn repeated phrases
                    current = self.learned_patterns[bill_type]["frequent_terms"].get(phrase, 0)
                    self.learned_patterns[bill_type]["frequent_terms"][phrase] = current + count

            # Increment sample count
            self.learned_patterns[bill_type]["sample_count"] += 1

            # Save learned patterns every 5 samples for efficiency
            if self.learned_patterns[bill_type]["sample_count"] % 5 == 0:
                self._save_learned_patterns()

        except Exception as e:
            print(f"Learning error: {e}")

    def _save_learned_patterns(self):
        """Save learned patterns to file"""
        try:
            import os
            import json

            learning_data_path = "data/learned_bill_patterns.json"
            os.makedirs(os.path.dirname(learning_data_path), exist_ok=True)

            with open(learning_data_path, 'w') as f:
                json.dump(self.learned_patterns, f, indent=2)
        except Exception as e:
            print(f"Error saving learned patterns: {e}")

    def extract_with_ml_validation(self, text: str) -> Dict:
        """Main extraction method compatible with existing code"""
        # Extract all fields
        extracted_fields = self.extract_all_fields(text)

        # Convert to format expected by existing code
        result = {
            "bill_type": extracted_fields.get("bill_type", ExtractedField("bill_type", "unknown", 0.2, "default")).value,
            "amounts": [],
            "dates": [],
            "payment_status": extracted_fields.get("payment_status", ExtractedField("payment_status", "on_time", 0.5, "default")).value,
            "overall_confidence": 0.5
        }

        # Add amount data
        if "amount" in extracted_fields:
            amount_field = extracted_fields["amount"]
            result["amounts"] = [{
                "value": amount_field.value,
                "confidence": amount_field.confidence,
                "context": amount_field.context
            }]

        # Add date data
        if "date" in extracted_fields:
            date_field = extracted_fields["date"]
            result["dates"] = [{
                "value": date_field.value,
                "confidence": date_field.confidence,
                "context": date_field.context
            }]

        # Calculate overall confidence
        confidences = [field.confidence for field in extracted_fields.values()]
        result["overall_confidence"] = sum(confidences) / len(confidences) if confidences else 0.3

        return result


# Global instance for use across the application
intelligent_extractor = IntelligentDocumentExtractor()