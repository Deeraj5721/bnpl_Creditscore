"""
Document Labeling Tool for Training TRUE ML Models

This tool helps label documents to create training data:
1. Document type (bill/receipt)
2. Category (electricity/mobile/rent)
3. Payment timing (on_time/late)
4. Entity labels (amounts, dates, bill numbers)
"""
import os
import sys
import json
import pdfplumber
from pathlib import Path
from datetime import datetime

# Configure UTF-8 for Windows
if sys.platform == 'win32':
    os.system('chcp 65001 >nul 2>&1')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

class DocumentLabeler:
    """Interactive tool for labeling documents"""

    def __init__(self, output_dir="data/labeled_docs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.labeled_data = []

    def extract_text_from_pdf(self, pdf_path):
        """Extract text from PDF"""
        text = ""
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            print(f"Error extracting text: {e}")
        return text

    def label_document(self, pdf_path):
        """Label a single document interactively"""
        print("\n" + "="*70)
        print(f"Labeling: {os.path.basename(pdf_path)}")
        print("="*70)

        # Extract text
        text = self.extract_text_from_pdf(pdf_path)

        # Show preview
        print("\nDocument Preview:")
        print("-"*70)
        print(text[:500] + "..." if len(text) > 500 else text)
        print("-"*70)

        # Get labels
        print("\n📝 Label this document:")

        # Document type
        print("\n1. Document Type:")
        print("   a) bill")
        print("   b) receipt")
        doc_type = input("   Enter (a/b): ").strip().lower()
        doc_type = 'bill' if doc_type == 'a' else 'receipt'

        # Category
        print("\n2. Category:")
        print("   a) electricity_bill")
        print("   b) mobile_bill")
        print("   c) rent_receipt")
        print("   d) water_bill")
        print("   e) gas_bill")
        category_map = {'a': 'electricity_bill', 'b': 'mobile_bill',
                       'c': 'rent_receipt', 'd': 'water_bill', 'e': 'gas_bill'}
        category_choice = input("   Enter (a/b/c/d/e): ").strip().lower()
        category = category_map.get(category_choice, 'electricity_bill')

        # Payment timing (only for receipts or bills with receipts)
        payment_timing = None
        if doc_type == 'receipt' or 'payment' in text.lower():
            print("\n3. Payment Timing:")
            print("   a) on_time")
            print("   b) late")
            timing_choice = input("   Enter (a/b): ").strip().lower()
            payment_timing = 'on_time' if timing_choice == 'a' else 'late'

        # Key entities
        print("\n4. Key Entities (optional - press Enter to skip):")
        bill_amount = input("   Bill Amount (e.g., 1650.00): ").strip()
        due_date = input("   Due Date (e.g., 20 May 2025): ").strip()
        payment_date = input("   Payment Date (e.g., 17 May 2025): ").strip()
        fine_amount = input("   Fine Amount (e.g., 100.00 or 0): ").strip()

        # Create labeled data
        labeled_doc = {
            'filename': os.path.basename(pdf_path),
            'filepath': pdf_path,
            'text': text,
            'labels': {
                'document_type': doc_type,
                'category': category,
                'payment_timing': payment_timing,
                'entities': {
                    'bill_amount': float(bill_amount) if bill_amount else None,
                    'due_date': due_date if due_date else None,
                    'payment_date': payment_date if payment_date else None,
                    'fine_amount': float(fine_amount) if fine_amount else 0.0
                }
            },
            'labeled_at': datetime.now().isoformat()
        }

        self.labeled_data.append(labeled_doc)

        print("\n✓ Document labeled successfully!")
        return labeled_doc

    def label_directory(self, directory):
        """Label all PDFs in a directory"""
        pdf_files = list(Path(directory).glob("**/*.pdf"))

        print(f"\n🔍 Found {len(pdf_files)} PDF files")
        print("\nStarting labeling process...")
        print("(You can press Ctrl+C to stop at any time)")

        for i, pdf_path in enumerate(pdf_files, 1):
            print(f"\n[{i}/{len(pdf_files)}]")
            try:
                self.label_document(str(pdf_path))
            except KeyboardInterrupt:
                print("\n\n⚠️ Labeling interrupted by user")
                break
            except Exception as e:
                print(f"\n❌ Error labeling document: {e}")
                continue

        self.save_labels()

    def save_labels(self):
        """Save labeled data to JSON"""
        output_path = os.path.join(self.output_dir, "labeled_data.json")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.labeled_data, f, indent=2, ensure_ascii=False)

        print(f"\n💾 Saved {len(self.labeled_data)} labeled documents to:")
        print(f"   {output_path}")

        # Summary
        print("\n📊 Summary:")
        doc_types = {}
        categories = {}
        timings = {}

        for doc in self.labeled_data:
            doc_type = doc['labels']['document_type']
            category = doc['labels']['category']
            timing = doc['labels'].get('payment_timing')

            doc_types[doc_type] = doc_types.get(doc_type, 0) + 1
            categories[category] = categories.get(category, 0) + 1
            if timing:
                timings[timing] = timings.get(timing, 0) + 1

        print(f"   Document Types: {doc_types}")
        print(f"   Categories: {categories}")
        print(f"   Payment Timings: {timings}")

def quick_label_test_files():
    """
    Quick labeling for all bill files
    Auto-labels CategoryA_OnTime and CategoryB_LatePayers bills
    """
    print("="*70)
    print("Quick Labeling Tool - Auto-Labeling All Bills")
    print("="*70)

    labeler = DocumentLabeler()

    testing_files_dir = Path("Testing Files")

    if not testing_files_dir.exists():
        print(f"❌ Error: {testing_files_dir} not found!")
        return

    # Find all bill PDFs
    bill_files = sorted(testing_files_dir.glob("*_bill.pdf"))

    print(f"\n🔍 Found {len(bill_files)} bill files")
    print("\n📝 Auto-labeling bills based on Payment Status...")
    print("="*70)

    for bill_path in bill_files:
        # Extract text
        text = labeler.extract_text_from_pdf(str(bill_path))

        if not text:
            continue

        # Determine payment timing from bill text
        text_lower = text.lower()

        # Check for explicit late payment indicators
        if 'paid late' in text_lower:
            timing = 'late'
        elif 'payment status: paid on-time' in text_lower:
            timing = 'on_time'
        elif 'fine: rs 0' in text_lower or 'fine: rs0' in text_lower:
            timing = 'on_time'
        else:
            # Check for fine amount
            timing = 'on_time'  # default
            if 'fine: rs' in text_lower:
                try:
                    fine_text = text_lower.split('fine: rs')[1].split()[0].strip()
                    fine_amount = int(fine_text)
                    if fine_amount > 0:
                        timing = 'late'
                except:
                    pass

        # Extract fine amount
        fine_amount = 0.0
        if 'fine: rs' in text_lower:
            try:
                fine_text = text_lower.split('fine: rs')[1].split()[0].strip()
                fine_amount = float(fine_text)
            except:
                pass

        # Create labeled document
        labeled_doc = {
            'filename': bill_path.name,
            'filepath': str(bill_path),
            'text': text,
            'labels': {
                'document_type': 'bill',
                'category': 'electricity_bill',
                'payment_timing': timing,
                'entities': {
                    'bill_amount': None,
                    'due_date': None,
                    'fine_amount': fine_amount
                }
            },
            'labeled_at': datetime.now().isoformat()
        }

        labeler.labeled_data.append(labeled_doc)

        # Show progress
        status = "✓ LATE" if timing == 'late' else "✓ ON-TIME"
        fine_str = f"(Fine: Rs {fine_amount})" if fine_amount > 0 else ""
        print(f"{status}: {bill_path.name} {fine_str}")

    # Save
    labeler.save_labels()

    print("\n" + "="*70)
    print("✅ Auto-labeling complete!")
    print("="*70)
    print(f"\n🎯 Created {len(labeler.labeled_data)} training examples")

    # Count timings
    late_count = sum(1 for doc in labeler.labeled_data if doc['labels']['payment_timing'] == 'late')
    ontime_count = len(labeler.labeled_data) - late_count

    print(f"\n📊 Summary:")
    print(f"   • On-Time payments: {ontime_count}")
    print(f"   • Late payments: {late_count}")
    print(f"   • Total: {len(labeler.labeled_data)}")

    print("\n🚀 Next step: Train the ML model")
    print("   py tools/train_payment_ai.py")

if __name__ == "__main__":
    import sys

    print("\n" + "="*70)
    print("Document Labeling Tool")
    print("="*70)

    print("\nChoose an option:")
    print("1. Quick label test files (auto-labels your known test PDFs)")
    print("2. Label files in a directory (interactive)")
    print("3. Exit")

    choice = input("\nEnter (1/2/3): ").strip()

    if choice == '1':
        quick_label_test_files()
    elif choice == '2':
        directory = input("\nEnter directory path: ").strip()
        if os.path.exists(directory):
            labeler = DocumentLabeler()
            labeler.label_directory(directory)
        else:
            print(f"❌ Directory not found: {directory}")
    else:
        print("Exiting...")
