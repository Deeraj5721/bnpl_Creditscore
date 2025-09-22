#!/usr/bin/env python3
"""Simple test script for all bill categories"""

import os
import requests
import glob

def test_bills():
    """Test all bill types"""
    base_path = "Testing files/Dummy Bills"
    api_url = "http://localhost:8000/alternative_credit_check/"

    # Get all PDF files
    pdf_files = []
    for root, dirs, files in os.walk(base_path):
        for file in files:
            if file.lower().endswith('.pdf'):
                pdf_files.append(os.path.join(root, file))

    print(f"Found {len(pdf_files)} PDF files")

    # Test first 5 files to see patterns
    test_files = pdf_files[:5]

    for i, pdf_path in enumerate(test_files, 1):
        rel_path = os.path.relpath(pdf_path)
        print(f"\n[{i}] Testing: {rel_path}")

        try:
            with open(pdf_path, 'rb') as file:
                files = {'files': (os.path.basename(pdf_path), file, 'application/pdf')}
                response = requests.post(api_url, files=files, timeout=20)

            if response.status_code == 200:
                result = response.json()
                if "error" in result:
                    print(f"  ERROR: {result['error']}")
                    if "reason" in result:
                        print(f"  REASON: {result['reason']}")
                else:
                    print(f"  SUCCESS")
                    if "bill_category" in result:
                        print(f"  CATEGORY: {result['bill_category']}")
                    if "bills_processed" in result:
                        print(f"  BILLS: {result['bills_processed']}")
            else:
                print(f"  HTTP ERROR: {response.status_code}")

        except Exception as e:
            print(f"  EXCEPTION: {str(e)}")

if __name__ == "__main__":
    print("Testing Bill Categories")
    test_bills()