#!/usr/bin/env python3
"""
Comprehensive Test Suite for All Bill Categories
This script tests all bill types in the dummy bills folder and helps ML learning
"""

import os
import requests
import glob
import json
from pathlib import Path

def test_all_bill_categories():
    """Test all bill categories and log results for ML learning"""

    # Find all PDF files in the Testing files/Dummy Bills directory
    base_path = "Testing files/Dummy Bills"
    if not os.path.exists(base_path):
        print(f"ERROR: Directory not found: {base_path}")
        return

    # API endpoint
    api_url = "http://localhost:8000/alternative_credit_check/"

    # Find all bill files recursively
    pdf_files = []
    for root, dirs, files in os.walk(base_path):
        for file in files:
            if file.lower().endswith('.pdf'):
                pdf_files.append(os.path.join(root, file))

    print(f"Found {len(pdf_files)} PDF files to test")
    print("=" * 80)

    results = []

    for i, pdf_path in enumerate(pdf_files, 1):
        rel_path = os.path.relpath(pdf_path, base_path)
        print(f"\n[{i}/{len(pdf_files)}] Testing: {rel_path}")

        try:
            # Send request to API
            with open(pdf_path, 'rb') as file:
                files = {'files': (os.path.basename(pdf_path), file, 'application/pdf')}
                response = requests.post(api_url, files=files, timeout=30)

            # Parse response
            if response.status_code == 200:
                try:
                    result = response.json()

                    # Log result summary
                    if "error" in result:
                        print(f"   ❌ Error: {result['error']}")
                        if "reason" in result:
                            print(f"   📝 Reason: {result['reason']}")
                    else:
                        print(f"   ✅ Success!")
                        if "bills_analyzed" in result:
                            bills_count = result.get("bills_processed", 0)
                            category = result.get("bill_category", "unknown")
                            score = result.get("credit_assessment", {}).get("alternative_credit_score", 0)
                            print(f"   📊 Bills: {bills_count}, Category: {category}, Score: {score}")

                        if "bnpl_decision" in result:
                            eligible = result["bnpl_decision"].get("eligible", False)
                            amount = result["bnpl_decision"].get("approved_amount", 0)
                            print(f"   💰 BNPL: {'Eligible' if eligible else 'Not Eligible'}, Amount: ₹{amount}")

                    # Store result for analysis
                    results.append({
                        "file": rel_path,
                        "status": "success" if "error" not in result else "error",
                        "response": result,
                        "file_size": os.path.getsize(pdf_path)
                    })

                except json.JSONDecodeError:
                    print(f"   ❌ Invalid JSON response")
                    print(f"   📄 Raw response: {response.text[:200]}...")
                    results.append({
                        "file": rel_path,
                        "status": "json_error",
                        "response": response.text[:500],
                        "file_size": os.path.getsize(pdf_path)
                    })
            else:
                print(f"   ❌ HTTP Error: {response.status_code}")
                results.append({
                    "file": rel_path,
                    "status": "http_error",
                    "response": f"HTTP {response.status_code}: {response.text[:200]}",
                    "file_size": os.path.getsize(pdf_path)
                })

        except Exception as e:
            print(f"   ❌ Exception: {str(e)}")
            results.append({
                "file": rel_path,
                "status": "exception",
                "response": str(e),
                "file_size": os.path.getsize(pdf_path) if os.path.exists(pdf_path) else 0
            })

    # Summary
    print("\n" + "=" * 80)
    print("📊 SUMMARY REPORT")
    print("=" * 80)

    success_count = len([r for r in results if r["status"] == "success"])
    error_count = len([r for r in results if r["status"] in ["error", "json_error", "http_error", "exception"]])

    print(f"✅ Successful tests: {success_count}")
    print(f"❌ Failed tests: {error_count}")
    print(f"📈 Success rate: {(success_count / len(results) * 100):.1f}%")

    # Save detailed results
    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n💾 Detailed results saved to: test_results.json")

    # Category breakdown
    print("\n📋 CATEGORY BREAKDOWN:")
    categories = {}
    for result in results:
        if result["status"] == "success" and "bill_category" in result["response"]:
            category = result["response"]["bill_category"]
            categories[category] = categories.get(category, 0) + 1

    for category, count in categories.items():
        print(f"   {category}: {count} files")

    # Error breakdown
    print("\n🚨 ERROR BREAKDOWN:")
    error_types = {}
    for result in results:
        if result["status"] == "error" and isinstance(result["response"], dict):
            error = result["response"].get("error", "unknown")
            error_types[error] = error_types.get(error, 0) + 1

    for error, count in error_types.items():
        print(f"   {error}: {count} files")

if __name__ == "__main__":
    print("Starting Comprehensive Bill Category Testing")
    print("This will test all bill types and help ML learning")
    test_all_bill_categories()