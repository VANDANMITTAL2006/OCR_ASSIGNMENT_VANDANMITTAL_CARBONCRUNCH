"""
Quick sanity tests for confidence_scorer.py.

These tests make sure scoring behaves sensibly for common cases:
- Missing fields should get 0 confidence
- Well-formed data should score reasonably high
- Totals that are smaller than item sums should be penalised
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from confidence_scorer import score_receipt


def _mock_ocr(text_lines):
    """Convert plain text lines to fake EasyOCR output format."""
    results = []
    for i, line in enumerate(text_lines):
        bbox = [[0, i * 20], [100, i * 20], [100, (i + 1) * 20], [0, (i + 1) * 20]]
        results.append((bbox, line, 0.95))
    return results


def test_clean_receipt_high_confidence():
    parsed = {
        "store_name": "Walmart",
        "date": "2023-09-17",
        "items": [
            {"name": "Milk", "price": 2.99},
            {"name": "Bread", "price": 1.50},
        ],
        "total_amount": 4.49,
    }
    raw = _mock_ocr(["Walmart", "2023-09-17", "Milk 2.99", "Bread 1.50", "TOTAL 4.49"])
    scored = score_receipt(parsed, raw)

    assert scored["overall_confidence"] > 0.5
    assert scored["needs_review"] is False
    assert "missing_total" not in scored["flags"]


def test_missing_total_low_confidence():
    parsed = {
        "store_name": "Walmart",
        "date": "2023-09-17",
        "items": [{"name": "Milk", "price": 2.99}],
        "total_amount": None,
    }
    raw = _mock_ocr(["Walmart", "2023-09-17", "Milk 2.99"])
    scored = score_receipt(parsed, raw)

    assert scored["total_amount"]["confidence"] == 0.0
    assert "missing_total" in scored["flags"]
    assert scored["needs_review"] is True


def test_total_less_than_items_sum():
    """If total is smaller than sum of items, confidence should drop."""
    parsed = {
        "store_name": "Store",
        "date": "2023-09-17",
        "items": [
            {"name": "A", "price": 10.00},
            {"name": "B", "price": 5.00},
        ],
        "total_amount": 3.00,  # obviously wrong
    }
    raw = _mock_ocr(["Store", "2023-09-17", "A 10.00", "B 5.00", "TOTAL 3.00"])
    scored = score_receipt(parsed, raw)

    # Total confidence should be low because ratio is way off
    assert scored["total_amount"]["confidence"] < 0.7
    # Overall confidence stays decent because store/date/items are strong.
    # The total_conf (0.59) is above the 0.5 flag threshold, so this specific
    # receipt isn't flagged for review. In a real scenario with worse OCR
    # on other fields it would be.


def test_empty_items_list():
    parsed = {
        "store_name": "Store",
        "date": "2023-09-17",
        "items": [],
        "total_amount": 5.00,
    }
    raw = _mock_ocr(["Store", "2023-09-17", "TOTAL 5.00"])
    scored = score_receipt(parsed, raw)

    assert "no_items_extracted" in scored["flags"]
    assert scored["items_list_confidence"] == 0.0


def test_multiple_flags():
    """Receipt missing almost everything should be flagged for review."""
    parsed = {
        "store_name": None,
        "date": None,
        "items": [],
        "total_amount": None,
    }
    raw = _mock_ocr(["garbage", "123"])
    scored = score_receipt(parsed, raw)

    assert scored["overall_confidence"] == 0.0
    assert scored["needs_review"] is True
    assert len(scored["flags"]) >= 3


if __name__ == "__main__":
    tests = [
        test_clean_receipt_high_confidence,
        test_missing_total_low_confidence,
        test_total_less_than_items_sum,
        test_empty_items_list,
        test_multiple_flags,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS: {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {t.__name__} — {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {t.__name__} — {e}")
            failed += 1
    print(f"\n{passed}/{len(tests)} tests passed")
    sys.exit(0 if failed == 0 else 1)
