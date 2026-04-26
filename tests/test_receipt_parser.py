"""
Unit tests for receipt_parser.py.

These tests mock OCR output (bbox, text, confidence) to validate parsing logic
without needing actual images or the heavy EasyOCR dependency.

I kept them simple — the goal is to catch regressions in regex/heuristic logic,
not to test the full pipeline end-to-end.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from receipt_parser import (
    parse_receipt,
    _extract_store_name,
    _extract_date,
    _extract_items,
    _extract_total,
    _extract_prices_from_line,
)


def _mock_ocr(text_lines):
    """Convert plain text lines to fake EasyOCR output format."""
    results = []
    for i, line in enumerate(text_lines):
        # Fake bbox — y coordinate increases so reading order is top-to-bottom
        bbox = [[0, i * 20], [100, i * 20], [100, (i + 1) * 20], [0, (i + 1) * 20]]
        results.append((bbox, line, 0.95))
    return results


# ---------------------------------------------------------------------------
# Test 1: Clean standard receipt
# ---------------------------------------------------------------------------
def test_clean_receipt():
    lines = [
        "WALMART",
        "2017-05-04",
        "Milk 2.99",
        "Bread 1.50",
        "TOTAL 4.49",
    ]
    parsed = parse_receipt(_mock_ocr(lines))
    assert parsed["store_name"] == "Walmart"
    assert parsed["date"] == "2017-05-04"
    assert len(parsed["items"]) == 2
    assert parsed["total_amount"] == 4.49


# ---------------------------------------------------------------------------
# Test 2: Blurry receipt with OCR noise in store name
# ---------------------------------------------------------------------------
def test_blurry_store_name():
    lines = [
        "WHZLE FOODS",  # common OCR misread
        "2021-02-10",
        "CHIPS 3.00",
        "TOTAL 3.00",
    ]
    parsed = parse_receipt(_mock_ocr(lines))
    # Fuzzy matching should recover Whole Foods
    assert parsed["store_name"] is not None
    # It may still say "Whzle Foods" if fuzzy doesn't catch it, but it shouldn't be None


# ---------------------------------------------------------------------------
# Test 3: Missing total line — should still pick largest price from bottom
# ---------------------------------------------------------------------------
def test_missing_total_keyword():
    lines = [
        "Dollar Tree",
        "09/17/2022",
        "Toothbrush 1.00",
        "Shampoo 2.50",
        "3.50",  # no "TOTAL" keyword, just the number
    ]
    parsed = parse_receipt(_mock_ocr(lines))
    # Fallback: largest number in bottom 30% should be 3.50
    assert parsed["total_amount"] == 3.50


# ---------------------------------------------------------------------------
# Test 4: Multiple totals — should prefer grand total
# ---------------------------------------------------------------------------
def test_multiple_totals():
    lines = [
        "Store",
        "Item A 5.00",
        "Sub Total 5.00",
        "Tax 0.40",
        "Grand Total 5.40",
    ]
    parsed = parse_receipt(_mock_ocr(lines))
    # Should pick the largest price on a total-keyword line
    assert parsed["total_amount"] == 5.40


# ---------------------------------------------------------------------------
# Test 5: Skewed/noisy layout with orphan prices (item on one line, price next)
# ---------------------------------------------------------------------------
def test_orphan_prices():
    lines = [
        "SPAR",
        "LAZENBY WORCESTER SAUCE",
        "17,99 A",  # price on separate line
        "TOTAL 17,99",
    ]
    parsed = parse_receipt(_mock_ocr(lines))
    items = parsed["items"]
    # Should pair the orphan price with the preceding description
    assert any("LAZENBY" in it["name"] for it in items)
    assert any(it["price"] == 17.99 for it in items)


# ---------------------------------------------------------------------------
# Test 6: Empty OCR output
# ---------------------------------------------------------------------------
def test_empty_ocr():
    parsed = parse_receipt([])
    assert parsed["store_name"] is None
    assert parsed["date"] is None
    assert parsed["items"] == []
    assert parsed["total_amount"] is None
    assert parsed["raw_lines"] == []


# ---------------------------------------------------------------------------
# Test 7: Garbage / unreadable text
# ---------------------------------------------------------------------------
def test_garbage_text():
    lines = [
        "asdfghjkl",       # random letters — may be picked up as store name
        "1234567890",      # digits only — should be ignored
        "!!!@@@###",       # stripped to empty
    ]
    parsed = parse_receipt(_mock_ocr(lines))
    # The random string might pass store-name heuristics; that's fine.
    # The key point is that no structured data (date, items, total) is invented.
    assert parsed["date"] is None
    assert parsed["items"] == []
    assert parsed["total_amount"] is None


# ---------------------------------------------------------------------------
# Test 8: European date format (DD.MM.YYYY)
# ---------------------------------------------------------------------------
def test_european_date():
    lines = [
        "ALDI",
        "23.02.2021",
        "Cheese 2.50",
        "TOTAL 2.50",
    ]
    parsed = parse_receipt(_mock_ocr(lines))
    assert parsed["date"] == "2021-02-23"


# ---------------------------------------------------------------------------
# Test 9: Currency symbol edge cases
# ---------------------------------------------------------------------------
def test_price_with_currency():
    lines = [
        "R-Cucumbers Persian",
        "R 8.40",
        "TOTAL R 8.40",
    ]
    parsed = parse_receipt(_mock_ocr(lines))
    items = parsed["items"]
    # Should still extract the price even with R symbol
    assert len(items) >= 1
    assert any(it["price"] == 8.40 for it in items)


# ---------------------------------------------------------------------------
# Run tests if executed directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        test_clean_receipt,
        test_blurry_store_name,
        test_missing_total_keyword,
        test_multiple_totals,
        test_orphan_prices,
        test_empty_ocr,
        test_garbage_text,
        test_european_date,
        test_price_with_currency,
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
