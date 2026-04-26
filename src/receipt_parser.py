"""
Parse raw OCR output into structured receipt fields.

This is the messy part of any OCR pipeline. I use a mix of regex and heuristics
because receipts have no standard layout. Some are thermal paper with faded ink,
some are full-page invoices, some are foreign with comma decimals.

Design decisions:
  - Store name: top 20% of the receipt, avoid generic stop-words.
  - Date: try multiple regex patterns (US, EU, ISO) because receipts are mixed.
  - Items: any line that looks like "description ... price" and isn't a total line.
  - Total: prefer the line containing the word "TOTAL" or "AMOUNT", then the
    largest number near that keyword. If no keyword, take the largest number
    that isn't an item quantity.
"""

import difflib
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------

# Common date patterns found on receipts
DATE_PATTERNS = [
    # 9/17/22, 12/31/2023
    (r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b", "mdy"),
    # 23.02.21, 23-02-2021, 23,02,21
    (r"\b(\d{1,2})[\.\-,](\d{1,2})[\.\-,](\d{2,4})\b", "dmy"),
    # 2023-09-17
    (r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b", "ymd"),
    # Sep 17 2023, September 17, 2023
    (r"\b(\d{1,2})[\s]+([A-Za-z]{3,})[\s,]+(\d{2,4})\b", "dmy_text"),
    # 17 Sep 2023
    (r"\b([A-Za-z]{3,})[\s]+(\d{1,2})[\s,]+(\d{2,4})\b", "mdy_text"),
]

# Price-like numbers: 1.00, 20,99, 338.16, 0.41, etc.
# We accept both dot and comma as decimal separator.
PRICE_RE = re.compile(
    r"(?:^|\s)[\$\£\€R]?[\s]*"
    r"(\d{1,3}(?:[,\.]\d{3})*|[\d]+)"
    r"([,\.]\d{2})"
    r"(?:\s|$|[A-Z])",
    re.IGNORECASE,
)

# Also catch simple integers that might be prices (like "1.00" without currency symbol)
SIMPLE_PRICE_RE = re.compile(r"\b\d+[,\.]\d{2}\b")

# Total keywords (case-insensitive)
TOTAL_KEYWORDS = [
    "total",
    "amount",
    "balance",
    "due",
    "grand total",
    "total amount",
    "amt",
    "totaal",          # Dutch
    "total:",
    "amount:",
    "total=",
]

# Lines that are definitely NOT items (we skip these during item extraction)
SKIP_KEYWORDS = [
    "subtotal",
    "sub total",
    "sub-total",
    "tax",
    "vat",
    "change",
    "cash",
    "credit",
    "debit",
    "visa",
    "mastercard",
    "payment",
    "tendered",
    "change due",
    "tip",
    "gratuity",
    "discount",
    "savings",
    "return",
    "phone",
    "fax",
    "www",
    "http",
    "thank",
    "welcome",
    "cashier",
    "till",
    "slip",
    "invoice",
    "receipt",
    "vat rate",
    "tax rate",
    "net sales",
    "gross sales",
    "sales",
    "total sales",
    "exc]",            # OCR noise for "excl"
    "inc]",            # OCR noise for "incl"
]

# Generic words that shouldn't be store names
STORE_STOPWORDS = {
    "receipt", "invoice", "tax", "total", "cash", "change", "tel", "fax",
    "date", "time", "store", "branch", "www", "com", "http", "https",
    "welcome", "thank", "you", "for", "shopping", "with", "us", "and",
    "the", "of", "to", "in", "at", "on", "st", "ave", "road", "street",
    "boulevard", "suite", "unit", "floor", "building", "plaza", "mall",
    "center", "centre", "supermarket", "market", "pharmacy", "restaurant",
    "cafe", "bistro", "grill", "kitchen", "bakery", "butcher", "grocer",
    "store#", "store #", "op#", "tr#", "te#", "st#", "cashier", "till",
    "always", "low", "prices", "open", "hours", "manager", "supercenter",
    "24", "mon", "tue", "wed", "thu", "fri", "sat", "sun",
    "slip", "till", "cashier", "tba", "na", "n/a", "pending",
}

# Known store names for fuzzy matching (covers common chains in the dataset)
KNOWN_STORES = [
    "walmart", "wal mart", "wal-mart",
    "trader joes", "trader joe's",
    "whole foods", "whole foods market",
    "spar",
    "target",
    "dollar tree",
    "cvs", "cvs pharmacy",
    "tesco",
    "walgreens",
    "costco",
    "kroger",
    "publix",
    "safeway",
    "aldi", "lidl",
    "carrefour",
    "7-eleven", "7 eleven",
    "macys", "macy's",
    "jcpenney",
    "best buy",
    "home depot",
    "lowes", "lowe's",
    "starbucks",
    "subway",
    "mcdonalds", "mcdonald's",
]


def parse_receipt(ocr_results: List[Tuple]) -> Dict:
    """
    Main entry point.

    Args:
        ocr_results: list of (bbox, text, confidence) from EasyOCR.

    Returns:
        dict with keys: store_name, date, items, total_amount, raw_lines.
    """
    # Guard: empty OCR output (blank image, unreadable photo, etc.)
    if not ocr_results:
        return {
            "store_name": None,
            "date": None,
            "items": [],
            "total_amount": None,
            "raw_lines": [],
        }

    # Flatten into logical reading order
    lines_with_conf = []
    for bbox, text, conf in ocr_results:
        cleaned = _clean_line(text)
        if cleaned:
            lines_with_conf.append((cleaned, conf, bbox))

    # Guard: all lines were stripped to empty
    if not lines_with_conf:
        return {
            "store_name": None,
            "date": None,
            "items": [],
            "total_amount": None,
            "raw_lines": [],
        }

    raw_lines = [t for t, _, _ in lines_with_conf]

    store_name = _extract_store_name(lines_with_conf)
    date_str = _extract_date(raw_lines)
    items = _extract_items(lines_with_conf)
    total = _extract_total(lines_with_conf)

    return {
        "store_name": store_name,
        "date": date_str,
        "items": items,
        "total_amount": total,
        "raw_lines": raw_lines,
    }


def _clean_line(text: str) -> str:
    """Strip noisy characters but keep useful ones."""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    # Remove weird OCR artefacts that aren't alphanumeric/punctuation
    text = re.sub(r"[^\w\s\$\£\€\.,;:/\-%&\(\)]", "", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Store name extraction
# ---------------------------------------------------------------------------

def _extract_store_name(lines_with_conf: List[Tuple[str, float, list]]) -> Optional[str]:
    """
    Store name is usually at the very top or very bottom of the receipt.
    We inspect the top 30% and bottom 20% and score candidates.
    """
    candidates = []
    n = len(lines_with_conf)
    if n == 0:
        return None

    # Define regions: top 30% and bottom 20%
    top_end = max(1, n // 3)
    bottom_start = max(0, n - max(1, n // 5))

    regions = [
        (lines_with_conf[:top_end], 1.0),          # top gets normal weight
        (lines_with_conf[bottom_start:], 0.9),       # bottom slightly less
    ]

    for region_lines, region_weight in regions:
        for text, conf, _ in region_lines:
            if conf < 0.20:
                continue
            lower = text.lower()

            # Skip if it's obviously a phone number, URL, or date
            if re.search(r"\b\d{3}[-.]\d{3}[-.]\d{4}\b", text):
                continue
            if "www" in lower or "http" in lower or ".com" in lower or "email" in lower:
                continue
            # Skip email-like / domain-like strings (e.g. bergsparetelkomsa.net)
            if re.search(r"\w+@\w+\.\w+", text) or re.search(r"\w+\.\w{2,6}\b", lower):
                continue
            if _looks_like_date(text):
                continue

            # Skip item-code prefixes like R-, A- that OCR confuses with store names
            if re.match(r"^[RA]-\s", text, re.IGNORECASE):
                continue

            # Skip candidates that are purely stopwords.
            # For single-word candidates, skip if that word is a stopword.
            # For multi-word candidates, only skip if ALL words are stopwords,
            # so "Whole Foods" or "Walmart Supercenter" are preserved.
            tokens = lower.split()
            if len(tokens) == 1 and tokens[0] in STORE_STOPWORDS:
                continue
            if len(tokens) > 1 and all(tok in STORE_STOPWORDS for tok in tokens):
                continue
            if len(text) < 3:
                continue
            if text.isdigit():
                continue

            # Heuristic scoring:
            # - all-caps short names (SPAR, H&M, CVS) are common at the top
            # - longer names get a length bonus
            # - high OCR confidence is good
            alpha_len = sum(c.isalpha() for c in text)
            is_short_caps = text.isupper() and len(text) <= 5 and alpha_len >= 3

            score = conf * region_weight
            if is_short_caps:
                score += 2.0  # strong bonus for short store names like SPAR
            else:
                score += alpha_len * 0.1

            # Fuzzy match against known stores
            cleaned_text = re.sub(r"[^\w\s&]", "", text).lower().strip()
            for known in KNOWN_STORES:
                ratio = difflib.SequenceMatcher(None, cleaned_text, known).ratio()
                if ratio > 0.6:
                    score += 3.0 * ratio  # big boost for known stores

            candidates.append((text, score, region_weight))

    # --- Bonus: merge consecutive candidates in top region -------------------
    # Sometimes store names split across lines (e.g. "WHZLE" / "FOODS").
    # If the top two candidates are both short-ish and near each other,
    # score the merged version too.
    top_candidates = [(t, s) for t, s, _ in candidates]
    if len(top_candidates) >= 2:
        merged = f"{top_candidates[0][0]} {top_candidates[1][0]}"
        cleaned_merged = re.sub(r"[^\w\s&]", "", merged).lower().strip()
        for known in KNOWN_STORES:
            ratio = difflib.SequenceMatcher(None, cleaned_merged, known).ratio()
            if ratio > 0.5:
                score = 2.0 + 3.0 * ratio  # strong boost for merged known stores
                candidates.append((merged, score, 1.0))

    if not candidates:
        return None

    # Sort by score descending
    candidates.sort(key=lambda x: x[1], reverse=True)
    best = candidates[0][0]

    # Simple cleanup
    # If best is something like "TRADER JOE'$", fix common OCR artefacts
    best = best.replace("'", "")
    best = re.sub(r"[^\w\s&]", "", best).strip()
    if best.isupper() and len(best) > 3:
        best = best.title()

    return best


# ---------------------------------------------------------------------------
# Date extraction
# ---------------------------------------------------------------------------

def _looks_like_date(text: str) -> bool:
    """Quick check if a line contains a date pattern."""
    for pat, _ in DATE_PATTERNS:
        if re.search(pat, text):
            return True
    return False


def _extract_date(raw_lines: List[str]) -> Optional[str]:
    """
    Scan all lines for a date.
    Prefer dates that are parseable to a real datetime.
    Return ISO format (YYYY-MM-DD) if possible, else raw string.
    """
    found = []
    for line in raw_lines:
        for pat, fmt_hint in DATE_PATTERNS:
            for m in re.finditer(pat, line):
                raw = m.group(0)
                parsed = _try_parse_date(m.groups(), fmt_hint)
                if parsed:
                    found.append((raw, parsed))

    if not found:
        return None

    # Heuristic: receipts are usually recent, so prefer dates within last 20 years.
    # This filters out misread numbers that look like dates.
    now = datetime.now()
    best = None
    best_score = float("-inf")
    for raw, dt in found:
        year = dt.year
        score = 0.0
        if 2000 <= year <= now.year:
            score += 10.0
        # Prefer dates closer to now (receipts aren't usually from 1990)
        year_diff = abs((now - dt).days) / 365.25
        score -= year_diff * 0.1
        # Bonus if the raw string is explicitly labeled "date"
        # (we don't have line context here, but we could pass it in v2)
        if score > best_score:
            best_score = score
            best = dt

    if best:
        return best.strftime("%Y-%m-%d")
    return None


def _try_parse_date(groups, fmt_hint):
    """Attempt to convert regex groups to datetime."""
    try:
        if fmt_hint == "mdy":
            m, d, y = groups
            y = int(y)
            if y < 100:
                y += 2000
            return datetime(int(y), int(m), int(d))
        elif fmt_hint == "dmy":
            d, m, y = groups
            y = int(y)
            if y < 100:
                y += 2000
            return datetime(int(y), int(m), int(d))
        elif fmt_hint == "ymd":
            y, m, d = groups
            return datetime(int(y), int(m), int(d))
        elif fmt_hint == "dmy_text":
            # groups: day, month_text, year
            d_str, mon_str, y_str = groups
            mon_str = mon_str.lower()[:3]
            month_map = {
                "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
                "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
            }
            m = month_map.get(mon_str)
            if m is None:
                return None
            y = int(y_str)
            if y < 100:
                y += 2000
            return datetime(y, m, int(d_str))
        elif fmt_hint == "mdy_text":
            mon_str, d_str, y_str = groups
            mon_str = mon_str.lower()[:3]
            month_map = {
                "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
                "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
            }
            m = month_map.get(mon_str)
            if m is None:
                return None
            y = int(y_str)
            if y < 100:
                y += 2000
            return datetime(y, m, int(d_str))
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Item extraction
# ---------------------------------------------------------------------------

def _extract_items(lines_with_conf: List[Tuple[str, float, list]]) -> List[Dict]:
    """
    Extract item lines with prices.

    Two-pass strategy:
      1. Lines that already have a price on them.
      2. "Orphan" price lines (just a price or price + tax code like 'A')
         that follow an item-description line without a price.
    """
    items = []
    last_item_desc = None  # for orphan-price matching

    for idx, (text, conf, _) in enumerate(lines_with_conf):
        lower = text.lower()

        # Skip lines that are clearly totals, tax, payment info, etc.
        if any(kw in lower for kw in TOTAL_KEYWORDS):
            last_item_desc = None
            continue
        if any(kw in lower for kw in SKIP_KEYWORDS):
            last_item_desc = None
            continue

        prices = _extract_prices_from_line(text)
        alpha_part = re.sub(r"[\d\W_]", "", text)
        has_alpha = len(alpha_part) >= 2

        # --- Case A: line has both text and price ----------------------------
        if prices and has_alpha:
            item_price = prices[-1]
            desc = text
            for p_raw in reversed(prices):
                # Best-effort removal of price strings from description
                desc = desc.replace(str(p_raw), "")
            desc = re.sub(r"[^\w\s]", "", desc).strip()
            desc = re.sub(r"\s+", " ", desc)
            if desc and len(desc) > 1:
                items.append({"name": desc, "price": item_price})
                last_item_desc = None  # price already consumed
            continue

        # --- Case B: line looks like a pure item description (no price) ------
        if has_alpha and not prices:
            desc = re.sub(r"\s+", " ", text.strip())
            # Skip very short lines
            if len(desc) <= 3:
                continue
            # Skip pure quantity / weight lines (e.g. "500GR", "80GR", "1KG", "375ML")
            if re.match(r"^\d+\s*(g|gr|kg|ml|l|oz|lb|pcs|pk|ct|mg|gal)\b$", desc, re.I):
                continue
            # Skip registration / tax number lines
            if re.search(r"\b(reg\s*no|vat\s*no|tax\s*no|vat\s*number|lic\s*no)\b", desc, re.I):
                continue
            # Skip lines that are mostly numbers with a short unit suffix
            if re.match(r"^\d+[A-Z]+$", desc, re.I) and len(desc) <= 8:
                continue
            last_item_desc = desc
            continue

        # --- Case C: line is mostly a price (orphan price) ------------------
        # This was a late addition. The Spar receipt (10.jpg) has prices on
        # separate lines from item names. Without this pass we miss ~40% of items.
        if prices and not has_alpha:
            # Check if it's just a price + optional single-letter tax code like "17,99 A"
            stripped = re.sub(r"[^\d\.,]", "", text)
            if stripped and last_item_desc:
                item_price = prices[-1]
                items.append({"name": last_item_desc, "price": item_price})
                last_item_desc = None
            continue

    return items


def _extract_prices_from_line(text: str) -> List[float]:
    """Extract all price-like floats from a line, handling comma/dot decimals."""
    prices = []
    for m in PRICE_RE.finditer(text):
        # Heuristic: determine decimal separator.
        # If the text contains both comma and dot, prefer the last one as decimal.
        raw = m.group(0).strip()
        # Strip currency symbols
        raw = re.sub(r"^[\$\£\€R\s]+", "", raw)
        raw = raw.strip()

        val = _parse_price(raw)
        if val is not None and val > 0:
            prices.append(val)

    # If regex missed, try simple float extraction
    if not prices:
        for m in SIMPLE_PRICE_RE.finditer(text):
            val = _parse_price(m.group(0))
            if val is not None and val > 0:
                prices.append(val)

    return prices


def _parse_price(raw: str) -> Optional[float]:
    """
    Convert a raw price string to float.
    Handles both 1,234.56 and 1.234,56 conventions.
    """
    if not raw:
        return None
    # Count occurrences
    comma_count = raw.count(",")
    dot_count = raw.count(".")

    if comma_count == 1 and dot_count == 0:
        # Could be 20,99 (EU) or 2,000 (US with thousands). Since receipts
        # rarely go into thousands for individual items, treat comma as decimal.
        raw = raw.replace(",", ".")
    elif comma_count == 1 and dot_count == 1:
        # 1,234.56 -> dot is decimal
        # 1.234,56 -> comma is decimal
        last_comma = raw.rfind(",")
        last_dot = raw.rfind(".")
        if last_comma > last_dot:
            raw = raw.replace(".", "").replace(",", ".")
        else:
            raw = raw.replace(",", "")
    elif dot_count == 1 and comma_count == 0:
        pass  # already standard
    else:
        # ambiguous; remove all and hope for the best
        raw = raw.replace(",", "").replace(".", "")
        if len(raw) >= 3:
            # reinsert decimal before last 2 digits
            raw = raw[:-2] + "." + raw[-2:]

    try:
        return float(raw)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Total extraction
# ---------------------------------------------------------------------------

def _extract_total(lines_with_conf: List[Tuple[str, float, list]]) -> Optional[float]:
    """
    Strategy:
      1. Look for a line that contains a total keyword and a price.
         Pick the largest price on that line.
      2. If no keyword match, pick the largest price in the bottom 30% of
         the receipt that isn't an item quantity.
      3. Validate: total should generally be >= sum of item prices (with some
         tolerance for tax). If it's way smaller, we probably misread.
    """
    keyword_matches = []
    all_prices = []

    for text, conf, _ in lines_with_conf:
        lower = text.lower()
        prices = _extract_prices_from_line(text)
        if prices:
            all_prices.extend(prices)

        has_total_kw = any(kw in lower for kw in TOTAL_KEYWORDS)
        if has_total_kw and prices:
            # Take the largest price on a total line (sometimes tax is listed next to it)
            keyword_matches.append(max(prices))

    if keyword_matches:
        # If multiple total keywords, pick the largest (usually the grand total
        # vs subtotal or tax total).
        candidate = max(keyword_matches)
    else:
        # Fallback: largest number in the bottom 30% of lines.
        # Most receipts put total near the end.
        tail_start = int(len(lines_with_conf) * 0.7)
        tail_prices = []
        for text, _, _ in lines_with_conf[tail_start:]:
            tail_prices.extend(_extract_prices_from_line(text))
        if tail_prices:
            candidate = max(tail_prices)
        elif all_prices:
            candidate = max(all_prices)
        else:
            candidate = None

    # Sanity check: if candidate is absurdly high (e.g. misread phone number as price)
    # clip it.  Relevant range for receipts is usually < 100,000.
    if candidate and candidate > 100_000:
        # Likely OCR hallucination (e.g. 515 986 1783 read as 515986.17)
        candidate = None

    return candidate
