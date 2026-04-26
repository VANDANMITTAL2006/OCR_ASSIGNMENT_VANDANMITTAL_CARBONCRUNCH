# Receipt OCR Extraction System

A Python pipeline that takes messy receipt photos and extracts structured data — store name, date, line items, total — into clean JSON. It also scores how confident it is about each field, so you know which results to trust and which ones need a human to double-check.

Built for the Carbon Crunch AI-OCR shortlisting assignment.

---

## Features

- **OCR-based text extraction** from receipt images (works on thermal prints, invoices, photos at angles)
- **Structured JSON output** with store name, date, itemized list, and total amount
- **Per-field confidence scoring** — each extracted value gets a reliability score from 0 to 1
- **Automatic flagging** of low-confidence results that need manual review
- **Batch processing** with expense summary across all receipts (total spend, per-store breakdown, monthly trends)

---

## Pipeline

The system runs in five stages:

```
Receipt Image → Preprocess → OCR → Parse → Score → JSON Output
                                                  ↘ Expense Summary
```

### 1. Preprocessing (`src/preprocessor.py`)

Clean up the image so OCR can actually read it. I use bilateral filtering + CLAHE instead of the usual threshold-based approach because thermal print text is really faint and thresholding just destroys it. Also does basic deskew using contour analysis — if the receipt photo is tilted more than 2°, it straightens it.

### 2. OCR (`src/ocr_engine.py`)

Run EasyOCR on the cleaned image. Returns detected text with bounding boxes and per-word confidence scores. Results are sorted top-to-bottom in reading order since EasyOCR returns them in detection order which can be jumbled.

### 3. Parsing (`src/receipt_parser.py`)

This is where it gets messy. Receipts have no standard format, so I use regex patterns and heuristics:
- **Store name**: scan the top 30% and bottom 20% of text, filter out stop-words, fuzzy-match against known chains (catches things like "WHZLE FOODS" → "Whole Foods")
- **Date**: five different regex patterns for US, EU, ISO, and text-month formats
- **Items**: two-pass extraction — first catch items with prices on the same line, then match "orphan" prices that appear on the line below the item name
- **Total**: look for TOTAL/AMOUNT keywords, take the largest price on that line. Fallback to largest price in the bottom 30%

### 4. Confidence Scoring (`src/confidence_scorer.py`)

Each field gets a score based on three signals:
- OCR model confidence (how sure EasyOCR was about the text)
- Pattern validation (does it look like a real date/price/name?)
- Heuristic checks (is total >= sum of items? is the store name mostly letters?)

Overall receipt score is a weighted average: total (35%), items (30%), store name (20%), date (15%). Anything below 0.6 gets flagged for review.

### 5. Summary (`src/summary_generator.py`)

Aggregates all processed receipts into an expense summary — total spend, per-store breakdown, monthly spending, and quality metrics.

---

## Setup

### Requirements

- Python 3.10+
- ~40MB disk space for EasyOCR model download on first run

### Installation

```bash
git clone https://github.com/VANDANMITTAL2006/OCR_ASSIGNMENT_VANDANMITTAL_CARBONCRUNCH.git
cd OCR_ASSIGNMENT_VANDANMITTAL_CARBONCRUNCH
pip install -r requirements.txt
```

### Running

Process all images in a directory:
```bash
python main.py --input_dir "data/AI-OCR dataset" --output_dir outputs
```

Quick test on 5 images with debug output:
```bash
python main.py --input_dir "data/AI-OCR dataset" --output_dir outputs --limit 5 --debug
```

Results are saved as individual JSON files in the output directory, plus an `expense_summary.json`.

---

## Project Structure

```
ocr-receipt-parser/
├── main.py                    # CLI entry point, runs the full pipeline
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── preprocessor.py        # OpenCV image cleanup (denoise, contrast, deskew)
│   ├── ocr_engine.py          # EasyOCR wrapper + reading-order sort
│   ├── receipt_parser.py      # Regex + heuristics for store/date/items/total
│   ├── confidence_scorer.py   # Field-level and overall confidence scoring
│   └── summary_generator.py   # Batch expense aggregation
│
├── outputs/                   # Sample JSON results + expense summary
│   ├── sample_clean.json
│   ├── sample_noisy.json
│   └── expense_summary.json
│
└── tests/
    ├── test_receipt_parser.py
    └── test_confidence_scorer.py
```

---

## Sample Output

### Clean result (Walmart receipt — clear image)

```json
{
  "store_name": {
    "value": "Walmart",
    "confidence": 0.91
  },
  "date": {
    "value": "2020-10-18",
    "confidence": 0.925
  },
  "items": [
    { "name": "Gv OATMEAL", "price": 1.76, "confidence": 0.754 },
    { "name": "M ATHLETICS", "price": 24.97, "confidence": 0.922 },
    { "name": "DEXAS 15X20", "price": 12.97, "confidence": 0.908 }
  ],
  "items_count": 3,
  "items_list_confidence": 0.861,
  "total_amount": {
    "value": 49.90,
    "confidence": 0.887
  },
  "overall_confidence": 0.764,
  "flags": [],
  "needs_review": false
}
```

Store name and date detected with high confidence. Some item names are slightly garbled ("Gv OATMEAL" instead of "GV Oatmeal") but the prices are accurate.

### Noisy result (blurry image with flags)

```json
{
  "store_name": {
    "value": "Washington St _",
    "confidence": 0.818
  },
  "date": {
    "value": null,
    "confidence": 0.0
  },
  "items": [
    { "name": "2X Menber", "price": 23.99, "confidence": 0.919 },
    { "name": "KS DICED TOM", "price": 2.97, "confidence": 0.907 },
    { "name": "KKkr", "price": 89.13, "confidence": 0.614 }
  ],
  "overall_confidence": 0.61,
  "flags": ["low_confidence_date", "missing_date"],
  "needs_review": false
}
```

The system correctly flags that the date is missing. Store name picked up a street address instead of the actual store. "KKkr" is clearly garbled — the low confidence (0.614) reflects this.

### Expense Summary

```json
{
  "total_spend": 852.01,
  "transaction_count": 2,
  "average_spend_per_transaction": 426.00,
  "spend_per_store": {
    "Trader Joe": 840.00,
    "Walmart": 12.01
  },
  "monthly_spend": {
    "2010-08": 12.01,
    "2014-06": 840.00
  },
  "quality_metrics": {
    "total_processed": 2,
    "low_confidence_receipts": 0,
    "needs_manual_review": 0,
    "high_confidence_rate": 1.0
  }
}
```

---

## Challenges & Trade-offs

**Thermal print text disappearing.** My first pipeline used Gaussian blur + Otsu thresholding — the standard OpenCV tutorial approach. It worked on high-contrast receipts but completely destroyed faint thermal print text. I lost a few hours debugging why some images had zero OCR output before realizing the preprocessing was eating the text. Switched to bilateral filtering + CLAHE which preserves faint edges.

**Item-price pairing across lines.** Initially I only caught items where the name and price were on the same line. This missed about 40% of items on receipts where prices are on a separate line (common on Spar receipts). I added an "orphan price" matching pass — if a line is just text and the next line is just a number, pair them. It's not perfect but brought coverage from ~60% to ~80%.

**OCR garbling store names.** "Whole Foods" → "WHZLE FOODS", "Trader Joe's" → "Tare", "Spar" → "SpaRO". I added fuzzy matching against a dictionary of known chains which helps, but obviously doesn't cover every store. I considered Named Entity Recognition but it felt overkill and would probably misclassify garbled OCR text anyway.

**Currency/decimal confusion.** The dataset has both US receipts (dots: $12.99) and South African ones (commas: R17,99). My parser uses a heuristic — if the number is small and has one comma, treat comma as decimal. Works most of the time but I've seen edge cases where a quantity gets misread as a price.

**Why EasyOCR over Tesseract.** I started with Tesseract since it's the standard choice, but the results were pretty bad on this dataset even after tweaking PSM modes and character whitelists. EasyOCR works better out of the box on receipt fonts and gives per-word confidence scores natively, which was critical for the confidence scoring requirement. The downside is PyTorch is a heavy dependency (~40MB model download).

---

## Future Improvements

- **Layout-aware parsing** — use bounding box clustering to handle table-style receipts where items and prices are in proper columns. This would be the single biggest accuracy improvement.
- **Fine-tuned OCR model** — EasyOCR is general-purpose; fine-tuning on receipt-specific fonts (especially thermal print) would help a lot, but needs a labeled dataset.
- **Currency detection** — detect currency from store name or receipt locale instead of outputting raw numbers.
- **Better test coverage** — currently tested manually on ~15-20 images. Would add pytest fixtures with mocked OCR outputs for regression testing.

---

## Tools & Dependencies

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| OpenCV | Image preprocessing (denoise, contrast, deskew) |
| EasyOCR | Text detection + recognition with confidence scores |
| NumPy | Array operations for image manipulation |
| Standard library | `json`, `argparse`, `re`, `difflib`, `collections`, `datetime` |

---

*Built by Vandan Mittal for the Carbon Crunch AI-OCR assignment.*
