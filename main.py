"""
Receipt OCR Pipeline — main entry point.

Usage:
    python main.py --input_dir "data/AI-OCR dataset" --output_dir outputs

This script runs the full pipeline on every image in the input directory:
  1. Preprocess the image (denoise, contrast, deskew)
  2. Run EasyOCR to extract text + per-word confidence
  3. Parse structured fields (store, date, items, total)
  4. Score confidence for each field
  5. Write individual JSON results + a single expense summary

I kept the CLI minimal (argparse) because the assignment focuses on the
pipeline logic, not a shiny interface.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

from src.preprocessor import preprocess_image


class NumpyEncoder(json.JSONEncoder):
    """Handle numpy types during JSON serialization."""
    # EasyOCR returns numpy.bool_ and np.float32 which json.dump chokes on.
    # Hit this bug on the second image I tested—annoying.
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

from src.ocr_engine import run_ocr, sort_top_to_bottom, clean_ocr_text
from src.receipt_parser import parse_receipt
from src.confidence_scorer import score_receipt
from src.summary_generator import load_results, build_summary, save_summary


def process_image(image_path: str, output_dir: str, debug: bool = False) -> dict:
    """
    Run the full pipeline on a single receipt image.

    Returns the scored result dict and writes the raw+scored JSON to disk.
    """
    basename = os.path.splitext(os.path.basename(image_path))[0]

    # --- Step 1: Preprocess ---------------------------------------------------
    if debug:
        print(f"[DEBUG] {basename}: preprocessing...", end=" ")
    try:
        preprocessed = preprocess_image(image_path, debug=debug)
    except Exception as e:
        print(f"\n[ERROR] Preprocessing failed for {basename}: {e}")
        # Return a minimal error result so the batch doesn't die
        return {
            "file": basename,
            "error": str(e),
            "overall_confidence": 0.0,
            "needs_review": True,
            "flags": ["preprocessing_failed"],
        }
    if debug:
        print("done.", end=" ")

    # --- Step 2: OCR --------------------------------------------------------
    if debug:
        print("OCR...", end=" ")
    try:
        ocr_results = run_ocr(preprocessed, gpu=False, detail=1)
        ocr_results = sort_top_to_bottom(ocr_results)
        # Clean text in place
        ocr_results = [
            (bbox, clean_ocr_text(text), conf) for bbox, text, conf in ocr_results
        ]
    except Exception as e:
        print(f"\n[ERROR] OCR failed for {basename}: {e}")
        return {
            "file": basename,
            "error": str(e),
            "overall_confidence": 0.0,
            "needs_review": True,
            "flags": ["ocr_failed"],
        }
    if debug:
        print(f"{len(ocr_results)} lines.", end=" ")

    # Guard against completely empty OCR output (blank image or unreadable)
    if not ocr_results:
        print(f"\n[WARN] {basename}: OCR returned no text. Flagging for review.")
        return {
            "file": basename,
            "store_name": {"value": None, "confidence": 0.0},
            "date": {"value": None, "confidence": 0.0},
            "items": [],
            "items_count": 0,
            "items_list_confidence": 0.0,
            "total_amount": {"value": None, "confidence": 0.0},
            "overall_confidence": 0.0,
            "flags": ["empty_ocr_output"],
            "needs_review": True,
        }

    # --- Step 3: Parse ------------------------------------------------------
    if debug:
        print("parsing...", end=" ")
    parsed = parse_receipt(ocr_results)
    parsed["file"] = basename

    # --- Step 4: Score confidence -------------------------------------------
    scored = score_receipt(parsed, ocr_results)
    # Merge file identifier back in
    scored["file"] = basename

    if debug:
        flags = scored.get("flags", [])
        if flags:
            print(f"flags={flags}.", end=" ")
        else:
            print("clean.", end=" ")

    # --- Step 5: Write JSON -------------------------------------------------
    out_path = os.path.join(output_dir, f"{basename}_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scored, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

    if debug:
        print(f"wrote {out_path}")

    return scored


def main():
    parser = argparse.ArgumentParser(description="Receipt OCR Pipeline")
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing receipt images (jpg, png, etc.)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory to write JSON results and summary",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only first N images (useful for quick testing)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print per-image diagnostics",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"Input directory does not exist: {args.input_dir}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    # Gather images
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    files = [
        f for f in os.listdir(args.input_dir)
        if os.path.splitext(f.lower())[1] in exts
    ]
    files.sort()

    if args.limit:
        files = files[: args.limit]

    print(f"Found {len(files)} images in {args.input_dir}")
    print(f"Output directory: {args.output_dir}\n")

    # Process batch
    results = []
    start = time.time()
    for i, fname in enumerate(files, 1):
        path = os.path.join(args.input_dir, fname)
        print(f"[{i}/{len(files)}] Processing {fname} ...", end=" ", flush=True)
        t0 = time.time()
        result = process_image(path, args.output_dir, debug=args.debug)
        elapsed = time.time() - t0
        print(f"done in {elapsed:.1f}s | confidence={result.get('overall_confidence', 0):.2f}")
        results.append(result)

    total_time = time.time() - start
    print(f"\nProcessed {len(files)} images in {total_time:.1f}s")

    # --- Step 6: Summary ----------------------------------------------------
    summary = build_summary(results)
    summary_path = save_summary(summary, args.output_dir)
    print(f"\nExpense summary written to: {summary_path}")
    print(f"  Total spend: {summary['total_spend']:.2f}")
    print(f"  Transactions: {summary['transaction_count']}")
    print(f"  Avg per receipt: {summary['average_spend_per_transaction']:.2f}")
    print(f"  Needs review: {summary['quality_metrics']['needs_manual_review']}")

    # Also print a few quick stats on the CLI
    low_conf = [r for r in results if r.get("overall_confidence", 1.0) < 0.6]
    if low_conf:
        print(f"\n  ⚠ {len(low_conf)} receipt(s) flagged for manual review:")
        for r in low_conf[:5]:
            print(f"    - {r['file']}: confidence={r.get('overall_confidence', 0):.2f}, flags={r.get('flags', [])}")


if __name__ == "__main__":
    main()
