"""
Receipt image preprocessing pipeline.

I started with simple grayscale + thresholding but that destroyed a lot of
fine text on thermal paper receipts. Switched to bilateral filtering + CLAHE
which keeps edges sharp while boosting local contrast.
"""

import cv2
import numpy as np


def preprocess_image(image_path: str, debug: bool = False) -> np.ndarray:
    """
    Prepare a receipt image for OCR.

    Steps:
      1. Load and check blur; if too blurry we flag it but still try.
      2. Resize so smallest side is at least 800px (OCR models struggle
         on tiny thermal-print text otherwise).
      3. Convert to grayscale.
      4. Bilateral filter to kill noise without smearing edges.
      5. CLAHE for local contrast boost (handles faded thermal ink).
      6. Optional deskew if the receipt is obviously rotated.

    Returns a preprocessed uint8 grayscale image.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # --- 1. Resize if too small ------------------------------------------------
    h, w = img.shape[:2]
    min_side = min(h, w)
    if min_side < 800:
        scale = 800 / min_side
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # --- 2. Convert to grayscale -----------------------------------------------
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # --- 3. Quick blur check (Laplacian variance) --------------------------------
    # If variance < 100 the image is probably too blurry to read.
    # We still process it, but downstream we can flag low confidence.
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if debug:
        print(f"[preprocessor] Blur score (Laplacian var): {blur_score:.1f}")

    # --- 4. Bilateral filter -----------------------------------------------------
    # d=9, sigmaColor=75, sigmaSpace=75 works well on receipts in my tests.
    # Gaussian blur was making thin thermal-print bars disappear.
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # --- 5. CLAHE (local histogram equalization) ---------------------------------
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # --- 6. Deskew ----------------------------------------------------------------
    # Only deskew if the skew angle is significant (> 2 deg).
    # Method: find contours of text blocks, fit a min-area rectangle, get angle.
    # If that fails (e.g. sparse receipt), fallback to Hough-lines.
    angle = _estimate_skew(enhanced)
    if abs(angle) > 2.0:
        if debug:
            print(f"[preprocessor] Deskewing by {angle:.2f} degrees")
        enhanced = _rotate_image(enhanced, angle)

    return enhanced


def _estimate_skew(gray: np.ndarray) -> float:
    """
    Estimate skew angle using contours.
    Heavily simplified; if there are no good contours returns 0.
    """
    # Invert so text is white
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Dilate to connect nearby letters into text lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 5))
    dilated = cv2.dilate(binary, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 200:
            continue
        rect = cv2.minAreaRect(cnt)
        angle = rect[-1]
        # Normalize angle to (-45, 45]
        if angle < -45:
            angle += 90
        elif angle > 45:
            angle -= 90
        angles.append(angle)

    if not angles:
        return 0.0

    # Median is more robust than mean against outliers
    return float(np.median(angles))


def _rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image around its center."""
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated
