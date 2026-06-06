"""Segmentation placeholder utilities."""

from __future__ import annotations

import cv2
import numpy as np


def segment_with_unet_placeholder(image):
    """Simulate U-Net or Mask R-CNN style masks with thresholding and morphology."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        base = image.copy()
    else:
        gray = image.copy()
        base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    dark_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    bright_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    mask = cv2.bitwise_or(dark_mask, cv2.Canny(blurred, 40, 120))
    mask = cv2.bitwise_or(mask, cv2.bitwise_and(bright_mask, cv2.Canny(blurred, 40, 120)))

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    overlay = base.copy()
    overlay[mask > 0] = (255, 80, 80)
    blended = cv2.addWeighted(base, 0.7, overlay, 0.3, 0)
    segmented = cv2.bitwise_and(base, base, mask=mask)
    return mask, blended, segmented
