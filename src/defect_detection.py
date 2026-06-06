"""Classical CV defect detection utilities."""

from __future__ import annotations

import cv2
import numpy as np


def detect_with_yolo_placeholder(image):
    """Simulate YOLO-like detections using thresholding, edges, and contours."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    dark_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    bright_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    edges = cv2.Canny(blur, 40, 120)
    combined = cv2.bitwise_or(dark_mask, edges)
    combined = cv2.bitwise_or(combined, cv2.bitwise_and(bright_mask, edges))

    kernel = np.ones((3, 3), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 20:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        roi = gray[y : y + h, x : x + w]
        confidence = float(np.clip(0.35 + min(area / 2500.0, 0.6), 0.4, 0.98))
        label = "defect_candidate"

        detections.append(
            {
                "bbox": (int(x), int(y), int(w), int(h)),
                "confidence": round(confidence, 2),
                "label": label,
                "roi_mean_intensity": float(np.mean(roi)),
            }
        )

        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(
            overlay,
            f"{label} {confidence:.2f}",
            (x, max(18, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return detections, combined, overlay
