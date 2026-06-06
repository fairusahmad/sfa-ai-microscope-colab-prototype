"""Measurement utilities for defect masks and contours."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

try:
    from .classification import classify_defect
except ImportError:
    from classification import classify_defect


def measure_defects(image, mask, pixel_to_micron=0.5):
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    measurements = []

    for idx, contour in enumerate(contours, start=1):
        area = cv2.contourArea(contour)
        if area < 20:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        perimeter = cv2.arcLength(contour, True)
        aspect_ratio = float(max(w, h) / max(1, min(w, h)))
        circularity = float((4 * np.pi * area) / max(perimeter * perimeter, 1e-6))
        roi = gray[y : y + h, x : x + w]
        moments = cv2.moments(contour)
        centroid_x = int(moments["m10"] / moments["m00"]) if moments["m00"] else x + w // 2
        centroid_y = int(moments["m01"] / moments["m00"]) if moments["m00"] else y + h // 2

        features = {
            "area_pixels": float(area),
            "aspect_ratio": aspect_ratio,
            "circularity": circularity,
            "mean_intensity": float(np.mean(roi)),
            "bbox_w": int(w),
            "bbox_h": int(h),
        }
        defect_class, class_conf = classify_defect(features)
        length_px = float(max(w, h))
        width_px = float(min(w, h))

        measurements.append(
            {
                "defect_id": idx,
                "predicted_class": defect_class,
                "bbox_x": int(x),
                "bbox_y": int(y),
                "bbox_w": int(w),
                "bbox_h": int(h),
                "area_pixels": round(area, 2),
                "length_pixels": round(length_px, 2),
                "width_pixels": round(width_px, 2),
                "centroid_x": centroid_x,
                "centroid_y": centroid_y,
                "confidence_score": class_conf,
                "area_micron2": round(area * (pixel_to_micron ** 2), 2),
                "length_micron": round(length_px * pixel_to_micron, 2),
                "width_micron": round(width_px * pixel_to_micron, 2),
            }
        )

    return pd.DataFrame(measurements)
