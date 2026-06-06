"""Rule-based classification placeholders."""

from __future__ import annotations

import math


def classify_defect(features):
    area = features["area_pixels"]
    aspect_ratio = features["aspect_ratio"]
    circularity = features["circularity"]
    mean_intensity = features["mean_intensity"]
    bbox_w = features["bbox_w"]
    bbox_h = features["bbox_h"]

    if area < 120 and circularity > 0.65:
        label = "pinhole"
    elif aspect_ratio > 5.0 and min(bbox_w, bbox_h) <= 6:
        label = "scratch"
    elif aspect_ratio > 3.0 and circularity < 0.25:
        label = "micro-crack"
    elif circularity > 0.45 and area > 150:
        label = "corrosion"
    elif mean_intensity > 165 and area > 250:
        label = "delamination"
    else:
        label = "contamination"

    score = min(0.95, 0.5 + math.log(max(area, 10), 10) / 5.0)
    return label, round(score, 2)


def classify_with_deep_model_placeholder(image_crop):
    """
    Placeholder for future CNN / ResNet / EfficientNet classifier.
    This function will later accept a cropped defect image and return:
    - defect class
    - confidence score
    """
    return {"label": "future_deep_model", "confidence": None}
