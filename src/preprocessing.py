"""Preprocessing utilities for microscope-like images."""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_image(image, target_size=(512, 512), edge_enhance=True):
    resized = cv2.resize(image, target_size)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    normalized = cv2.normalize(contrast, None, 0, 255, cv2.NORM_MINMAX)

    if edge_enhance:
        laplacian = cv2.Laplacian(normalized, cv2.CV_8U, ksize=3)
        preprocessed = cv2.addWeighted(normalized, 0.85, laplacian, 0.15, 0)
    else:
        preprocessed = normalized

    return {
        "resized": resized,
        "gray": gray,
        "denoised": denoised,
        "contrast": contrast,
        "preprocessed": preprocessed,
    }
