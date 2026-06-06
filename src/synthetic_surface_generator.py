"""Synthetic microscope surface and defect generation utilities."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cv2
import numpy as np


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)


def _normalize_uint8(image: np.ndarray) -> np.ndarray:
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def generate_surface(surface_type: str = "metal", size: Tuple[int, int] = (512, 512)) -> np.ndarray:
    height, width = size
    yy, xx = np.indices((height, width))
    noise = np.random.normal(0, 1, (height, width)).astype(np.float32)

    if surface_type == "wafer":
        center_x, center_y = width / 2.0, height / 2.0
        radius = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)
        radial = 190 - 0.12 * radius
        rings = 10 * np.sin(radius / 10.0)
        texture = radial + rings + noise * 6
        image = np.dstack([texture, texture, texture])
    elif surface_type == "pcb":
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:] = (55, 110, 45)
        for row in range(40, height, 80):
            cv2.line(image, (0, row), (width, row), (70, 140, 60), 2)
        for col in range(40, width, 100):
            cv2.line(image, (col, 0), (col, height), (65, 125, 55), 2)
        copper = (60, 120, 190)
        for idx in range(7):
            start_y = 30 + idx * 60
            cv2.line(image, (20, start_y), (width - 20, start_y), copper, 4)
        for x in range(50, width - 30, 90):
            for y in range(60, height - 30, 110):
                cv2.rectangle(image, (x, y), (x + 28, y + 18), copper, -1)
        image = cv2.add(image, np.dstack([noise * 4, noise * 5, noise * 4]).astype(np.int16), dtype=cv2.CV_8U)
        return image
    elif surface_type == "micro-component":
        image = np.full((height, width, 3), 145, dtype=np.uint8)
        for x in range(25, width, 70):
            cv2.rectangle(image, (x, 40), (x + 35, height - 40), (125, 125, 125), -1)
        for y in range(30, height, 75):
            cv2.line(image, (20, y), (width - 20, y), (180, 180, 180), 2)
        for x in range(50, width - 50, 100):
            for y in range(50, height - 50, 100):
                cv2.circle(image, (x, y), 10, (200, 200, 200), -1)
        image = cv2.GaussianBlur(image, (5, 5), 0)
        image = cv2.add(image, np.dstack([noise * 6, noise * 6, noise * 6]).astype(np.int16), dtype=cv2.CV_8U)
        return image
    else:
        base = 150 + noise * 8
        directional = 15 * np.sin(xx / 7.0)
        brushed = base + directional
        brushed = cv2.GaussianBlur(brushed.astype(np.float32), (0, 0), sigmaX=7, sigmaY=1)
        image = np.dstack([brushed, brushed, brushed])

    return _normalize_uint8(image)


def add_defects(
    image: np.ndarray,
    defect_types: List[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]]]:
    if defect_types is None:
        defect_types = ["micro-crack", "scratch", "corrosion", "pinhole"]

    defected = image.copy()
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    annotations: List[Dict[str, object]] = []
    height, width = mask.shape

    for defect_type in defect_types:
        defect_mask = np.zeros_like(mask)
        color_mode = "dark"

        if defect_type == "micro-crack":
            pts = []
            start = (np.random.randint(80, width - 80), np.random.randint(80, height - 80))
            pts.append(start)
            for _ in range(8):
                dx = np.random.randint(-30, 30)
                dy = np.random.randint(-20, 20)
                nx = int(np.clip(pts[-1][0] + dx, 20, width - 20))
                ny = int(np.clip(pts[-1][1] + dy, 20, height - 20))
                pts.append((nx, ny))
            for p1, p2 in zip(pts[:-1], pts[1:]):
                cv2.line(defect_mask, p1, p2, 255, thickness=np.random.randint(1, 3))
            for branch_from in pts[2:6]:
                end = (
                    int(np.clip(branch_from[0] + np.random.randint(-25, 25), 20, width - 20)),
                    int(np.clip(branch_from[1] + np.random.randint(-25, 25), 20, height - 20)),
                )
                cv2.line(defect_mask, branch_from, end, 255, 1)
        elif defect_type == "scratch":
            start = (np.random.randint(40, 120), np.random.randint(80, height - 80))
            end = (np.random.randint(width - 120, width - 40), start[1] + np.random.randint(-40, 40))
            cv2.line(defect_mask, start, end, 255, thickness=np.random.randint(2, 4))
            color_mode = "bright" if np.random.rand() > 0.4 else "dark"
        elif defect_type == "corrosion":
            center = (np.random.randint(130, width - 130), np.random.randint(130, height - 130))
            for _ in range(18):
                offset = np.random.randint(-45, 45, size=2)
                radius = np.random.randint(6, 18)
                point = (int(center[0] + offset[0]), int(center[1] + offset[1]))
                cv2.circle(defect_mask, point, radius, 255, -1)
        elif defect_type == "delamination":
            pts = np.array(
                [[240, 300], [290, 250], [350, 260], [390, 315], [350, 360], [285, 350]],
                dtype=np.int32,
            )
            pts = pts + np.random.randint(-40, 40, size=pts.shape)
            cv2.fillPoly(defect_mask, [pts], 255)
            color_mode = "bright"
        elif defect_type == "pinhole":
            center = (np.random.randint(80, width - 80), np.random.randint(80, height - 80))
            cv2.circle(defect_mask, center, np.random.randint(5, 10), 255, -1)
        elif defect_type == "contamination":
            for _ in range(14):
                center = (np.random.randint(20, width - 20), np.random.randint(20, height - 20))
                axes = (np.random.randint(4, 14), np.random.randint(3, 10))
                angle = np.random.randint(0, 180)
                cv2.ellipse(defect_mask, center, axes, angle, 0, 360, 255, -1)
        else:
            continue

        if color_mode == "bright":
            delta = np.full_like(defected, 38)
            defected = np.where(defect_mask[..., None] > 0, cv2.add(defected, delta), defected)
        elif defect_type == "corrosion":
            corrosion_color = np.zeros_like(defected)
            corrosion_color[:] = (30, 55, 110)
            defected = np.where(defect_mask[..., None] > 0, cv2.addWeighted(defected, 0.4, corrosion_color, 0.6, 0), defected)
        else:
            delta = np.full_like(defected, 45)
            defected = np.where(defect_mask[..., None] > 0, cv2.subtract(defected, delta), defected)

        contours, _ = cv2.findContours(defect_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 8:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            annotations.append(
                {
                    "defect_type": defect_type,
                    "bbox": (int(x), int(y), int(w), int(h)),
                    "area_pixels": float(area),
                }
            )

        mask = cv2.bitwise_or(mask, defect_mask)

    defected = cv2.GaussianBlur(defected, (3, 3), 0)
    return defected.astype(np.uint8), mask, annotations
