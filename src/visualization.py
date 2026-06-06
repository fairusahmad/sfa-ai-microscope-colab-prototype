"""Visualization helpers for the SFA prototype."""

from __future__ import annotations

import matplotlib.pyplot as plt


def create_report_figure(images, measurements_df, output_path, title):
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(title, fontsize=16, fontweight="bold")

    axes = [
        fig.add_subplot(2, 3, 1),
        fig.add_subplot(2, 3, 2),
        fig.add_subplot(2, 3, 3),
        fig.add_subplot(2, 3, 4),
        fig.add_subplot(2, 3, 5),
    ]

    ordered_keys = ["input", "preprocessed", "detection", "segmentation", "classification"]
    titles = ["Input Image", "Preprocessed", "Detection", "Segmentation", "Classification"]

    for ax, key, panel_title in zip(axes, ordered_keys, titles):
        ax.imshow(images[key], cmap="gray" if images[key].ndim == 2 else None)
        ax.set_title(panel_title)
        ax.axis("off")

    table_ax = fig.add_subplot(2, 3, 6)
    table_ax.axis("off")
    if len(measurements_df) > 0:
        display_df = measurements_df[
            ["defect_id", "predicted_class", "area_pixels", "length_pixels", "width_pixels", "confidence_score"]
        ].copy()
        table = table_ax.table(
            cellText=display_df.values,
            colLabels=display_df.columns,
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.5)
    else:
        table_ax.text(0.5, 0.5, "No defects detected", ha="center", va="center")
    table_ax.set_title("Measurement Summary")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    return fig
