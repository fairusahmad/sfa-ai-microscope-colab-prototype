# AI-Assisted Optical Microscope for Surface Failure Analysis

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](PUT_YOUR_COLAB_NOTEBOOK_LINK_HERE)

## Project Overview

This repository contains a Google Colab-first prototype for an AI-assisted optical microscope workflow focused on Surface Failure Analysis (SFA). The first version is CPU-friendly, uses synthetic microscope-like images, and demonstrates the end-to-end analysis pipeline without requiring deep learning model training.

## Objective

The prototype demonstrates how a future microscope inspection system can perform:

`Surface image acquisition -> defect detection -> defect segmentation -> defect classification -> quantitative measurement -> automatic SFA reporting`

## Google Colab Usage

1. Upload this repository to GitHub.
2. Open `notebooks/01_sfa_ai_microscope_colab_demo.ipynb`.
3. Replace the badge link above with:

`https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPOSITORY/blob/main/notebooks/01_sfa_ai_microscope_colab_demo.ipynb`

4. Run the notebook from top to bottom in Google Colab.

## Workflow Diagram

```mermaid
flowchart LR
    A[Microscope Image] --> B[Preprocessing]
    B --> C[Defect Detection]
    C --> D[Defect Segmentation]
    D --> E[Defect Classification]
    E --> F[Measurement]
    F --> G[SFA Report]
```

## Prototype Method

The notebook uses lightweight scientific Python packages:

- `NumPy` for numeric operations and reproducibility
- `OpenCV` for image generation, preprocessing, detection, and overlays
- `scikit-image` for filtering, exposure adjustment, morphology, and region measurements
- `Matplotlib` and `Pandas` for visualization and report tables

The first prototype uses classical computer vision to simulate the expected outputs of future AI models:

- OpenCV contour detection simulates YOLO-style defect detection
- Binary masks and morphology simulate U-Net or Mask R-CNN segmentation
- Rule-based logic simulates CNN, ResNet, or EfficientNet classification

Synthetic surfaces included in the demo:

- Wafer
- PCB
- Metal
- Micro-component

Defect types included in the prototype:

- Micro-crack
- Scratch
- Corrosion
- Delamination
- Pinhole
- Contamination

## Future AI Upgrade Path

| Current Colab Prototype | Future AI Model / System |
|---|---|
| OpenCV contour detection | YOLO |
| Binary threshold mask | U-Net / Mask R-CNN |
| Rule-based classification | CNN / ResNet / EfficientNet |
| Pixel measurement | Calibrated micron-level measurement |
| Static synthetic images | Real microscope camera input |
| Colab notebook demo | Full GUI-based microscope control system |
| Manual upload/download | GitHub + Google Drive integration |

## Why These Model Families

### YOLO for Detection

YOLO is selected for future defect detection because it is suitable for fast, real-time localization of surface defects using bounding boxes. This is useful for scanning large surface areas with an optical microscope.

### U-Net / Mask R-CNN for Segmentation

U-Net and Mask R-CNN are selected for segmentation because Surface Failure Analysis requires accurate defect boundaries, not only defect location. Segmentation allows the system to calculate defect area, length, width, and shape.

### CNN / ResNet / EfficientNet for Classification

CNN, ResNet, and EfficientNet are selected for classification because they are suitable for identifying defect categories from image features such as texture, edges, shape, and intensity. ResNet is useful for deeper feature extraction, while EfficientNet provides a good balance between accuracy and computational efficiency.

Together, these models support the complete SFA pipeline:

`Detection -> Segmentation -> Classification -> Measurement -> Report Generation`

## Repository Structure

```text
sfa-ai-microscope-colab-prototype/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- notebooks/
|   `-- 01_sfa_ai_microscope_colab_demo.ipynb
|-- src/
|   |-- synthetic_surface_generator.py
|   |-- preprocessing.py
|   |-- defect_detection.py
|   |-- segmentation.py
|   |-- classification.py
|   |-- measurement.py
|   `-- visualization.py
|-- outputs/
|   |-- sample_images/
|   |-- processed_images/
|   `-- reports/
`-- assets/
    `-- graphical_abstract/
```

## Notes

- The notebook is designed to work as a standalone Colab notebook first.
- Helper modules in `src/` are included for later GitHub-style modularization.
- The first version avoids heavy dependencies such as `torch`, `tensorflow`, and `ultralytics`.
