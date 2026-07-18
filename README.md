# Remote Sensing Image Segmentation using Point Supervision

This project implements a point-supervised semantic segmentation framework using **Partial Cross Entropy Loss** and **U-Net with a ResNet34 encoder**. Instead of using full pixel-wise annotations, the model is trained using sparse point labels generated from segmentation masks.

---

## Project Overview

Semantic segmentation of remote sensing images normally requires dense pixel-level annotations, which are expensive and time-consuming to produce. This project demonstrates how segmentation can be trained using only a small number of labelled points per class.

The project was developed as part of a university assignment on **Point Supervision for Remote Sensing Image Segmentation**.

---

## Features

- Point-supervised semantic segmentation
- Partial Cross Entropy Loss
- U-Net with ResNet34 encoder
- Automatic point label generation
- Pixel Accuracy evaluation
- Experiments with different numbers of labelled points

---

## Project Structure

```
PointSegmentation/
│
├── dataset/
│   ├── images/
│   └── masks/
│
├── dataset.py
├── point_sampler.py
├── loss.py
├── model.py
├── train.py
├── evaluate.py
├── requirements.txt
├── README.md
└── unet_point_supervision.pth
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/your-username/PointSegmentation.git
cd PointSegmentation
```

Install the required packages

```bash
pip install -r requirements.txt
```

---

## Dataset

- Remote Sensing Images
- Image Format: TIFF (.tif)
- Mask Format: TIFF (.tif)
- Number of Images: 9
- Number of Classes: 5
- Input Size: 512 × 512

---

## Training

```bash
python train.py
```

---

## Evaluation

```bash
python evaluate.py
```

---

## Experimental Results

| Points per Class | Pixel Accuracy |
|-----------------|---------------:|
| 5 | 28.25% |
| 20 | 29.11% |
| 50 | 17.72% |

> **Note:** Due to random point sampling, random model initialization, and the small dataset size, the results may vary slightly between different training runs.

---

## Model Configuration

| Parameter | Value |
|----------|-------|
| Model | U-Net |
| Encoder | ResNet34 |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Batch Size | 2 |
| Epochs | 5 |

---

## Technologies Used

- Python
- PyTorch
- segmentation-models-pytorch
- OpenCV
- NumPy
- Albumentations
- Matplotlib

---

## References

1. Ronneberger O. et al. **U-Net: Convolutional Networks for Biomedical Image Segmentation** (2015)
2. Bearman A. et al. **What's the Point: Semantic Segmentation with Point Supervision** (2016)
3. PyTorch Documentation

---

## Author

**Muhammad Mubeen Asim**

Pharm D Student — Quaid-i-Azam University