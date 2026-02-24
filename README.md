# 🛰️ Satellite-Based Illegal Garbage Dump Detection

A B.Tech Final Year Research Project using Deep Learning & Remote Sensing.

## Overview
This project automatically detects illegal garbage dumping areas from satellite/aerial imagery using deep learning — first classifying regions, then pinpointing exact dump locations using image segmentation.

## Project Structure
```
garbage_dump_detection/
├── data/                    # Dataset storage (not tracked by git)
│   ├── raw/                 # Original images & annotation masks
│   └── processed/           # Resized, normalized ready-to-train data
├── notebooks/               # EDA and experiment notebooks
├── src/                     # Source code
│   ├── data/                # Dataset and DataLoader classes
│   ├── models/              # CNN and segmentation model definitions
│   ├── training/            # Training loops, metrics
│   └── utils/               # Config, visualisation helpers
├── app/                     # Streamlit web application
│   ├── main.py              # Main web app entry point
│   └── translations/        # Multilingual strings (EN, HI, OD)
├── outputs/                 # Saved model weights and predictions
├── requirements.txt         # Python package dependencies
└── README.md                # This file
```

## Environment Setup (Conda — Recommended)

```bash
# 1. Create and activate a conda environment
conda create -n dump_detect python=3.10 -y
conda activate dump_detect

# 2. Install PyTorch (select based on your system)
# With NVIDIA GPU (CUDA 11.8):
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y

# CPU only:
conda install pytorch torchvision cpuonly -c pytorch -y

# 3. Install remaining dependencies
pip install -r requirements.txt
```

## Running the Web App
```bash
conda activate dump_detect
streamlit run app/main.py
```

## Tech Stack
- **Deep Learning**: PyTorch, segmentation-models-pytorch
- **Vision**: OpenCV, Albumentations
- **Web App**: Streamlit
- **Multilingual**: googletrans
- **Dataset**: AerialWaste / TACO / Open Dump datasets
