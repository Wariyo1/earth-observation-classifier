# Earth Observation Land-Cover Classifier

A PyTorch, OpenCV, and NumPy deep learning pipeline for classifying 4-band multispectral (RGB + Near-Infrared) satellite image tiles across 6 terrain categories (`Forest`, `Water`, `Urban`, `Agriculture`, `Barren`, `Wetland`).

## Key Features
- **Automated Geospatial Preprocessing (`src/preprocess.py`):** Resizes raw multispectral tiles via OpenCV bilinear interpolation and applies per-channel min-max normalization in NumPy (`HWC` -> `CHW`).
- **Multispectral CNN (`src/model.py`):** 3-block Convolutional Neural Network with BatchNorm, ReLU, MaxPooling, Dropout regularization, and Adaptive Average Pooling.
- **Automated Testing (`tests/test_pipeline.py`):** PyTest suite validating tensor dimensions, normalization bounds, and forward-pass logits.

## Sample Training Output
![Training Curve](docs/training_curve.png)

## Quickstart Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
pytest -v
```
