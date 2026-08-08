# Traffic Signs Recognition Using CNN 🚦

A Convolutional Neural Network built from scratch in **PyTorch** to classify German traffic signs into 43 categories, trained on the **GTSRB (German Traffic Sign Recognition Benchmark)** dataset. Given a photograph of a traffic sign, the model predicts the sign class along with a confidence score and top-5 predictions.

## Overview

This project implements a complete end-to-end deep learning pipeline — from raw image preprocessing to training, evaluation, and real-time prediction — without using any pre-trained models or transfer learning.

- **Best Validation Accuracy:** 96.90%
- **Total Learnable Parameters:** ~628,843
- **Training Epochs:** 10
- **Classes:** 43 traffic sign categories

## Dataset

The project uses the [GTSRB dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) (freely available on Kaggle):

| Property | Details |
|---|---|
| Total Images | 51,839 |
| Training Images | 39,209 (43 class folders) |
| Test Images | 12,630 (with `Test.csv` labels) |
| Original Image Size | 15x15 to 250x250 pixels |
| Preprocessed Size | 32 x 32 pixels |

## Model Architecture

A three-block CNN feature extractor followed by a fully connected classification head:

```
Input (3x32x32)
  → Conv2D(32, 3x3) → ReLU → MaxPool(2x2)
  → Conv2D(64, 3x3) → ReLU → MaxPool(2x2)
  → Conv2D(128, 3x3) → ReLU → MaxPool(2x2)
  → Flatten (2048)
  → Linear(2048 → 256) → ReLU → Dropout(0.4)
  → Linear(256 → 43) → Softmax
```

- **Loss Function:** CrossEntropyLoss
- **Optimizer:** Adam (learning rate = 0.001)
- **Batch Size:** 128

## Project Pipeline

| Step | Script | Description |
|---|---|---|
| 1 | `1_preprocess.py` | Loads, resizes (32x32), converts BGR→RGB, normalizes, and splits data (80/20 stratified) into `.npy` files |
| 2 | `2_train.py` | Builds and trains the CNN over 10 epochs, saving the best model to `model/best_model.pth` |
| 3 | `3_evaluate.py` | Evaluates the saved model on the validation set |
| 4 | `4_predict.py` | Runs inference on a single image and prints top-5 predictions |
| — | `labels.py` | Maps the 43 numeric class IDs to human-readable sign names (e.g. `14 → "Stop"`) |

## Project Structure

```
.
├── dataset/
│   ├── Train/              # 43 class subfolders (0-42) of training images
│   ├── Test/                # Flat folder of test images
│   ├── Train.csv
│   └── Test.csv
├── model/
│   └── best_model.pth        # Saved trained model (~5 MB)
├── 1_preprocess.py
├── 2_train.py
├── 3_evaluate.py
├── 4_predict.py
├── labels.py                 # Class ID → traffic sign name mapping
├── requirements.txt
└── README.md
```

> **Note:** The `dataset/` folder and `.npy` preprocessed files are not included in this repository due to size — download the GTSRB dataset from Kaggle and place it in `dataset/` before running the pipeline.

## Requirements

- Python 3.8+
- PyTorch 2.0+
- OpenCV (`opencv-python`)
- NumPy
- Pandas
- Scikit-learn

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
# 1. Preprocess the dataset
python 1_preprocess.py

# 2. Train the model
python 2_train.py

# 3. Evaluate on the validation set
python 3_evaluate.py

# 4. Predict on a new image
python 4_predict.py --image path/to/image.png
```

### Sample Output

```
Predicted Class : 25
Traffic Sign    : Road work
Confidence      : 100.0%

Top 5 Predictions:
1. Road work                        100.0%
2. Bumpy road                       0.0%
3. Stop                             0.0%
4. Speed limit (50km/h)             0.0%
5. Dangerous curve to the right     0.0%
```

## Results

| Metric | Value |
|---|---|
| Best Training Accuracy | 96.80% |
| Best Validation Accuracy | 96.90% |
| Total Training Images | 31,367 |
| Total Validation Images | 7,842 |

Validation accuracy tracked training accuracy closely throughout (gap < 1%), indicating no overfitting, largely due to Dropout regularization (rate = 0.4).

## Limitations & Future Work

- Increase input resolution beyond 32x32 for finer detail
- Add data augmentation (rotation, zoom, brightness/contrast jitter)
- Explore transfer learning with ResNet-18 / MobileNetV2
- Real-time detection via live webcam feed
- Extend to multi-country traffic sign datasets

## Acknowledgements

- [GTSRB Dataset](http://benchmark.ini.rub.de/) — IJCNN 2011 Competition
- Built with [PyTorch](https://pytorch.org/)
