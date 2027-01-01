
# VisionGuard
### AI-Powered Manufacturing Defect Detection System

VisionGuard is a computer vision project that uses deep learning to classify manufactured product images into two categories:

- **Normal (Class 0)**
- **Defective (Class 1)**

The project uses ResNet-18 transfer learning with PyTorch and provides a Streamlit web application for image-based predictions.

## Key Features

- Image preprocessing and augmentation
- ResNet-18 transfer learning
- Binary image classification
- Training and validation pipeline
- Model checkpoint management
- Accuracy, precision, recall and F1-score evaluation
- Confusion matrix and ROC-AUC analysis
- Single-image command-line inference
- Interactive Streamlit web application

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | Model architecture and transformations |
| ResNet-18 | Transfer learning |
| OpenCV | Image processing |
| NumPy and Pandas | Data handling |
| Scikit-learn | Model evaluation |
| Matplotlib and Seaborn | Visualization |
| TensorBoard | Training monitoring |
| Streamlit | Web application |

## Dataset

The project uses the original MVTec Anomaly Detection (MVTec AD) dataset, covering all 15 product categories.

A custom supervised binary classification dataset was prepared.

| Class | Images |
|---|---:|
| Normal | 4,096 |
| Defective | 1,258 |
| **Total** | **5,354** |

### Dataset Split

| Split | Images |
|---|---:|
| Training | 3,747 |
| Validation | 803 |
| Testing | 804 |
| **Total** | **5,354** |

The original MVTec AD dataset is designed for anomaly detection. This project uses a custom image-level classification split rather than the official benchmark evaluation protocol.

## Model Architecture

- Architecture: ResNet-18
- Learning approach: Transfer Learning
- Input resolution: 224 × 224
- Output classes: 2
- Framework: PyTorch

The initial layers and first two residual stages were frozen, while the later stages and classification head were fine-tuned.

## Model Evaluation

Evaluation was performed on the held-out test split containing 804 images.

| Metric | Result |
|---|---:|
| Accuracy | 93.91% |
| Normal Precision | 94.94% |
| Normal Recall | 97.25% |
| Normal F1-score | 96.08% |
| Defective Precision | 90.06% |
| Defective Recall | 82.80% |
| Defective F1-score | 86.27% |
| ROC-AUC | 0.9827 |

### Confusion Matrix

| Actual / Predicted | Normal | Defective |
|---|---:|---:|
| Normal | 601 | 17 |
| Defective | 32 | 154 |

The model achieved the specified accuracy and ROC-AUC targets. The defective recall target of 85% was not achieved.

### Evaluation Visualizations

- `outputs/plots/confusion_matrix.png`
- `outputs/plots/roc_curve.png`
- `outputs/plots/visionguard_resnet18_training_curves.png`

## Installation

Clone the repository:

```bash
git clone https://github.com/sombitmitra48/VisionGuard.git
cd VisionGuard
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The MVTec AD dataset and trained checkpoint must be placed in their expected project locations before running inference. The dataset is not included in this repository.

## Run the Web Application

```bash
python -m streamlit run app.py
```

The application allows users to upload an image and view:

- Predicted class
- Normal probability
- Defective probability

## Run Command-Line Inference

```bash
python -m scripts.predict --image "path/to/product_image.png"
```

## Project Structure

```text
VisionGuard/
│
├── app.py
├── .gitignore
├── README.md
├── requirements.txt
│
├── checkpoints/
│   └── visionguard_resnet18/
│       ├── best_model.pt
│       └── last_checkpoint.pt
│
├── configs/
├── dataset/
├── logs/
│
├── outputs/
│   ├── plots/
│   ├── reports/
│   └── predictions/
│
├── scripts/
│   ├── audit_dataset.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── prepare_dataset.py
│   └── train.py
│
└── src/
    ├── dataset.py
    ├── inference.py
    ├── model.py
    └── training.py
```

## Limitations

- The implementation uses custom binary image-level classification.
- It does not follow the official MVTec AD benchmark evaluation protocol.
- Performance on unseen real-world manufacturing environments has not been established.
- Classification probabilities are not guaranteed measures of real-world defect probability.
- The application is an educational demonstration and is not validated for production quality-control decisions.

## Dataset Attribution and License

Dataset: MVTec Anomaly Detection (MVTec AD)

The original dataset is distributed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license (CC BY-NC-SA 4.0).

Users must comply with the original license terms, including attribution, non-commercial restrictions and share-alike requirements.

## Project Objective

VisionGuard demonstrates the application of transfer learning and computer vision to manufacturing defect classification through a reproducible training pipeline, quantitative evaluation and an interactive inference application.