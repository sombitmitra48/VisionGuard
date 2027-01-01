
# VisionGuard — Final Project Report

## 1. Project Overview

VisionGuard is an AI-powered manufacturing defect detection system developed using deep learning and computer vision.

The objective is to classify product images into two categories:

- Normal
- Defective

The project uses ResNet-18 transfer learning and PyTorch to train a binary image classification model.

## 2. Dataset Description

The original MVTec AD dataset was used, covering all 15 product categories.

The source images were organized into two classes.

| Class | Images |
|---|---:|
| Normal | 4,096 |
| Defective | 1,258 |
| Total | 5,354 |

The custom dataset was divided into:

| Split | Normal | Defective | Total |
|---|---:|---:|---:|
| Training | 2,867 | 880 | 3,747 |
| Validation | 611 | 192 | 803 |
| Testing | 618 | 186 | 804 |

The split was category-aware and class-stratified.

The original dataset contains good images in its training folders and both good and defective images in its test folders. These were combined and randomly divided for this custom supervised classification experiment.

This is not the official MVTec AD benchmark protocol.

## 3. Data Preprocessing

The preprocessing pipeline included:

- Image integrity verification.
- Duplicate image checking.
- Conversion to RGB.
- Resizing to 224 × 224 pixels.
- Conversion to PyTorch tensors.
- ImageNet mean and standard deviation normalization.

Training augmentation included:

- Random rotation of up to 5 degrees.
- Brightness and contrast adjustment through ColorJitter.

Validation and testing used deterministic resizing and normalization without random augmentation.

## 4. Model Architecture

The selected architecture was ResNet-18 with ImageNet pretrained weights.

Transfer learning strategy:

- Initial convolutional layers frozen.
- Layer 1 and Layer 2 frozen.
- Layer 3 and Layer 4 fine-tuned.
- Final fully connected layer replaced with a two-class classification head.

Input shape: 3 × 224 × 224

Output shape: 2

Class mapping:

- 0 = Normal
- 1 = Defective

## 5. Training Configuration

Framework: PyTorch

Optimizer: Adam

Learning rate: 0.0001

Weight decay: 0.0001

Loss function: Weighted CrossEntropyLoss

Learning rate scheduler: ReduceLROnPlateau

Maximum epochs: 15

Early stopping patience: 4

Training was performed on a local CPU environment.

The best checkpoint was selected based on validation loss.

Best checkpoint: `checkpoints/visionguard_resnet18/best_model.pt`

Best validation loss: 0.1658

Best checkpoint epoch: 11

## 6. Evaluation Results

The final model was evaluated on 804 held-out test images.

### Overall Metrics

| Metric | Result |
|---|---:|
| Accuracy | 93.91% |
| ROC-AUC | 0.9827 |

### Class-wise Metrics

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Normal | 94.94% | 97.25% | 96.08% |
| Defective | 90.06% | 82.80% | 86.27% |

### Confusion Matrix

| Actual / Predicted | Normal | Defective |
|---|---:|---:|
| Normal | 601 | 17 |
| Defective | 32 | 154 |

### Performance Target Assessment

| Target | Required | Achieved | Status |
|---|---:|---:|---|
| Accuracy | >90% | 93.91% | Achieved |
| Defective Recall | >85% | 82.80% | Not achieved |
| ROC-AUC | >0.92 | 0.9827 | Achieved |

Two out of three performance targets were achieved.

The defective recall result indicates that further investigation and improvement would be needed before considering this system for practical inspection use.

## 7. Inference Implementation

A single-image inference pipeline was implemented.

It:

1. Loads the trained checkpoint.
2. Converts an input image to RGB.
3. Applies the evaluation preprocessing pipeline.
4. Performs model inference.
5. Calculates softmax probabilities.
6. Returns the predicted class and both class probabilities.

A command-line interface was implemented in:

`scripts/predict.py`

A shared inference module was implemented in:

`src/inference.py`

## 8. Web Application

A Streamlit application was implemented in `app.py`.

The application supports:

- Product image upload.
- Image preview.
- AI-based classification.
- Normal and defective probability display.
- Visual prediction result.

The web interface uses the same trained ResNet-18 checkpoint as the command-line inference pipeline.

## 9. Project Artifacts

Important generated artifacts include:

- Best and last model checkpoints.
- Training history CSV.
- Training curves.
- Confusion matrix.
- ROC curve.
- Classification report.
- Evaluation metrics JSON and CSV.
- Test predictions CSV.

## 10. Limitations

- The project uses a custom supervised classification protocol rather than the official MVTec benchmark.
- Defective recall remains below the specified target.
- Performance on real-world industrial images has not been independently validated.
- The application is intended for educational demonstration rather than production deployment.

## 11. Conclusion

VisionGuard demonstrates an end-to-end manufacturing defect classification workflow using ResNet-18 transfer learning.

The project includes dataset preparation, model training, evaluation, command-line inference and an interactive Streamlit application.

The model achieved 93.91% test accuracy and 0.9827 ROC-AUC. Although the defective recall target was not reached, the implementation provides a working foundation for further research and improvement in manufacturing image classification.
