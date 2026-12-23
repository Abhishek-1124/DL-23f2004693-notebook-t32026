
# SurfaceGuard AI — Industrial Surface Defect Detection & Segmentation

[![Python](https://img.shields.io/badge/Python-3-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)](https://pytorch.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF)](https://www.kaggle.com/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Deployment-FFD21E)](https://huggingface.co/spaces/AbhisFace/Industrial-Surface-Defect-Detection)

A deep learning-based industrial surface inspection system designed to detect and segment defects in metal surface images using custom CNN architectures, transfer learning, ensemble learning and optimized post-processing.

Developed as part of the **Deep Learning and Generative AI Project, IIT Madras BS in Data Science, Term 3, 2026**.

**[Live Deployment](https://huggingface.co/spaces/AbhisFace/Industrial-Surface-Defect-Detection) | [Project Notebook](DL-23f2004693-notebook-t32026.ipynb)**

---

## Project Overview

Manual inspection of industrial surfaces is time-consuming and susceptible to human error, especially when identifying small and irregular defects.

This project implements a multi-label semantic segmentation system capable of identifying four different categories of surface defects and generating pixel-level segmentation masks.

The project covers the complete deep learning lifecycle, including:

- Exploratory Data Analysis (EDA)
- Image preprocessing and feature engineering
- Data augmentation and class imbalance handling
- Custom CNN architecture development
- Transfer learning using pretrained models
- Hyperparameter tuning and experiment tracking
- Ensemble learning and Test-Time Augmentation (TTA)
- Model evaluation and error analysis
- Interactive model deployment

---

## Project Results

| Evaluation Metric | Score |
|---|---:|
| Kaggle Leaderboard Score | **0.72680** |
| Reported Kaggle Rank | **127** |
| Ensemble Validation Proxy | **0.75479** |
| Independent Holdout Proxy | **0.75310** |
| Holdout Foreground Dice | 0.65755 |
| Empty Mask Accuracy | 92.99% |
| Competition Cutoff | 0.65000 |

The final model exceeded the course cutoff by 0.07680.

Validation and holdout scores represent internal evaluation proxies and are reported separately from the Kaggle leaderboard score.

---

## Dataset

The dataset consists of industrial grayscale surface images annotated with four defect categories.

| Dataset Property | Description |
|---|---|
| Training Images | 11,393 |
| Test Images | 3,000 |
| Image Resolution | 128 × 800 pixels |
| Image Type | Grayscale |
| Number of Defect Classes | 4 |
| Annotation Format | Run-Length Encoding (RLE) |
| Training Annotation Rows | 45,572 |
| Submission Rows | 12,000 |

### Data Splitting

Image-level stratified splitting was used to preserve the distribution of defect categories and prevent data leakage.

| Dataset | Percentage | Images |
|---|---:|---:|
| Training | 80% | 9,114 |
| Validation | 10% | 1,139 |
| Holdout | 10% | 1,140 |

### Exploratory Data Analysis

- Analysed defect class distributions.
- Identified class imbalance and rare defect categories.
- Examined mask sizes and defect co-occurrence.
- Analysed image intensity and texture distributions.
- Identified clean and defective surface images.

Approximately 48.4% of training images contain no defects, making false-positive control an important part of the segmentation pipeline.

---

## System Architecture

```mermaid
flowchart TD
    A[Industrial Surface Image] --> B[Image Preprocessing]
    B --> C[EfficientNet-B3]
    B --> D[EfficientNet-B0]
    B --> E[Custom U-Net]
    C --> F[Segmentation and Presence Predictions]
    D --> F
    E --> F
    F --> G[Test-Time Augmentation]
    G --> H[Class-wise Ensemble Selection]
    H --> I[Thresholding and Post-processing]
    I --> J[Final Segmentation Masks]
    J --> K[RLE Submission]
    J --> L[Gradio Application]
```

---

## Models Implemented

Three different deep learning architectures were implemented, trained and evaluated.

### 1. Custom U-Net — Built from Scratch

A lightweight encoder-decoder segmentation architecture developed without pretrained weights.

- Convolutional encoder and decoder blocks
- Skip connections
- Batch normalization
- Multi-scale feature extraction
- Grayscale texture branch
- Auxiliary defect-presence prediction
- Pixel-level segmentation

### 2. EfficientNet-B0 — Transfer Learning

An ImageNet-pretrained EfficientNet-B0 encoder integrated with a custom segmentation decoder.

- Transfer learning
- Computationally efficient architecture
- Multi-scale feature extraction
- Fine-tuning of pretrained weights
- Texture-aware feature fusion

### 3. EfficientNet-B3 — Transfer Learning

An ImageNet-pretrained EfficientNet-B3 model designed to capture more complex surface defect patterns.

- Higher feature extraction capacity
- Encoder-decoder architecture
- Multi-scale skip connections
- Fine-grained defect localization
- Auxiliary class-presence prediction

### Model Performance Comparison

| Model | Parameters | Best Epoch | Validation Proxy |
|---|---:|---:|---:|
| Custom U-Net | 608,816 | 12 | 0.61831 |
| EfficientNet-B0 | 3,787,904 | 12 | 0.72497 |
| EfficientNet-B3 | 10,319,660 | 16 | 0.74030 |
| **Calibrated Ensemble** | — | — | **0.75479** |

EfficientNet-B3 achieved the strongest individual performance. The final class-wise ensemble selected EfficientNet-B3 and EfficientNet-B0 predictions, while the scratch U-Net served as a comparative baseline.

---

## Data Preprocessing

The preprocessing pipeline includes:

- Run-Length Encoding (RLE) mask decoding
- Grayscale image normalization
- ImageNet normalization for pretrained encoders
- Native aspect ratio preservation
- Binary mask generation
- Dataset integrity validation
- Class imbalance-aware sampling

### Data Augmentation

The following augmentation techniques were applied during training:

- Horizontal flipping
- Vertical flipping
- Defect-aware random cropping
- Gamma adjustment
- Intensity transformation
- Gain adjustment

Spatial augmentations were applied consistently to both images and segmentation masks.

---

## Training and Optimization

The models were trained using PyTorch with GPU acceleration on Kaggle.

### Optimization Techniques

- AdamW optimizer
- Learning rate warmup
- Cosine learning rate scheduling
- Mixed Precision Training (AMP)
- Gradient clipping
- Exponential Moving Average (EMA)
- Early stopping
- Weighted sampling
- Progressive crop-to-full-resolution training
- Checkpoint saving

### Loss Function

A combined loss function was implemented to improve segmentation quality and address class imbalance.

$$
L = 0.34L_{BCE} + 0.48L_{PositiveDice} + 0.18L_{PooledDice} + 0.12L_{Presence}
$$

The loss combines:

- Weighted Binary Cross-Entropy Loss
- Positive-mask Dice Loss
- Pooled Dice Loss
- Auxiliary Presence Classification Loss

---

## Experiment Tracking

Weights & Biases (W&B) was used during earlier model development and experimentation.

Tracked experiments included:

- Training and validation loss
- Dice coefficient
- Intersection over Union (IoU)
- Learning rate configurations
- Model architecture comparisons
- Hyperparameter experiments

Earlier experiments compared Custom U-Net, ResNet34 and EfficientNet-B0. Final model training histories were recorded separately using saved Kaggle training outputs.

---

## Ensemble Learning and Post-processing

The final inference pipeline uses multiple optimization techniques to improve segmentation predictions.

### Test-Time Augmentation (TTA)

Predictions are generated using the original image and its horizontally flipped version. The flipped predictions are realigned and averaged with the original predictions.

### Class-wise Ensemble

Class-specific ensemble weights are calibrated using validation predictions to combine complementary model outputs.

### Post-processing

- Class-specific probability thresholding
- Minimum mask area filtering
- Defect presence gating
- False-positive reduction
- Final binary mask generation
- RLE encoding for competition submission

The calibrated ensemble improved the internal validation proxy from 0.74030 to 0.75479 compared with the strongest individual model.

---

## Evaluation Metrics

The project evaluates segmentation performance using foreground-aware metrics.

### Dice Coefficient

$$
Dice = \frac{2|P \cap G|}{|P| + |G|}
$$

Where:

- P represents the predicted mask.
- G represents the ground-truth mask.

### Internal Evaluation Proxy

$$
Score = 0.70 \times ForegroundDice + 0.20 \times FalsePositiveScore + 0.10 \times EmptyMaskAccuracy
$$

This evaluation proxy balances segmentation accuracy and false-positive control. It is not a verified exact reproduction of the Kaggle scoring implementation.

### Class-wise Holdout Performance

| Defect Class | Foreground Dice | Empty Mask False-Alarm Rate |
|---|---:|---:|
| Defect A | 0.46367 | 5.80% |
| Defect B | 0.48948 | 2.61% |
| Defect C | 0.67718 | 20.74% |
| Defect D | 0.76090 | 2.99% |

---

## Model Deployment

The trained inference pipeline is deployed as an interactive Gradio application on Hugging Face Spaces.

### Live Application

[SurfaceGuard AI — Industrial Surface Defect Detection](https://huggingface.co/spaces/AbhisFace/Industrial-Surface-Defect-Detection)

### Application Features

- Upload industrial surface images.
- Automatically identify defect categories.
- Generate pixel-level segmentation masks.
- Display colour-coded defect overlays.
- Display class-presence scores.
- Calculate segmented defect pixel counts.
- Perform inference using saved model checkpoints.

The deployment uses trained model weights and calibrated inference settings without requiring retraining. Local CPU inference was tested, and the application supports GPU inference when available.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Model Architectures | U-Net, EfficientNet-B0, EfficientNet-B3 |
| Computer Vision | OpenCV |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib |
| Experiment Tracking | Weights & Biases |
| Training Platform | Kaggle |
| Deployment | Gradio, Hugging Face Spaces |
| Version Control | Git, GitHub |

---

## Repository Structure

```text
DL-23f2004693-notebook-t32026/
│
├── notebooks/
│
├── DL-23f2004693-notebook-t32026.ipynb
├── milestone_1.ipynb
├── milestone_3.ipynb
├── 23f2004693_DG_T32026.pdf
└── README.md
```

---

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/Abhishek-1124/DL-23f2004693-notebook-t32026.git

cd DL-23f2004693-notebook-t32026
```

### Run the Project

1. Open the main project notebook in Kaggle.
2. Attach the SurfaceGuard AI competition dataset.
3. Enable GPU acceleration.
4. Verify the dataset paths and model configuration.
5. Make the required pretrained weights available.
6. Execute the notebook cells sequentially.
7. Train and evaluate the models.
8. Generate the final `submission.csv` file.

Competition data and required model weights must be made available separately. Results may vary depending on the hardware, software environment and random seed.

Alternatively, use the deployed Hugging Face application for inference without retraining.

---

## Future Improvements

- Improve segmentation of small and rare defects.
- Reduce false-positive predictions.
- Explore advanced segmentation architectures.
- Improve class imbalance handling.
- Optimize inference latency and memory consumption.
- Evaluate model generalization across different industrial surfaces.
- Explore real-time industrial surface inspection.

The application is an academic prototype and has not been validated for production quality control.

---

## References

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Gradio Documentation](https://www.gradio.app/docs)
- [Weights & Biases](https://wandb.ai/)

---

## Author

**Abhishek Kumar**

BS in Data Science — Indian Institute of Technology Madras

- GitHub: [Abhishek-1124](https://github.com/Abhishek-1124)
- Deployment: [SurfaceGuard AI](https://huggingface.co/spaces/AbhisFace/Industrial-Surface-Defect-Detection)

---

Developed as part of the Deep Learning and Generative AI Project at IIT Madras.
