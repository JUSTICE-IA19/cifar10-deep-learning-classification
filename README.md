# CIFAR-10 Image Classification

Comparative study of deep learning architectures for multi-class image classification on the CIFAR-10 dataset (60,000 RGB images, 32x32, 10 classes).

## Architectures Evaluated
- **MLP**: Baseline fully-connected network (`Flatten` -> `Dense(128)` -> `Softmax`).
- **CNN**: 2 convolutional layers with `MaxPooling2D` and `Dropout`.
- **CNN V2**: 4 convolutional layers using the `BatchNormalization -> ReLU -> Dropout` pattern.
- **Transfer Learning (VGG16)**: Frozen ImageNet-pretrained `VGG16` backbone with a custom classification head.

## Results (10 Epochs)
| Model | Test Loss | Test Accuracy |
| :--- | :---: | :---: |
| MLP | 1.5630 | 44.59% |
| CNN | 0.8740 | 69.82% |
| **CNN V2** | **0.7353** | **76.55%** |
| VGG16 (Transfer Learning) | 1.1577 | 59.48% |

## Key Takeaway
The custom **CNN V2** architecture achieved the best performance (**76.55% accuracy**, **0.7353 loss**), outperforming both the baseline MLP and the frozen VGG16 backbone (which is typically better suited for higher-resolution images than 32x32).

## Stack
- Python 3
- TensorFlow / Keras
- NumPy, Matplotlib
- Google Colab (T4 GPU)
