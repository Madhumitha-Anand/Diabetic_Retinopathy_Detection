# Diabetic Retinopathy Detection Using ResNet50

An AI-powered retinal image classification system that uses deep learning and transfer learning to classify retinal fundus images into **Diabetic Retinopathy (DR)** and **No Diabetic Retinopathy (No_DR)** categories.

## Live Demo

**Try the application:** (https://diabeticretinopathyydetection.streamlit.app/)
**GitHub Repository:** [Diabetic Retinopathy Detection](https://github.com/Madhumitha-Anand/Diabetic_Retinopathy_Detection)

---

## Overview

Diabetic Retinopathy is an eye condition associated with diabetes that can affect vision. Early identification and appropriate clinical assessment are important in managing the condition.

This project explores the use of deep learning for binary classification of retinal fundus images.

A **ResNet50 convolutional neural network with transfer learning** is used to classify uploaded retinal images into two categories:

- **DR:** Diabetic Retinopathy detected by the model.
- **No_DR:** No Diabetic Retinopathy detected by the model.

The trained model is integrated into an interactive Streamlit application, allowing users to upload retinal images and view predictions.

## Key Features

- Deep learning-based retinal image classification.
- ResNet50 transfer learning with ImageNet pretrained weights.
- Binary classification: DR and No_DR.
- Image preprocessing and augmentation.
- Class weighting to address class distribution.
- Interactive image-upload interface using Streamlit.
- TensorFlow/Keras model integration.
- Cloud deployment through Streamlit Community Cloud.


## Model Architecture

The project uses **ResNet50**, a deep convolutional neural network pretrained on ImageNet.

Transfer learning is applied by adapting the pretrained network for retinal image classification.

### Model Workflow

1. Input retinal fundus image.
2. Image resizing to 224 × 224 pixels.
3. Pixel normalization.
4. ResNet50 feature extraction.
5. Global Average Pooling.
6. Batch Normalization.
7. Fully connected Dense layer with ReLU activation.
8. Dropout regularization.
9. Softmax output layer for binary classification.

## Dataset

The project uses the Kaggle APTOS 2019 Blindness Detection dataset.

The original dataset contains 3,662 labelled retinal fundus images with five diabetic retinopathy severity grades (0–4).

For this project, the labels are grouped into two categories:

| Original Diagnosis | Binary Class |
|---|---|
| 0 | No_DR |
| 1, 2, 3, 4 | DR |

The resulting binary dataset contains:

- DR: 1,857 images
- No_DR: 1,805 images

**Dataset source:** [APTOS 2019 Blindness Detection – Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data)

The dataset is not included in this repository because of its size.

## Application Screenshots

<img width="741" height="397" alt="image" src="https://github.com/user-attachments/assets/903518be-839c-43f0-b70c-e510e5d940e9" />

<img width="637" height="866" alt="image" src="https://github.com/user-attachments/assets/ab3f4a75-8e4f-4ec3-80d3-b55b8310bb94" />

<img width="638" height="828" alt="image" src="https://github.com/user-attachments/assets/956a1719-c8b1-4e83-8b73-b2b5c078c62e" />


## Disclaimer

This project is an academic machine learning project developed for educational and research purposes. It is not a certified medical diagnostic tool. Predictions should not replace professional ophthalmological examination or medical advice.

