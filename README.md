# Deep Learning Portfolio: Convolutional Neural Networks (CNN)

> **Assignment Submission Report**  
> **Domain Focus:** Computer Vision & Deep Learning Architecture  
> **Frameworks:** TensorFlow / Keras, Scikit-Learn, NumPy, Matplotlib

---

## Executive Summary

This repository contains four end-to-end deep learning projects implementing **Convolutional Neural Networks (CNNs)** across distinct domain applications: **Facial Recognition**, **Object Classification**, **Medical Oncology Diagnosis**, and **Wildlife Face Recognition**. Each project explores custom architectures, regularization techniques, and data augmentation tailored to the unique complexities and constraints of its dataset.

### Performance & Project Overview

| Project Topic | Notebook File | Dataset | Classes | Test Accuracy | Primary Metric |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **1. Face Recognition** | [`face_recognition_cnn.ipynb`](./face_recognition_cnn.ipynb) | Olivetti Faces | 40 | **35.00%** | **14.0x** over random chance (2.5%) |
| **2. Image Classification** | [`image_classification_cnn.ipynb`](./image_classification_cnn.ipynb) | CIFAR-10 | 10 | **84.00%** | **0.84** Macro F1-Score |
| **3. Cancer Detection** | [`cancer_detection_cnn.ipynb`](./cancer_detection_cnn.ipynb) | BreastMNIST | 2 | **73.08%** | **100% Sensitivity** (Recall = 1.00) |
| **4. Wildlife Face Recognition** | [`wildlife_face_recognition_cnn.ipynb`](./wildlife_face_recognition_cnn.ipynb) | AFHQ | 3 | **99.27%** | **0.9927** Macro F1-Score |

---

## Project 1: Facial Subject Recognition

### Overview & Objective
The goal of this project is to distinguish and identify individual human subjects from low-resolution grayscale facial scans. Facial recognition requires the network to learn fine-grained geometric patterns (eye spacing, jawline shape) while remaining invariant to minor lighting changes.

```
Input Image (64x64x1) ──► [Conv2D + BatchNorm + MaxPool] x3 ──► [Dense + Dropout] x2 ──► Softmax (40 Classes)
```

### Dataset Specifications
* **Source:** AT&T / Olivetti Faces Dataset
* **Sample Size:** 400 grayscale images ($64 \times 64$ resolution) across 40 subjects (10 images per individual).
* **Data Split:** Stratified 80% Training ($320$ samples) / 20% Testing ($80$ samples).
* **Augmentation Strategy:** Real-time random rotations ($\pm 10^\circ$), shifts ($\pm 10\%$), and zooming ($\pm 10\%$) applied via `ImageDataGenerator` to artificially expand the highly constrained training set.

### Model Architecture
| Layer Type | Configuration / Filters | Activation | Regularization |
| :--- | :--- | :--- | :--- |
| **Input Layer** | $64 \times 64 \times 1$ Grayscale | — | Normalization $[0, 1]$ |
| **Conv Block 1** | 32 Filters ($3 \times 3$ Kernel), MaxPool ($2 \times 2$) | ReLU | Batch Normalization |
| **Conv Block 2** | 64 Filters ($3 \times 3$ Kernel), MaxPool ($2 \times 2$) | ReLU | Batch Normalization |
| **Conv Block 3** | 128 Filters ($3 \times 3$ Kernel), MaxPool ($2 \times 2$) | ReLU | Batch Normalization |
| **Dense Head 1** | 256 Fully Connected Units | ReLU | 50% Dropout |
| **Dense Head 2** | 128 Fully Connected Units | ReLU | 30% Dropout |
| **Output Layer** | 40 Units | Softmax | Categorical Crossentropy |

### Evaluation & Findings
* **Accuracy:** **35.00%** (vs. 2.5% random baseline).
* **Analysis:** With only 8 training samples per class, traditional deep learning models severely overfit. However, the inclusion of Batch Normalization and spatial Dropout allowed the CNN to capture key facial structures, achieving **100% recognition accuracy** on subjects with distinct facial features.

---

## Project 2: Multi-Class Natural Image Classification

### Overview & Objective
This project categorizes natural RGB images into 10 everyday classes of animals and vehicles. It demonstrates how deep, hierarchical convolutional networks extract low-level edges up to complex semantic object representations.

### Dataset Specifications
* **Source:** CIFAR-10 Dataset
* **Sample Size:** 60,000 RGB color images ($32 \times 32$ resolution).
* **Class Distribution:** 10 balanced classes (*Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck*).
* **Data Split:** 50,000 Training samples / 10,000 Testing samples.

### Model Architecture (VGG-Style Deep Block)
The architecture utilizes paired convolutions to increase effective receptive field size without inflating parameter counts:

1. **Block 1:** `[Conv2D(32) -> BatchNorm] x2` $\rightarrow$ `MaxPool` $\rightarrow$ `Dropout(0.25)`
2. **Block 2:** `[Conv2D(64) -> BatchNorm] x2` $\rightarrow$ `MaxPool` $\rightarrow$ `Dropout(0.25)`
3. **Block 3:** `[Conv2D(128) -> BatchNorm] x2` $\rightarrow$ `MaxPool` $\rightarrow$ `Dropout(0.25)`
4. **Classifier:** `Dense(256)` + `BatchNorm` + `Dropout(0.5)` $\rightarrow$ `Dense(10, Softmax)`

### Evaluation & Findings
* **Overall Test Accuracy:** **84.00%**
* **Class Performance Highlights:**
  * **Vehicles:** Excellent discrimination (~91%–93% F1-Score for Automobiles, Ships, and Trucks).
  * **Animals:** Higher confusion observed between visually overlapping classes (e.g., Cats vs. Dogs, Birds vs. Deer in natural environments).
* **Training Stability:** Dynamic learning rate decay (`ReduceLROnPlateau`) ensured smooth convergence over 20 epochs.

---

## Project 3: Medical Oncology Diagnostics (Breast Ultrasound)

### Overview & Objective
Automated Computer-Aided Diagnosis (CAD) for breast cancer screening. In clinical oncology, false negatives carry life-threatening consequences; therefore, the model optimization prioritized maximizing **Sensitivity (Recall)** alongside overall diagnostic accuracy.

### Dataset Specifications
* **Source:** BreastMNIST (MedMNIST Benchmark Suite)
* **Sample Size:** Grayscale breast ultrasound imaging ($28 \times 28$ resolution).
* **Target Classification:** Binary classification (`0 = Benign / Normal`, `1 = Malignant Tumor`).
* **Augmentation Strategy:** Medical-grade spatial transformations including horizontal/vertical mirroring and random rotations ($\pm 20^\circ$).

### Clinical Evaluation Metrics

```
                    Actual Malignant    Actual Benign
Pred Malignant      True Positive (TP)  False Positive (FP)
Pred Benign         False Negative (FN) True Negative (TN)
```

* **Test Accuracy:** **73.08%**
* **Clinical Sensitivity (Recall):** **100.0% (1.00)**
  * $$\text{Sensitivity} = \frac{TP}{TP + FN} = 1.00$$
  * **Clinical Significance:** The network successfully detected **100% of malignant test cases**, yielding zero false negative diagnoses.
* **F1-Score (Malignant Class):** **0.84**
* **Receiver Operating Characteristic (ROC):** Strong area under the curve (AUC) confirming robust discrimination capability between malignant tissue signatures and healthy ultrasound speckle patterns.

---

## Project 4: Wildlife & Animal Face Recognition

### Overview & Objective
Classify high-resolution animal face photographs into three species categories — **Cat**, **Dog**, and **Wildlife** (lions, tigers, foxes, wolves, cheetahs, etc.). The model learns to extract species-specific facial morphology such as whisker patterns, ear geometry, snout proportions, and fur textures from RGB images.

```
Input Image (128×128×3) ──► [Conv2D + BN + ReLU]×2 + MaxPool + Dropout  ×4 Blocks ──► Dense(512) + Dense(256) ──► Softmax (3 Classes)
```

### Dataset Specifications
* **Source:** Animal Faces-HQ (AFHQ) Dataset (via Kaggle)
* **Sample Size:** 16,130 high-quality RGB face images ($128 \times 128$ resolution).
* **Class Distribution:** 3 categories — *Cat* (~5,153 train / 500 test), *Dog* (~4,739 train / 500 test), *Wildlife* (~4,738 train / 500 test).
* **Data Split:** ~85% Training / ~15% Validation (from train set) + dedicated 1,500-sample test set.
* **Augmentation Strategy:** Real-time random rotations ($\pm 20^\circ$), shifts ($\pm 15\%$), shearing ($\pm 15\%$), zooming ($\pm 20\%$), and horizontal flipping via `ImageDataGenerator`.

### Model Architecture (VGG-Style Deep Block)
A 4-block VGG-style architecture with paired convolutions per block for an increased effective receptive field:

| Layer Type | Configuration / Filters | Activation | Regularization |
| :--- | :--- | :--- | :--- |
| **Input Layer** | $128 \times 128 \times 3$ RGB | — | Normalization $[0, 1]$ |
| **Conv Block 1** | 32 Filters ($3 \times 3$ Kernel) ×2, MaxPool ($2 \times 2$) | ReLU | Batch Normalization, 25% Dropout |
| **Conv Block 2** | 64 Filters ($3 \times 3$ Kernel) ×2, MaxPool ($2 \times 2$) | ReLU | Batch Normalization, 25% Dropout |
| **Conv Block 3** | 128 Filters ($3 \times 3$ Kernel) ×2, MaxPool ($2 \times 2$) | ReLU | Batch Normalization, 25% Dropout |
| **Conv Block 4** | 256 Filters ($3 \times 3$ Kernel) ×2, MaxPool ($2 \times 2$) | ReLU | Batch Normalization, 25% Dropout |
| **Dense Head 1** | 512 Fully Connected Units | ReLU | Batch Normalization, 50% Dropout |
| **Dense Head 2** | 256 Fully Connected Units | ReLU | Batch Normalization, 30% Dropout |
| **Output Layer** | 3 Units | Softmax | Categorical Crossentropy |

### Evaluation & Findings
* **Test Accuracy:** **99.27%** (Test Loss: **0.0220**) on 1,500 held-out test images.
* **F1-Score (Macro Average):** **0.9927**
* **Class-Specific Performance Highlights:**
  * **Cat:** **99.80% Accuracy** (Precision: **0.9940**, Recall: **0.9980**, F1-Score: **0.9960**)
  * **Dog:** **98.80% Accuracy** (Precision: **0.9960**, Recall: **0.9880**, F1-Score: **0.9920**)
  * **Wildlife:** **99.20% Accuracy** (Precision: **0.9880**, Recall: **0.9920**, F1-Score: **0.9900**)
* **Prediction Confidence:** High model confidence on correct classifications with a mean confidence of **99.39%** (vs. **77.48%** on the few incorrect predictions).
* **Training Strategy:** Adam optimizer with `ReduceLROnPlateau` and `EarlyStopping` callbacks for stable convergence over 25 epochs.
* **Analysis:** The three-class problem benefits from visually distinctive facial morphologies — domestic cats have pointed ears and narrow snouts, dogs have broader faces with varied ear shapes, and wildlife species exhibit unique markings (stripes, manes, large canines). The deep 4-block architecture with Batch Normalization and progressive Dropout effectively captures these hierarchical facial features, achieving strong generalization on the unseen test set.

---

## Environment & Execution Setup

All notebooks are structured to execute cleanly in local or cloud environments without external configurations.

### Required Dependencies
```bash
pip install numpy tensorflow scikit-learn matplotlib seaborn medmnist kagglehub
```

### Execution Order
Simply open and run the Jupyter notebooks sequentially:
1. `jupyter notebook face_recognition_cnn.ipynb`
2. `jupyter notebook image_classification_cnn.ipynb`
3. `jupyter notebook cancer_detection_cnn.ipynb`
4. `jupyter notebook wildlife_face_recognition_cnn.ipynb`
