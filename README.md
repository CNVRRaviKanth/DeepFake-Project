# DeepFake / AI-Generated Image Detection (CIFAKE)

A deep learning project for detecting AI-generated (synthetic) images versus real photographs using **32×32 RGB images** from the **CIFAKE** dataset. The project covers end-to-end Exploratory Data Analysis (EDA), data quality & leakage checks, noise analysis, preprocessing, and a comparison between a **Baseline CNN** and a **Hybrid CNN + Multi-Head Self-Attention (MHA)** model built with TensorFlow/Keras.

---

## Dataset

This project uses the **CIFAKE: Real and AI-Generated Synthetic Images** dataset, which pairs real images from CIFAR-10 with synthetic images generated using Latent Diffusion (Stable Diffusion) across 10 object categories, framed as a binary classification task (`REAL` vs. `FAKE`).

- **Kaggle Dataset Link:** [CIFAKE: Real and AI-Generated Synthetic Images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
- **Image Resolution:** `32 × 32 × 3` (RGB JPEG)
- **Raw Dataset Split:**
  - **Training set (`archive/train/`):** 100,000 images (`50,000 REAL`, `50,000 FAKE`)
  - **Test set (`archive/test/`):** 20,000 images (`10,000 REAL`, `10,000 FAKE`) — *19,584 images after duplicate removal*

---

## Repository Structure

```text
DeepFake-Project/
├── archive/
│   ├── train/
│   │   ├── REAL/                  # 50,000 real training images
│   │   └── FAKE/                  # 50,000 synthetic training images
│   └── test/
│       ├── REAL/                  # 10,000 real test images
│       └── FAKE/                  # 9,584 synthetic test images (after deduplication)
├── project.ipynb                  # Main Jupyter Notebook (EDA, preprocessing, training, evaluation)
├── EDA_and_preprocessing_steps.txt# Reference notes on EDA methodology, MD5 hashing, and noise metrics
├── project_analysis.txt           # Engineering rationale for blur/contrast handling on 32×32 images
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## End-to-End Pipeline & Steps Involved

### 1. Data Loading & Initial Inspection
- Loaded image data using `tf.keras.utils.image_dataset_from_directory` with `batch_size=32` and `label_mode="binary"`:
  - `train_ds` (`shuffle=True`): 100,000 images across 2 classes.
  - `test_ds` (`shuffle=False`): 20,000 images across 2 classes.
- Verified individual image dimensions using `tf.keras.utils.load_img` and `img_to_array` → `(32, 32, 3)`. Because the dataset is uniformly 32×32, no upscaling (e.g., to 224×224) is performed.

### 2. Exploratory Data Analysis (EDA) & Data Quality Checks

1. **Class Distribution & Balance Check**
   - Counted files per class directory and plotted bar charts with Matplotlib:
     - **Train:** `REAL: 50,000`, `FAKE: 50,000` (50% / 50% balanced).
     - **Test (initial):** `REAL: 10,000`, `FAKE: 10,000` (50% / 50% balanced).
2. **Sample Visualization**
   - Displayed sample images from `archive/train/REAL` using `PIL.Image` and `matplotlib.pyplot` to visually verify label correctness and image readability.
3. **Shape Consistency Check**
   - Iterated through every image in both `archive/train` and `archive/test` and aggregated shapes using `collections.Counter`:
     - Train: `Counter({(32, 32, 3): 100000})`
     - Test: `Counter({(32, 32, 3): 20000})`
   - Confirmed 100% shape and channel consistency across all 120,000 images.
4. **Exact Duplicate Detection & Removal (MD5 Hashing)**
   - Computed MD5 checksums (`hashlib.md5`) for every image file to identify exact byte-level duplicates:
     - **Train set:** **920** duplicate hash groups detected (retained in training).
     - **Test set:** **38** duplicate hash groups detected. Duplicate copies (`paths[1:]`) were removed from `archive/test/` using `os.remove` to ensure valid, unbiased evaluation.
5. **Train–Test Data Leakage Check**
   - Cross-checked all remaining test image MD5 hashes against the training hash dictionary (`train_hash_dict`).
   - **Result:** **0** overlapping hashes found (zero train–test data leakage).
   - **Post-deduplication Test Class Counts:** `REAL: 10,000`, `FAKE: 9,584` (19,584 total; negligible class imbalance).

### 3. Noise Analysis (Blur, Brightness & Contrast)

1. **Blur Detection (Laplacian Variance)**
   - Converted images to grayscale (`cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`) and computed `cv2.Laplacian(gray, cv2.CV_64F).var()`.
   - Plotted histograms of Laplacian variance for both training and test sets.
   - Using `BLUR_THRESHOLD = 30` (appropriate for 32×32 resolution):
     - **Train set:** **2** blurry images detected (`variance < 30`).
     - **Test set (19,584 images):** **0** blurry images detected (`variance < 30`).
   - **Decision:** Blurry images are not artificially sharpened, as sharpening cannot recover lost texture and introduces artificial artifacts that mislead CNNs.
2. **Brightness & Contrast Analysis**
   - Computed per-image grayscale mean intensity (`gray.mean()`) for brightness and standard deviation (`gray.std()`) for contrast across the training set:
     - **Extreme Brightness (`mean < 40` or `mean > 200`):** 859 images flagged.
     - **Extreme Contrast (`std < 20` or `std > 60`):** 28,760 images flagged.
   - **Decision:** Retained all images without manual contrast enhancement (no Histogram Equalization, CLAHE, or Gamma correction). On low-resolution 32×32 images, manual contrast enhancement alters natural pixel statistics and amplifies noise, whereas CNNs with Batch Normalization and ReLU learn contrast invariance internally.

### 4. Label Encoding, Splitting & Normalization

1. **Global Label Encoding & Stratified Split**
   - Collected all 100,000 file paths and class labels from `archive/train`.
   - Fitted `sklearn.preprocessing.LabelEncoder()` on all labels **before** splitting to guarantee a consistent global label mapping across splits (`FAKE` → `0`, `REAL` → `1`).
   - Performed an **80/20 stratified split** using `train_test_split(..., test_size=0.2, stratify=class_labels, random_state=42)`:
     - **Training set (`X_train`, `y_train`):** 80,000 images
     - **Validation set (`X_val`, `y_val`):** 20,000 images
   - Transformed `y_train` and `y_val` with the fitted `LabelEncoder`.
2. **Pixel Normalization**
   - Loaded each image at `target_size=(32, 32)` and normalized pixel values from `[0, 255]` to `[0.0, 1.0]` (`img / 255.0`), storing `X_train_ds` and `X_val_ds` as NumPy arrays.

### 5. Model Architectures & Training

Both models were trained for **15 epochs** with **batch size 32** (2,500 steps/epoch), **Adam optimizer (`lr=0.001`)**, **Binary Cross-Entropy loss**, and **Accuracy** as the evaluation metric.

#### Model 1: Baseline CNN (`Sequential`)
A lightweight 2-block convolutional network:
- `Conv2D(32, (3, 3), padding='valid', activation='relu', input_shape=(32, 32, 3))` → `MaxPool2D((2, 2))`
- `Conv2D(32, (3, 3), padding='valid', activation='relu')` → `MaxPool2D((2, 2))`
- `Flatten()` → `Dense(64, activation='relu')` → `Dense(1, activation='sigmoid')`
- **Total Parameters:** 84,001 (all trainable, 328.13 KB)

#### Model 2: Hybrid CNN + Multi-Head Self-Attention (`build_cnn_mha`)
Combines local spatial feature extraction with global token-level self-attention:
- **CNN Backbone:**
  - `Conv2D(32, 3, padding='same', activation='relu')` → `BatchNormalization()` → `MaxPooling2D(2)` *(16×16)*
  - `Conv2D(64, 3, padding='same', activation='relu')` → `BatchNormalization()` → `MaxPooling2D(2)` *(8×8)*
  - `Conv2D(128, 3, padding='same', activation='relu')` → `BatchNormalization()` *(8×8×128)*
- **Multi-Head Self-Attention Block:**
  - `Reshape((64, 128))` — flattens the 8×8 spatial grid into 64 tokens of 128 features
  - `MultiHeadAttention(num_heads=4, key_dim=32)` applied as self-attention
  - Residual connection (`Add`) + `LayerNormalization()`
- **Classification Head:**
  - `GlobalAveragePooling1D()` → `Dense(128, activation='relu')` → `Dropout(0.5)` → `Dense(1, activation='sigmoid')`
- **Total Parameters:** 177,089 (176,641 trainable, 448 non-trainable, 691.75 KB)

---

## Results Summary

| Model | Total Params | Train Acc (Epoch 15) | Train Loss (Epoch 15) | Val Acc (Epoch 15) | Val Loss (Epoch 15) | Best Val Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline CNN** | 84,001 | 96.99% | 0.0767 | 93.42% | 0.2159 | 93.42% |
| **CNN + Multi-Head Attention** | 177,089 | 97.45% | 0.0680 | 94.88% | 0.1489 | **95.12%** *(Epoch 10)* |

- Adding **Batch Normalization**, a deeper **3-stage CNN backbone**, **Multi-Head Self-Attention**, and **Dropout (0.5)** improved validation accuracy from **93.42%** to **94.88%** (peaking at **95.12%**) and reduced validation loss from **0.2159** to **0.1489** (lowest **0.1426** at Epoch 12).

---

## Getting Started

### Prerequisites
- Python 3.9+
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

### Running the Project
1. Download the dataset from Kaggle: [CIFAKE: Real and AI-Generated Synthetic Images](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) and extract it into `archive/` so that `archive/train/` and `archive/test/` each contain `REAL/` and `FAKE/` subdirectories.
2. Open and run `project.ipynb` sequentially in Jupyter Notebook, JupyterLab, or VS Code.
