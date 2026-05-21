# Computer Vision: Deep Learning Pipeline for Structural Defect Inspection

An end-to-end computer vision and mechatronic diagnostics framework designed to automate structural health inspections on concrete infrastructure. This pipeline bypasses the need for high-compute, cloud-based architectures by pairing deep feature extraction with lightweight statistical classifiers, making it ideal for edge deployment on autonomous robotics platforms.

## Technical Architecture Overview
The system processes raw visual inputs through an optimized hybrid machine learning stack:
1. **Inputs & Preprocessing:** Standardizes raw inspection images into $224 \times 224 \times 3$ RGB arrays.
2. **Deep Feature Extraction:** Leverages a pre-trained VGG16 Convolutional Neural Network (CNN) trained on ImageNet (with top layers excluded) as a robust spatial feature extractor, transforming raw pixels into a high-level 512-dimensional semantic vector space.
3. **Dimensional Optimization (PCA):** Conducts Principal Component Analysis to map feature redundancies and evaluate correlation structures.
4. **Lightweight Classification:** Trains a Logistic Regression classifier on the optimized feature representations to establish a clear statistical hyperplane separating "Crack" vs. "No Crack" conditions.
5. **Unsupervised Diagnostics (K-Means):** Implements unsupervised clustering on true positive instances to automatically categorize structural failures into distinct geometric sub-types (e.g., thick, jagged, and hairline cracks) for automated severity verification.

---

## Performance Metrics & Analysis

### 1. Feature Redundancy & Correlational Analysis
By applying Principal Component Analysis (PCA) to the 512-dimensional vector space, the pipeline revealed significant feature redundancy introduced by the deep convolutional layers. 

* **95% of the total dataset variance is captured within the first 101 principal components.**
* This diagnostic proves that the input feature space can be compressed by approximately **80%** with negligible information loss, demonstrating a clear pathway for hyper-accelerating training cycles and minimizing memory overhead for embedded deployment (e.g., Raspberry Pi or NVIDIA Jetson edge devices).

### 2. Classification Accuracy
Evaluated against a balanced validation dataset of 600 images, the hybrid VGG16-Logistic Regression architecture achieved near-perfect classification capabilities:

* **Global Classification Accuracy:** 99.67%
* **Precision / Recall:** 1.00 Precision and 1.00 Recall across both structural conditions, demonstrating exceptional robustness against complex background noise and concrete textures.
* **Confusion Matrix Result:** Out of 600 distinct inspection images, the model registered only one False Positive and one False Negative error.

### 3. Unsupervised Style Diagnostics
To evaluate model stability across varied crack topologies, unsupervised K-Means clustering ($K=3$) was performed on the true positive dataset to isolate defect styles:
* **Style 1 (Thick/Dark Fractures):** 100.0% Classification Accuracy 
* **Style 2 (Jagged/Irregular Faults):** 100.0% Classification Accuracy
* **Style 3 (Fine/Hairline Fractures):** 98.5% Classification Accuracy

This diagnostic confirms that the high-level semantic features extracted by the VGG16 base remain highly stable across distinct physical manifestations of structural damage, capturing subtle variances down to fine hairline fractures.

---

## Repository Structure & Dependencies
To deploy this pipeline locally, clone the repository and install the verified dependencies:

```bash
git clone [https://github.com/sjones-code/Concrete-Crack-Inspection.git](https://github.com/sjones-code/Concrete-Crack-Inspection.git)
cd Concrete-Crack-Inspection
pip install -r requirements.txt
