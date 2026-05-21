import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing import image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import random

# Here is the code that sorts through the Concrete Crack Images for Classification dataset,
# extracts deep features using a pre-trained VGG16 model, performs PCA to analyze input correlations
# and trains a Logistic Regression model to classify images as cracked or non-cracked concrete.

# 1. Formatting Inputs and Outputs
DATA_DIR = './Concrete Crack Images for Classification'
POSITIVE_DIR = os.path.join(DATA_DIR, 'Positive')
NEGATIVE_DIR = os.path.join(DATA_DIR, 'Negative')
IMAGE_SIZE = (224, 224)
N_SAMPLES = 1000 # 1000 Pos + 1000 Neg = 2000 total

print(f"Formatting Inputs: Loading {N_SAMPLES} images per class...")

image_paths = []
labels = []

# Load file paths
pos_files = random.sample(os.listdir(POSITIVE_DIR), N_SAMPLES)
for f in pos_files:
    image_paths.append(os.path.join(POSITIVE_DIR, f))
    labels.append(1) # Positive Class

neg_files = random.sample(os.listdir(NEGATIVE_DIR), N_SAMPLES)
for f in neg_files:
    image_paths.append(os.path.join(NEGATIVE_DIR, f))
    labels.append(0) # Negative Class

# Function to process images for VGG16
def process_img(path):
    img = image.load_img(path, target_size=IMAGE_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return preprocess_input(x)

# Create Input Array (X) and Output Array (y)
X_data = np.vstack([process_img(p) for p in image_paths])
y_data = np.array(labels)

print(f"Data Loaded. Inputs shape: {X_data.shape}")

# 2. Feature Extraction (Getting the 'Smart' Inputs)
print("Extracting deep features using VGG16...")
vgg_model = VGG16(weights='imagenet', include_top=False, pooling='avg') # Using VGG16 model pre-trained on ImageNet to extract features
features = vgg_model.predict(X_data) # Shape: (2000, 512)

# Split into Train and Test sets
X_train, X_test, y_train, y_test = train_test_split(features, y_data, test_size=0.3, random_state=42)

# 3. Input Correlational Analysis (PCA)
print("\nPerforming PCA for Correlational Analysis...")
pca = PCA().fit(X_train) # PCA calculates the correlation between all 512 features. 

cumulative_variance = np.cumsum(pca.explained_variance_ratio_) # Calculate cumulative variance explained

# Plotting the PCA Analysis
plt.figure(figsize=(10, 6))
plt.plot(cumulative_variance, linewidth=2)
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('Input Correlation Analysis: Cumulative Variance by PCA Components')
plt.grid(True)
# Add a marker on plot at 95% variance
n_95 = np.argmax(cumulative_variance >= 0.95) + 1
plt.axvline(n_95, color='r', linestyle='--', label=f'95% Variance at {n_95} components')
plt.axhline(0.95, color='r', linestyle='--')
plt.legend()
plt.show()

print(f"Analysis Result: 95% of the data's information is contained in the first {n_95} components.")
print(f"This proves high correlation among the 512 input features.")

# 4. Model Training (Logistic Regression) -> notes for me: LR tries to draw a straight line (called a hyperplane) that separates the "Crack" points from the "No Crack" points
print("\nTraining Model (Logistic Regression)...")
# Use the raw 512 features to train a classifier -> "classifier"; how much importance to give to each of those 512 features
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)

# 5. Evaluation
print("\nModel Evaluation:")
y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Crack', 'Crack']))

# Plot Confusion Matrix
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Crack', 'Crack'], yticklabels=['No Crack', 'Crack'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.model_selection import train_test_split

# Goal here is to create clusters of different "styles" of cracks to see if the model struggles with any particular style. A positive image representing their respective cluster will be displayed at the end.

# Here is the code to create the clusters and analyze model performance on each.

# 1. Prepare Data for Error Analysis
# Only care about the Positive/Crack class for this
# Uses y_test and X_test from the previous script

# Find indices where the TRUE label was 'Crack' (1)
crack_indices = [i for i, label in enumerate(y_test) if label == 1]
crack_features = X_test[crack_indices]
crack_true_labels = y_test[crack_indices]

# Get the model's predictions for these specific images
crack_predictions = clf.predict(crack_features)

# 2. Cluster the Cracks into "Styles"
n_clusters = 3 # Will find 3 distinct styles of cracks
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
crack_clusters = kmeans.fit_predict(crack_features)

# 3. Analyze Errors per Cluste
print(f"\nDiagnostic: Analyzing Crack Styles (K={n_clusters})")

for i in range(n_clusters):
    cluster_mask = (crack_clusters == i) # Get indices of cracks in this cluster using a mask
    
    # Calculate accuracy for just this style of crack
    cluster_acc = accuracy_score(crack_true_labels[cluster_mask], crack_predictions[cluster_mask])
    count = np.sum(cluster_mask)
    
    print(f"Crack Style {i+1}: {count} images found.")
    print(f"Model Accuracy on Style {i+1}: {cluster_acc*100:.1f}%")
    
    if cluster_acc < 0.95:
        print(f"PROBLEM DETECTED: Model struggles with Style {i+1}")



# Here is the code which chooses an image to represent each cluster style.

# 1. Get the File Paths for the Test Set
# Re-run the split with the SAME random_state to get the matching file paths
_, paths_test = train_test_split(image_paths, test_size=0.3, random_state=42) # Makes sure 'paths_test' matches 'X_test'

paths_test = np.array(paths_test) # Convert to array for more simple indexing

crack_paths = paths_test[crack_indices] # Filter to get only the paths for the "True Positive" cracks we analyzed

# 2. Find the "Center" Image for Each Cluster
closest_indices, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, crack_features) # Calculate image in the data that is closest to the mathematical center of each cluster

# 3. Plot the Representative Images
plt.figure(figsize=(15, 6))
print("\nVisualizing Cluster Types")

for i, idx in enumerate(closest_indices):
    img_path = crack_paths[idx] # Get the path of the representative image
    img = image.load_img(img_path) # Load and display it

    # Show the images for their respective clusters
    plt.subplot(1, 3, i+1)
    plt.imshow(img)
    plt.title(f"Style {i+1} Representative\n(Cluster Size: {np.sum(crack_clusters == i)})")
    plt.axis('off')

plt.tight_layout()
plt.show()
