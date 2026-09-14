# Part 2 of 4 - Eigenfaces
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# 1. Load the LFW (Labeled Faces in the Wild) dataset
# ============================================================================
# Download the data, if not already on disk, and load it as numpy arrays
lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4)  # type: ignore

# Introspect the images arrays to find the shapes (for plotting)
n_samples, h, w = lfw_people.images.shape # type: ignore

# For machine learning we use the 2D data directly (as relative pixel
# positions info is ignored by this model)
X = lfw_people.data # type: ignore
n_features = X.shape[1]

# The label to predict is the id of the person
y = lfw_people.target # type: ignore
target_names = lfw_people.target_names # type: ignore
n_classes = target_names.shape[0]

print("Total dataset size:")
print("n_samples: %d" % n_samples)
print("n_features: %d" % n_features)
print("n_classes: %d" % n_classes)

# ============================================================================
# 2. Split into training and test sets
# ============================================================================
# It is important in machine learning to split the data accordingly into
# training and testing sets to avoid contamination of the model.
# We stratify by label because LFW is class-imbalanced; stratification keeps
# the per-class proportions the same in the train and test sets.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,
                                                    random_state=42,
                                                    stratify=y)

print("Training samples: %d" % X_train.shape[0])
print("Test samples: %d" % X_test.shape[0])

# ============================================================================
# 3. Compute PCA (Eigenfaces) via eigen-decomposition
# ============================================================================
n_components = 150

# Center the data by removing the mean of the training set
mean = np.mean(X_train, axis=0)
X_train_centered = X_train - mean
X_test_centered = X_test - mean

# Eigen-decomposition (SVD) of the centered training data
U, S, V = np.linalg.svd(X_train_centered, full_matrices=False)
components = V[:n_components]
eigenfaces = components.reshape((n_components, h, w))

# Project the training and test data into the PCA subspace ("face space")
X_transformed = np.dot(X_train_centered, components.T)
print(X_transformed.shape)

X_test_transformed = np.dot(X_test_centered, components.T)
print(X_test_transformed.shape)

# ============================================================================
# 4. Plot the resulting eigenvectors of the face PCA model (the eigenfaces)
# ============================================================================
def plot_gallery(images, titles, h, w, n_row=3, n_col=4):
    """Helper function to plot a gallery of portraits"""
    plt.figure(figsize=(1.8 * n_col, 2.4 * n_row))
    plt.subplots_adjust(bottom=0, left=.01, right=.99, top=.90, hspace=.35)
    for i in range(n_row * n_col):
        plt.subplot(n_row, n_col, i + 1)
        plt.imshow(images[i].reshape((h, w)), cmap=plt.cm.gray) # type: ignore
        plt.title(titles[i], size=12)
        plt.xticks(())
        plt.yticks(())

eigenface_titles = ["eigenface %d" % i for i in range(eigenfaces.shape[0])]
plot_gallery(eigenfaces, eigenface_titles, h, w)
plt.show()

# ============================================================================
# 5. Evaluate dimensionality reduction via a compactness plot
#    (cumulative explained variance ratio)
# ============================================================================
# The SVD was computed from the training matrix, so the number of training
# samples (not the full n_samples) is the correct denominator for the variance.
n_train = X_train.shape[0]
explained_variance = (S ** 2) / (n_train - 1)
total_var = explained_variance.sum()
explained_variance_ratio = explained_variance / total_var
ratio_cumsum = np.cumsum(explained_variance_ratio)
print(ratio_cumsum.shape)

eigenvalueCount = np.arange(n_components)
plt.plot(eigenvalueCount, ratio_cumsum[:n_components])
plt.title('Compactness')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance Ratio')
plt.grid(True)
plt.show()

# ============================================================================
# 6. Random Forest classifier on the reduced PCA feature space
# ============================================================================
from sklearn.ensemble import RandomForestClassifier

# Build random forest
estimator = RandomForestClassifier(n_estimators=150, max_depth=15,
                                   max_features=150)
estimator.fit(X_transformed, y_train)  # expects X as [n_samples, n_features]
predictions = estimator.predict(X_test_transformed)

correct = predictions == y_test
total_test = len(X_test_transformed)

# print("Gnd Truth:", y_test)
print("Total Testing", total_test)
print("Predictions", predictions)
print("Which Correct:", correct)
print("Total Correct:", np.sum(correct))
print("Accuracy:", np.sum(correct) / total_test)
print(classification_report(y_test, predictions, target_names=target_names))