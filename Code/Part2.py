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
