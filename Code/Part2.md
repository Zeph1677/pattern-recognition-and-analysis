# Part 2 Report - Eigenfaces and Random Forest Classification

## Objective
This part applies Principal Component Analysis (PCA) to face images and uses the resulting low-dimensional representation, known as eigenfaces, as input to a classifier.

## Method
The implementation in [Code/Part2.py](Code/Part2.py) uses the Labeled Faces in the Wild dataset from scikit-learn. The workflow is:

1. Load the dataset and inspect the image shape.
2. Flatten the face images into feature vectors.
3. Split the data into training and test sets.
4. Center the training data by subtracting the training mean.
5. Perform singular value decomposition on the centered training matrix.
6. Take the first 150 right-singular vectors as PCA components.
7. Reshape the components into eigenface images for visual inspection.
8. Project both training and test data into the PCA subspace.
9. Train a Random Forest classifier on the reduced representation.

The compactness curve is computed from the singular values to estimate how much variance is preserved by the leading components.

## Observations
The eigenfaces show the dominant facial variation patterns in the dataset, such as lighting changes, face outline differences, and local texture structure. They are not literal faces, but basis vectors that encode directions of variance.

The compactness plot should increase quickly at first and then level off, which indicates that a relatively small number of components captures a meaningful portion of the dataset variance. This is the main reason PCA is useful as a dimensionality reduction method.

The Random Forest classifier operates on the PCA-transformed feature space instead of the raw pixels. This reduces dimensionality and usually makes classification easier than working directly with the full flattened image vectors.

## Discussion
The main advantage of this pipeline is that it separates feature extraction from classification. PCA finds a compact basis in an unsupervised way, and the classifier then uses that basis for supervised prediction. This is simpler than a deep model, but it is also less expressive because the features are not optimized specifically for the classification task.

The expected limitation is that eigenfaces are linear features, so they cannot capture all the nonlinear structure in face images. A CNN in Part 3 is expected to outperform this approach because it can learn spatially local, hierarchical features directly from the image data.

## Conclusion
This part demonstrates classical image recognition using PCA and a traditional machine learning classifier. The workflow in [Code/Part2.py](Code/Part2.py) correctly follows the eigenfaces pipeline and provides both qualitative visualization and quantitative classification output.