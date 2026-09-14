# Part 2 Report - Eigenfaces and Random Forest Classification

## Objective
This part applies Principal Component Analysis (PCA) to face images and uses the resulting low-dimensional representation, known as eigenfaces, as input to a classifier. The aim is to obtain a compact, data-driven basis for face recognition and to measure how well a classical (non-deep) pipeline performs on the Labeled Faces in the Wild (LFW) dataset.

## Method
The implementation in [Code/Part2.py](Code/Part2.py) uses the Labeled Faces in the Wild dataset from scikit-learn. The workflow is:

1. Load the dataset with `fetch_lfw_people(min_faces_per_person=70, resize=0.4)` and inspect the image shape.
2. Flatten the face images into feature vectors (each image becomes one row).
3. Split the data into training and test sets (75% / 25%), **stratified by label** so that the class proportions are preserved.
4. Center the training data by subtracting the training mean, and apply the **same** mean to the test data.
5. Perform singular value decomposition (SVD) on the centered training matrix.
6. Take the first 150 right-singular vectors as the PCA components.
7. Reshape the components into eigenface images for visual inspection.
8. Project both training and test data into the PCA subspace ("face space").
9. Train a Random Forest classifier on the reduced representation.

The compactness curve is computed from the singular values to estimate how much variance is preserved by the leading components. Note the variance denominator uses the number of **training** samples, because the SVD is computed from the training matrix, not from the full dataset.

### Why SVD and not an explicit eigen-decomposition?
PCA is formally defined by the eigen-decomposition of the data covariance matrix. For a centered data matrix `X` (shape `n_samples x n_features`), the covariance is `C = X^T X / (n - 1)`, which is `n_features x n_features`. Here `n_features = 1850`, so forming and diagonalising `C` is expensive (`O(n_features^3)`) and numerically fragile, because `X^T X` squares the singular values and can lose small ones.

The SVD factorisation `X = U S V^T` avoids both problems:

- the columns of `V` are exactly the eigenvectors of `X^T X` (the principal directions),
- the squared singular values `S^2` are proportional to the eigenvalues of `C`,
- it is numerically stable and works directly on `X` without forming `X^T X`.

Therefore SVD is the standard, preferred way to compute PCA numerically, and it produces the same eigenfaces as an eigen-decomposition would.

## Dataset summary
```
n_samples:  1288
n_features: 1850   (image size 50 x 37, flattened)
n_classes:  7
Training samples: 966
Test samples:     322
```

## Observations
The eigenfaces show the dominant facial variation patterns in the dataset, such as lighting changes, face outline differences, and local texture structure. They are not literal faces, but basis vectors that encode directions of variance. The leading components look like smooth, face-shaped intensity patterns (mainly capturing overall illumination and the main facial shadow gradients), while the later components become progressively finer and more noise-like texture.

The compactness plot rises quickly at first and then flattens out, which indicates that a relatively small number of components captures a large portion of the dataset variance. This is the main reason PCA is useful as a dimensionality reduction method: it lets us represent each face with 150 numbers instead of 1850 pixels while keeping most of the information.

### Classification results
The Random Forest classifier was trained on the 150-dimensional PCA representation. The measured test accuracy is **63.0%** (203 out of 322 correct).

Per-class performance (`classification_report`):
```
                   precision    recall  f1-score   support
     Ariel Sharon       1.00      0.11      0.19        19
     Colin Powell       0.70      0.71      0.71        59
  Donald Rumsfeld       0.67      0.27      0.38        30
    George W Bush       0.59      0.94      0.72       133
Gerhard Schroeder       0.56      0.19      0.28        27
      Hugo Chavez       1.00      0.11      0.20        18
       Tony Blair       0.79      0.53      0.63        36

         accuracy                           0.63       322
        macro avg       0.76      0.41      0.44       322
     weighted avg       0.68      0.63      0.58       322
```

The results are highly unbalanced between classes:

- **George W Bush** is by far the best recognised (f1 = 0.72, recall = 0.94) because it has the most samples (133), so the classifier has seen the most examples of him.
- **Colin Powell** and **Tony Blair** are also reasonable (f1 = 0.71 and 0.63).
- **Ariel Sharon** and **Hugo Chavez** have high precision (1.00) but very low recall (0.11): almost every time the model predicts them it is right, but it misses the vast majority of their true faces, i.e. they are rarely predicted at all.
- This is the classic signature of **class imbalance**: rare classes are under-represented and the model defaults to the majority class. The macro average recall (0.41) is much lower than the weighted average (0.63) for exactly this reason.

## Discussion
The main advantage of this pipeline is that it separates feature extraction from classification. PCA finds a compact basis in an unsupervised way, and the classifier then uses that basis for supervised prediction. This is simpler and cheaper to train than a deep model, but it is also less expressive because the features are not optimized specifically for the classification task.

The limitations observed here are:

1. **Linearity.** Eigenfaces are linear features, so they capture global intensity/illumination directions well but cannot represent the nonlinear, spatially local structure that distinguishes individual faces.
2. **Class imbalance.** The accuracy is dominated by the large classes; small classes are largely ignored by the Random Forest. Techniques such as class weighting, resampling, or a stratified validation set would help.
3. **No task-specific optimisation.** PCA does not know which variations are useful for telling people apart; it only knows which variations are large overall (e.g. lighting), which may not be the most discriminative.

A CNN in Part 3 is expected to outperform this approach because it learns spatially local, hierarchical features directly from the image data and optimises them jointly with the classifier.

## Conclusion
This part demonstrates classical image recognition using PCA and a traditional machine learning classifier. The workflow in [Code/Part2.py](Code/Part2.py) correctly follows the eigenfaces pipeline, using SVD for a stable PCA, and provides both qualitative visualization (eigenfaces, compactness curve) and quantitative classification output (63.0% accuracy). The per-class report shows the pipeline is limited by the linear, unsupervised nature of PCA and by the imbalanced class distribution of the LFW dataset.