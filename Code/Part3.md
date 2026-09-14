

# Part 3 Report - CNN Classifiers

## Objective

This part moves from classical feature extraction to end-to-end deep learning. The goal is to build a CNN classifier for the same face dataset used in Part 2, and then describe a high-performance CIFAR-10 classifier for the DAWNBench challenge.

## Part 3.1 - CNN Classifier for LFW

The assignment asks for a CNN with two $3 \times 3$ convolution layers, each using 32 filters, followed by dense layers for classification. The expected training setup is:

- Input images are normalized and reshaped into 4D tensors.
- A channel dimension is added because convolution layers expect image tensors rather than flattened vectors.
- The model uses the Adam optimizer.
- The loss function is sparse categorical cross-entropy, or categorical cross-entropy if labels are one-hot encoded.

### Recommended Architecture

A minimal architecture consistent with the specification is:

1. Input layer for grayscale face images.
2. Conv2D with 32 filters, kernel size $3 \times 3$, ReLU.
3. Conv2D with 32 filters, kernel size $3 \times 3$, ReLU.
4. Max pooling.
5. Flatten.
6. Dense hidden layer.
7. Dense softmax output layer.

### Discussion

Compared with PCA + Random Forest, the CNN should perform better because it preserves spatial structure and learns task-specific features. PCA treats the image as a flat vector, while CNNs exploit local edge and texture information. This usually gives a stronger classifier on visual data.

## Part 3.2 - DAWNBench CIFAR-10 Model

The second task is a fast CIFAR-10 classifier based on ResNet-18. The requirements in the lab are:

- More than 90% accuracy.
- Single-epoch training and inference must run on the cluster during demonstration.
- Mixed precision should be used if the goal is around 94% accuracy in very short training time.

### Recommended Training Strategy

To meet the target, the model should include:

- ResNet-18-style residual blocks.
- Standard CIFAR-10 preprocessing and augmentation.
- Learning-rate scheduling.
- Mixed-precision training on supported hardware.

### Expected Outcome

The purpose of this task is not just accuracy, but a balance between speed and quality. A well-configured ResNet-18 should train much faster than a large custom model while still reaching strong accuracy on CIFAR-10.

## Status in This Repository

The repository currently contains scripts for Part 1 and Part 2 only. Part 3 is documented here as the required design and implementation target, but no standalone training script is present yet in the current workspace.

## Conclusion

Part 3 introduces the deep-learning transition of the lab. The CNN classifier is the natural extension of Part 2, and the DAWNBench task emphasizes practical training efficiency, GPU use, and modern deep learning engineering.
