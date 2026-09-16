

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

### Appendix-B-based implementation

[`Part3_2.py`](Part3_2.py) is a self-contained PyTorch port of the JAX vision implementation linked in Appendix B. It does not import `torchvision.models.resnet18` or use pretrained weights. The network is a CIFAR-10 ResNet-18: a $3\times3$, stride-1 stem with no max-pooling; four stages of two residual BasicBlocks; channel widths 64, 128, 256 and 512; global average pooling; and a 10-logit classifier. A BasicBlock contains two $3\times3$ convolutions, Batch Normalisation, ReLU, and a projection shortcut when its shape changes.

The input preparation ports the hint exactly: CIFAR-10 normalisation with means $(0.49139968, 0.48215841, 0.44653091)$ and standard deviations $(0.24703223, 0.24348513, 0.26158784)$, random horizontal flip, and a 32-pixel random crop from a 4-pixel reflection-padded image. The standard run uses the Appendix-B values: 35 epochs, batch size 128, SGD with momentum 0.9, weight decay $5\times10^{-4}$, and a linear One-Cycle learning rate of $0.005\rightarrow0.1\rightarrow0.0005$. `--warmup-epochs` is an explicit fixed epoch count (default 15); changing `--epochs` does not rescale it.

For a defensible final result, the script deterministically reserves 5,000 examples from the 50,000-image training set for validation and trains on the remaining 45,000. It evaluates that validation set every five epochs by default, appends metrics every five epochs and at completion, saves resumable state every 20 epochs and at completion, and saves a separate best-validation checkpoint. The official 10,000-image CIFAR-10 test set is evaluated once after the requested training run. Resume checkpoints include model, optimiser, AMP scaler, epoch and learning-rate step state.

Source used: the Appendix B link to [Shakes' jax-vision CIFAR ResNet example](https://github.com/shakes76/jax-vision/blob/main/test_resnet_cifar.py), especially its data pipeline, training constants and linear One-Cycle schedule. The network code in this repository is independently written in PyTorch to satisfy the requirement not to rely on a pre-built model.

Mixed precision is intentionally an execution option rather than a change to the architecture: `--mixed-precision` activates PyTorch AMP on CUDA. CUDA runs also use cuDNN benchmark mode, TF32 where supported, pinned memory, and non-blocking host-to-device copies. These settings make the same implementation suitable for the A100-based Rangpur demonstration.

### Commands for the Rangpur demonstration

Run the following from the repository root after loading the course CUDA/PyTorch environment. The default dataset location is the repository `data` directory; use `--data-dir` when the dataset is elsewhere on the cluster.

```bash
# Appendix-B baseline, with AMP on an A100.
python "Code/Part 3/Part3_2.py" --mixed-precision --num-workers 8

# Required live demonstration and A100 throughput probe: one complete training epoch, then inference on all 10,000 test images.
python "Code/Part 3/Part3_2.py" --mode rangpur-demo --batch-size 512 --learning-rate 0.4 --mixed-precision --num-workers 4

# Formal A100 training run. It records validation results every five epochs and only tests after training ends.
python "Code/Part 3/Part3_2.py" --epochs 100 --batch-size 512 --learning-rate 0.4 --validate-every 5 --mixed-precision --num-workers 4 --output-dir "$PWD/checkpoints/part3_full"

# Continue an interrupted formal run. Keep the same epochs, batch size and learning rate.
python "Code/Part 3/Part3_2.py" --epochs 100 --batch-size 512 --learning-rate 0.4 --validate-every 5 --mixed-precision --num-workers 4 --output-dir "$PWD/checkpoints/part3_full" --resume "$PWD/checkpoints/part3_full/cifar10_resnet18_last.pt"

# Reload the best-validation checkpoint and run only full-test inference.
python "Code/Part 3/Part3_2.py" --mode evaluate --checkpoint "$PWD/checkpoints/part3_full/cifar10_resnet18_best.pt" --mixed-precision --num-workers 4
```

The full run prints training metrics and timing per epoch, then evaluates the official held-out 10,000-image test set once. At startup it appends the script absolute path, SHA-256, Git revision, working directory, device/GPU, PyTorch/CUDA versions and requested parameters to the metrics JSONL; it does not sample `nvidia-smi` utilisation or memory. `rangpur-demo` performs exactly one complete training epoch followed by inference over all 10,000 test images; it records that run separately and must not be used as a final accuracy result. Do not claim the 90% or 94% target before recording the exact output from the formal cluster run used in the demonstration.

### Evidence status and Part 3.1 formal command

The historical files under `Log/` are preserved downloaded Rangpur records. They are useful for context but do not establish the performance of the current source revision. A current Part 3.2 run is attributable only when its `.out`, `.err`, metrics JSONL and checkpoints are retained together; the JSONL startup record identifies the exact source hash.

The notebook contains early one-epoch experiments and is not a final-result artifact. Its displayed LFW 42.24% and CIFAR-10 40.94% values must not be presented as final results. Run the maintained entry point for Part 3.1 and retain its output directory before demonstration:

```bash
python "Code/Part 3/Part3_1.py" --epochs 50 --output-dir "$PWD/checkpoints/part3_1_formal"
```

That command writes the best-validation checkpoint, per-epoch JSONL metrics and a complete final classification report. It does not guarantee an accuracy above the Part 2 baseline; assess the resulting held-out test accuracy before claiming that requirement is met.

## Conclusion

Part 3 introduces the deep-learning transition of the lab. The CNN classifier is the natural extension of Part 2, and the DAWNBench task emphasizes practical training efficiency, GPU use, and modern deep learning engineering.
