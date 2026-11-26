

# Part 3 Report - CNN Classifiers

## Objective

This part moves from classical feature extraction to end-to-end deep learning. The goal is to build a CNN classifier for the same face dataset used in Part 2, and then describe a high-performance CIFAR-10 classifier for the DAWNBench challenge.

## Part 3.1 - CNN Classifier for LFW

Part 3.1 implements a PyTorch CNN for the same Labeled Faces in the Wild (LFW) subset used in Part 2. The loader uses `fetch_lfw_people(min_faces_per_person=70, resize=0.4)`, retaining seven identities with sufficient samples. Each grayscale image is already represented in the $[0,1]$ range by the dataset loader. The script adds a singleton channel dimension, converting the image array from $(N,H,W)$ to the four-dimensional CNN layout $(N,1,H,W)$.

The data are stratified twice using `random_state=42`: 25% is isolated as the held-out test set, then 20% of the remaining training partition is reserved for validation. The validation set is used to select the best model state; the test set is evaluated only once after that selected state has been restored. This separation prevents test data from influencing training choices.

### Implemented network and optimisation design

The implementation follows the required two convolutional layers, each with $32$ filters and a $3\times3$ kernel. Batch normalisation is included after each convolution to stabilise intermediate activation distributions, while max-pooling reduces the spatial resolution. Dropout is applied after the convolutional feature extractor and in the dense classifier to limit overfitting on this relatively small face dataset.

| Stage | Layers and settings | Purpose |
|---|---|---|
| Input | grayscale tensor $(N,1,H,W)$ | preserves the two-dimensional arrangement of facial pixels |
| Block 1 | `Conv2d(1, 32, 3, padding=1)` → BatchNorm → ReLU → $2\times2$ max-pooling | learns local edges and simple facial textures without reducing resolution before pooling |
| Block 2 | `Conv2d(32, 32, 3, padding=1)` → BatchNorm → ReLU → $2\times2$ max-pooling | combines local features into higher-level facial patterns |
| Regularisation | dropout $p=0.25$ | reduces co-adaptation in convolutional features |
| Classifier | Flatten → Linear($32\lfloor H/4\rfloor\lfloor W/4\rfloor$, 128) → ReLU → dropout $p=0.5$ → Linear(128, 7) | maps learned features to one logit for each identity |
| Optimisation | Adam, learning rate $10^{-3}$, weight decay $10^{-4}$; `ReduceLROnPlateau` | minimises sparse cross-entropy and reduces the learning rate when validation accuracy stalls |

The seven LFW identities are not equally represented: in the fixed training split, the largest class is George W Bush. A model trained with ordinary cross-entropy can therefore improve apparent training accuracy by predicting this majority identity disproportionately often. `build_criterion` computes inverse-frequency class weights from *training labels only* and supplies them to `CrossEntropyLoss`. The weights are normalised to mean one, so they alter the relative contribution of each class without arbitrarily rescaling the average loss. This is appropriate for improving recognition of underrepresented identities; the final reported metric remains ordinary overall held-out test accuracy.

### Code framework and important functions

| Component | Role in the program | Key output or effect |
|---|---|---|
| `set_seed` | Seeds NumPy and PyTorch, limits CPU threading, and seeds CUDA when available. | Makes the data split and most training randomness repeatable for a given environment. |
| `configure_torch_runtime` | Enables CUDA performance settings, including TF32 where supported. | Improves GPU throughput without changing the network definition. |
| `LFWCNN` | Defines the feature extractor and dense classifier described above. Its `forward` method sends a batch through both stages. | A batch of seven-class logits, suitable for `CrossEntropyLoss`. |
| `build_lfw_dataloaders` | Downloads/loads LFW, performs both stratified splits, inserts the channel dimension, and constructs training, validation, and test `DataLoader` objects. | Three non-overlapping loaders, identity names, and the original image shape. |
| `build_criterion` | Counts training examples per identity and constructs normalised inverse-frequency weighted cross-entropy. | A loss function that gives minority identities greater training influence. |
| `train_one_epoch` | Enables training mode, executes forward pass, loss, backpropagation, and Adam update for every training batch. | Mean training loss and batch-aggregated training accuracy. |
| `evaluate` | Runs the model in evaluation mode under `torch.no_grad()` and performs no parameter updates. | Validation or test loss and accuracy without gradient storage. |
| `append_metrics` | Appends one JSON object per line and creates the destination directory if needed. | Durable per-epoch and final-test evidence in JSONL format. |
| `run_lfw_cnn` | Coordinates loading, model construction, optimisation, validation, best-state checkpointing, final test inference, report generation, and metric logging. | Best checkpoint, JSONL metrics, text classification report, and console summary. |
| `parse_args` and `main` | Define the command-line interface, derive default output paths, choose CPU/GPU, and apply Windows worker safety handling. | A reproducible command-line entry point. |

### Training, model selection, and saved evidence

For every epoch, `train_one_epoch` updates parameters using Adam and `evaluate` measures validation loss and accuracy. `ReduceLROnPlateau` observes validation accuracy, not test accuracy. Whenever validation accuracy exceeds the previous best value, the script copies the model state to CPU memory and saves `lfw_cnn_best.pt`. After all epochs, that best-validation state is reloaded before the single held-out test evaluation. The final output includes per-class precision, recall, F1-score, support, and overall accuracy through `classification_report`.

The default configuration is 50 epochs, batch size 128, learning rate $10^{-3}$, and zero data-loader workers on Windows. A standard run creates three traceable artifacts in the chosen output directory:

- `lfw_cnn_best.pt`: checkpoint selected by validation accuracy, including model parameters, selected epoch, input shape, and class count.
- `lfw_cnn_metrics.jsonl`: one training/validation record per epoch plus a `final_test` record.
- `lfw_cnn_classification_report.txt`: the final held-out test classification report.

Run the following command from the repository root. It preserves the evidence required to explain the training process during the demonstration:

```bash
python "Code/Part 3/Part3_1.py" --epochs 50 --output-dir "$PWD/checkpoints/part3_1_formal"
```

On the local CUDA run used while improving this implementation, the fixed split produced 88.20% held-out test accuracy and 88.66% best validation accuracy. These values are configuration- and environment-specific; a final submission should report the values in the generated JSONL and classification report from the exact run being demonstrated.

### Interpretation

Compared with the PCA + Random Forest approach in Part 2, this CNN preserves spatial adjacency instead of treating each face as an unordered vector. The convolutional blocks can learn local edge, eye, nose, and texture patterns, then the dense classifier combines those features to identify a person. The validation-selected checkpoint and class-balanced loss make the reported result more informative than a model that merely favours the most frequent identity. The model is not pretrained: all learnable parameters are fitted from the LFW training partition in this script.

## Part 3.2 - DAWNBench CIFAR-10 Model

The task requires a fast CIFAR-10 ResNet-18 classifier with more than 90% accuracy; live Rangpur demonstration of one training epoch and inference; and, for the higher mark, approximately 94% accuracy with a training time around or below 360 seconds. The implementation and evidence below address these requirements separately: the full job establishes model performance, while the one-epoch job establishes live cluster operability.

### Self-built architecture and training design

[`Part3_2.py`](Part3_2.py) is an independently written PyTorch implementation. It does not import `torchvision.models.resnet18` and does not use pretrained weights. `ResNet18CIFAR` uses a $3\times3$, stride-1 CIFAR-10 stem without ImageNet max-pooling; four residual stages with two `BasicBlock` objects each; channel widths 64, 128, 256 and 512; adaptive global-average pooling; and a 10-logit linear classifier. Each `BasicBlock` contains two $3\times3$ convolutions, Batch Normalisation and ReLU. A learned $1\times1$ projection shortcut is used only when the tensor shape changes.

Training augmentation is random horizontal flip followed by a 32-pixel crop from a four-pixel reflection-padded image. All images are converted to tensors and normalised with the CIFAR-10 mean $(0.49139968, 0.48215841, 0.44653091)$ and standard deviation $(0.24703223, 0.24348513, 0.26158784)$. A fixed seed creates a deterministic 45,000 / 5,000 / 10,000 train / validation / official-test split. Validation selects the checkpoint; the official 10,000-image test set is evaluated only after that checkpoint is restored.

The formal A100 run used 80 epochs, batch size 1024, maximum learning rate 0.8, SGD momentum 0.9, weight decay $5\times10^{-4}$ and a fixed 15-epoch linear warm-up. The linear One-Cycle schedule moves from $0.04$ to $0.8$ then to $0.004$. CUDA AMP, TF32, cuDNN benchmarking, channels-last memory layout and `torch.compile` improve execution throughput without changing the model architecture.

Source inspiration was the Appendix B link to [Shakes' jax-vision CIFAR ResNet example](https://github.com/shakes76/jax-vision/blob/main/test_resnet_cifar.py), specifically its CIFAR augmentation, optimiser constants and linear One-Cycle schedule. The source code and model definition in this repository are original PyTorch code.

### Code framework and important functions

| Component or function | Role | Demonstration-relevant outcome |
|---|---|---|
| `set_seed` and `make_train_validation_indices` | Seed PyTorch/NumPy/CUDA and deterministically permute the 50,000 CIFAR-10 training examples. | Keeps the 45,000 / 5,000 split reproducible and prevents test-set selection. |
| `BasicBlock` | Implements the two-convolution residual unit and optional projection shortcut. | Shows that the ResNet-18 architecture is explicitly constructed rather than loaded as a pre-built model. |
| `ResNet18CIFAR` | Builds the CIFAR stem, four residual stages, global pooling and 10-class classifier. | Produces one 10-class logit vector per input image. |
| `build_loaders` | Creates augmented training data, unaugmented validation/test data, and three non-overlapping loaders. Training workers use the requested value; validation and test use zero workers to avoid extra worker forks on memory-constrained allocated nodes. | Supplies stable data loading for both full training and the live demo. |
| `appendix_one_cycle` and `warmup_steps_for_training` | Calculate the per-update learning rate with an explicit fixed 15-epoch warm-up. | Implements the stated $0.04\rightarrow0.8\rightarrow0.004$ formal schedule. |
| `configure_cuda`, `configure_model_for_device` and `move_batch` | Enable TF32/cuDNN options, optional AMP-compatible channels-last and compilation, and non-blocking GPU transfers. | Provides the A100 throughput settings without altering the network topology. |
| `train_epoch` | Runs forward pass, cross-entropy loss, AMP scaling, backpropagation, SGD update and running training metrics. | Produces one epoch of train loss and accuracy. |
| `evaluate` | Uses inference mode and never updates parameters. | Measures validation accuracy for model selection or held-out test accuracy after selection. |
| `save_model_selection_checkpoint`, `save_training_state`, `load_model_weights` | Separates the lightweight validation-selected checkpoint from resumable optimizer/scaler state and reloads selected weights. | Preserves `best.pt`, `last.pt` and `final.pt` evidence. |
| `collect_run_provenance` and `append_metrics` | Record source SHA-256, runtime, GPU, requested configuration and epoch/final metrics in JSONL. | Connects the reported result to a precise source revision and runtime. |
| `run_training`, `run_evaluation`, `parse_args` and `main` | Coordinate training, one-epoch demo, checkpoint inference and command-line arguments. | Provide reproducible full-training and live-demo entry points. |

### Verified Rangpur A100 evidence

The formal Slurm job is [Job 593040 output](../../Log/p3_job/p3_593040_fast.out). It ran on an NVIDIA A100-PCIE-40GB using the source SHA-256 `fc1ff61cd578d462c7a225a6d597dccd104cab00dbff818d32e047e4104d38d4`. The job completed successfully (`ExitCode 0:0`) and recorded the following final values:

| Item | Verified value |
|---|---:|
| Training / validation / held-out test examples | 45,000 / 5,000 / 10,000 |
| Epochs / batch size / maximum learning rate | 80 / 1024 / 0.8 |
| Best validation checkpoint epoch and accuracy | 80 / 94.50% |
| Held-out test loss | 0.2039 |
| Held-out test accuracy | **94.37%** |
| Training-loop time | **321.7 s** |
| Full-test inference time | 2.2 s |

Thus the full job exceeds the 90% requirement, exceeds 94% held-out test accuracy, and is below the approximately 360-second target. The final test number is valid only for this exact configuration and logged source revision.

The separate [Job 593038 demo output](../../Log/p3_job/p3_demo_593038.out) completed one A100 training epoch and full-test inference with `ExitCode 0:0`. It writes its temporary `best.pt`, `last.pt` and metrics to `Temp/p3_demo_593038/`, so it does not overwrite the formal checkpoints in `checkpoints/`. Its 51.13% test accuracy is expected for a freshly initialised one-epoch model and is evidence of live execution only, not the formal accuracy result.

### Reproduction and live demonstration

Submit the formal 80-epoch Slurm script from the Rangpur project directory when a fresh full run is needed. Preserve its `.out`, `.err`, metrics JSONL and three checkpoints together. For checkpoint-only inference, use the formal validation-selected checkpoint:

```bash
python -u Part3/Part3_2.py \
  --mode evaluate \
  --checkpoint "$PWD/checkpoints/cifar10_resnet18_best.pt" \
  --batch-size 1024 \
  --mixed-precision \
  --channels-last \
  --compile-model \
  --num-workers 8 \
  --data-dir "$PWD/data"
```

For the required live demonstration, submit `Part3/run_demo_part3.slurm`. It invokes `--mode rangpur-demo`, executes exactly one training epoch plus full-test inference, and directs all demo artifacts to `$PWD/Temp/p3_demo_$SLURM_JOB_ID`. The 1-epoch result must be labelled as a smoke demonstration rather than a replacement for the formal 80-epoch measurement.

### Evidence status and Part 3.1 formal command

The stored full-job log, zero-length error log, metrics JSONL and `best.pt`/`last.pt`/`final.pt` together form the Part 3.2 evidence package. The full-job provenance record identifies the exact source hash and CUDA runtime. Historical results from a different source hash or configuration are retained only as context and are not substituted for Job 593040.

The notebook contains early one-epoch experiments and is not a final-result artifact. Its displayed LFW 42.24% and CIFAR-10 40.94% values must not be presented as final results. Run the maintained entry point for Part 3.1 and retain its output directory before demonstration:

```bash
python "Code/Part 3/Part3_1.py" --epochs 50 --output-dir "$PWD/checkpoints/part3_1_formal"
```

That command writes the best-validation checkpoint, per-epoch JSONL metrics and a complete final classification report. It does not guarantee an accuracy above the Part 2 baseline; assess the resulting held-out test accuracy before claiming that requirement is met.

## Conclusion

Part 3 introduces the deep-learning transition of the lab. The CNN classifier is the natural extension of Part 2, and the DAWNBench task emphasizes practical training efficiency, GPU use, and modern deep learning engineering.
