# Part 4 — OASIS MRI Recognition and Generation

## Evidence boundary

This document is organised by the three Part 4 tasks. It reports only what is supported by the current source files and the retained final-run archive. The final full submission job was **593034** on an NVIDIA A100-PCIE-40GB GPU. Slurm recorded `COMPLETED` with exit code `0:0` after 01:03:41; its retained log is `Log/p4_job/p4_593034/p4_593034_final.out`.

`Part4.ipynb` mirrors this evidence boundary in its Markdown cells. Its instructional code cells are not formal-run outputs and must not replace the archived job-593034 results below.

The archive contains final UNet and GAN outputs under `Log/p4_job/p4_593034/result/`. It does **not** contain VAE outputs. This is material: the current `Part4_L1_VAE.py` file defines `main()` but ends without an `if __name__ == "__main__": main()` entry point. Direct execution therefore returns without training, which explains the empty final `vae/` directory and the absence of VAE epochs or a VAE test loss in the job log. Task 1 must not be presented as a completed final experiment until that entry point is restored and the VAE is run again.

The common dataset is OASIS 2D MRI slices. Images and segmentation masks are organised into train, validation, and test folders. The UNet maps mask values `{0, 85, 170, 255}` to categorical labels `{0, 1, 2, 3}`.

---

## Task 1 — Variational Autoencoder (VAE)

### Goal

Task 1 learns a compact latent representation of 2D OASIS MRI slices and reconstructs slices from that representation. The intended evidence is a reconstruction panel, a latent-space visualisation, a loss history, and a saved best VAE checkpoint.

### Implementation

`Part4_L1_VAE.py` defines a convolutional VAE with an encoder that produces latent mean and log-variance vectors, a reparameterisation step, and a decoder that reconstructs a single-channel MRI slice. Training combines reconstruction loss with the KL-divergence regularisation term. The command-line interface supports mixed precision, Slurm worker counts, an explicit output directory, and an optional `--max-samples` diagnostic cap. Its default is now `None`, so a normal invocation does not silently restrict the dataset to 512 slices.

The intended final artifacts are:

```text
vae/
  vae_oasis_best.pt
  loss_history.csv
  reconstructions.png
  latent_manifold.png
```

### Final-result placeholder — populate after the VAE-only rerun

Job 593034 created `Temp/part4_final_593034/vae/`, but it contains no VAE artifacts. The job log also has no VAE epoch, validation-loss, or test-loss entries. This is not evidence of successful VAE training. Keep the VAE test loss, best-checkpoint path, reconstruction panel, and latent-manifold entry blank until the repaired VAE-only run produces them.

### Required recovery before demonstration

Restore the module entry point at the end of `Part4_L1_VAE.py`:

```python
if __name__ == "__main__":
    main()
```

Then run Task 1 again with a distinct output directory and retain the four artifacts above. Until that run exists, describe Task 1 as implemented but awaiting final execution evidence; do not claim a final VAE reconstruction quality or test loss.

---

## Task 2 — Categorical UNet Segmentation

### Goal

Task 2 assigns one of four categorical labels to every pixel in a 2D MRI slice. The assessed quantitative requirement is a whole-test-set, hard `argmax` Dice similarity coefficient (DSC) strictly greater than 0.9 for each foreground class: classes 1, 2, and 3. Background class 0 is retained in the CSV for transparency, but it is not the staff hard threshold.

### Implementation

`Part4_L2_UNet.py` builds a four-class UNet. Each dataset item supplies the grayscale slice, a four-channel one-hot target, and the integer class map. The final `1 x 1` convolution emits raw logits.

The training objective deliberately keeps its two inputs in the correct form:

- `categorical_cross_entropy(logits, target_one_hot)` applies PyTorch cross-entropy to raw logits and `target_one_hot.argmax(dim=1)`.
- `multiclass_dice_loss(probabilities, target_one_hot)` uses `softmax(logits, dim=1)` probabilities against the one-hot target.

At evaluation time, the model uses `argmax` once per pixel. For a class `c`, the DSC is accumulated across the complete test split rather than averaged from batch-level soft Dice values:

`DSC_c = (2 |P_c intersection G_c| + epsilon) / (|P_c| + |G_c| + epsilon)`.

### Final results from job 593034

The final CSV is `Log/p4_job/p4_593034/result/unet/test_dsc_per_class.csv`.

| Class | Hard full-test DSC | Requirement | Status |
| --- | ---: | --- | --- |
| 0 (background) | 0.9993054 | Recorded only | Recorded |
| 1 | 0.9648618 | > 0.9 | Met |
| 2 | 0.9644246 | > 0.9 | Met |
| 3 | 0.9780881 | > 0.9 | Met |

The foreground mean is 0.9691. It is a concise summary only; compliance follows from the three individual foreground values above. The same run retained `best.pt`, `training_history.csv`, and `test_predictions.png` in `Log/p4_job/p4_593034/result/unet/`.

### Demonstration evidence

Open `test_predictions.png` beside the DSC CSV. Explain that the image gives a qualitative comparison of the input MRI, ground-truth segmentation, and `argmax` prediction, while the CSV gives the quantitative full-test result. Do not replace the per-class values with only the mean DSC.

---

## Task 3 — 2D GAN MRI Slice Generation

### Goal

Task 3 generates **2D** MRI slices from random latent vectors. It is not a 3D volume generator. The purpose of the fixed-noise samples is to show how the output of the same latent inputs changes during training.

### Implementation

`Part4_L3_GAN.py` trains a generator and discriminator on 2D grayscale slices. It fixes a noise batch at the start of training and writes `samples_epoch_XXX.png` after every epoch. This makes a time-ordered visual comparison possible.

The checkpoint implementation is deliberately storage-aware:

- `checkpoint_latest.pt` is overwritten each epoch and preserves the generator, discriminator, both optimisers, fixed noise, loss history, and random-number-generator state needed for resumption.
- A milestone checkpoint is retained every five epochs through `--checkpoint-every 5`.
- `generator.pt`, `discriminator.pt`, `loss_history.csv`, `loss_curve.png`, and `samples.png` are saved at the end.

This avoids the earlier failure mode in which a new full-size checkpoint was kept at every epoch until the home filesystem filled.

### Final results from job 593034

The GAN completed 100 epochs. The retained files are under `Log/p4_job/p4_593034/result/gan/` and include:

```text
checkpoint_latest.pt
checkpoint_epoch_005.pt ... checkpoint_epoch_100.pt
generator.pt
discriminator.pt
loss_history.csv
loss_curve.png
samples_epoch_001.png ... samples_epoch_100.png
samples.png
```

The recorded generator/discriminator losses were 5.5306 / 0.6084 at epoch 1 and 6.0474 / 0.0537 at epoch 100. In later epochs the discriminator loss is often low while generator loss is higher. This is a useful warning to inspect the samples for reduced diversity or discriminator dominance; it is **not**, by itself, proof of mode collapse or proof that generated slices are anatomically realistic.

### Demonstration evidence

Show the same fixed-noise grid from several separated epochs, for example 20, 40, 60, 80, and 100. Then show `loss_curve.png` and one milestone checkpoint such as `checkpoint_epoch_080.pt`. The sample images are the evidence for whether outputs resemble brain MRI slices; loss values establish training history and should not be used as a substitute for visual judgment.

---

## Final report and demonstration guide

### Suggested order

1. Identify job 593034 and show its `COMPLETED|0:0` Slurm status and final log.
2. Present Task 2 first: open the DSC CSV, state the three foreground values, then show `test_predictions.png`.
3. Present Task 3: compare the selected fixed-noise epochs, then show the loss curve and checkpoint sequence.
4. State Task 1 accurately: the VAE architecture and output design are implemented, but the final VAE run produced no artifacts because the module entry point is missing. Explain the one-line repair and the need for a separate VAE rerun.

### Statements supported by the retained evidence

- Job 593034 completed successfully on an A100 GPU.
- The corrected UNet met the class-1, class-2, and class-3 hard DSC target on the complete test set.
- The 2D GAN completed 100 epochs and preserved final weights, resumable checkpoints, fixed-noise samples, and loss artifacts.
- The final VAE artifact directory is empty, so no final VAE reconstruction or manifold claim is supported by job 593034.

### Statements that require care

- Do not state that a mean DSC alone satisfies Task 2; retain the three foreground class values.
- Do not infer GAN realism, anatomical plausibility, diversity, or mode collapse from loss values alone. Use inspected sample images and describe what is visible.
- Do not state that final VAE training completed until a run produces `reconstructions.png`, `latent_manifold.png`, `loss_history.csv`, and `vae_oasis_best.pt`.
- The Advanced Git course completion and GitHub account evidence remain separate student-provided evidence; repository files cannot replace them.
