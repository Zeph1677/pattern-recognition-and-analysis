# Part 4 — Recognition: compliance report and demonstration guide

## Scope and honest completion status

Part 4 is worth 8 marks: 1 mark for the Advanced Git short course and 7 marks for the recognition tasks and engineering quality. The three scripts in this directory implement all three available task levels using the preprocessed OASIS MRI slice dataset. They do **not** prove a result until they have been trained on the Rangpur data and their generated files have been retained. This report deliberately contains no invented DSC, loss, time, or image-quality claims.

| Lab requirement | Repository evidence | Status before training |
| --- | --- | --- |
| Git course (1 mark) | This must be evidenced by the student's edX completion record. | External evidence required |
| GitHub project and meaningful commits | Repository has source control and this document; the student must push it to their own GitHub account and be ready to log in during the demonstration. | Student action required |
| Task 1: VAE reconstruction and manifold | `Part4_L1_VAE.py` saves reconstructions, loss history, best checkpoint and a PCA projection of test posterior means. | Ready to run |
| Task 2: categorical UNet, DSC > 0.9 for every label, test inference | `Part4_L2_UNet.py` creates one-hot masks, emits four logits, computes dataset-level hard DSC after argmax, saves test DSC and prediction images. | Ready to train and verify |
| Task 3: realistic OASIS GAN and training evidence | `Part4_L3_GAN.py` saves fixed-noise samples throughout training, loss history, curve and checkpoints. | Ready to train and assess visually |
| Engineering quality | Deterministic seed setup, command-line configuration, checkpoints, CSV metrics and image artefacts are included. | Ready to review |

## Dataset layout

Pass the directory that directly contains these six folders through `--data-root`. The repository default is `data/keras_png_slices_data`; on Rangpur, provide the corresponding OASIS directory explicitly.

```text
keras_png_slices_data/
  keras_png_slices_train/            keras_png_slices_seg_train/
  keras_png_slices_validate/         keras_png_slices_seg_validate/
  keras_png_slices_test/             keras_png_slices_seg_test/
```

The UNet converts mask values `{0, 85, 170, 255}` to class indices `{0, 1, 2, 3}` and one-hot targets with four channels. Its final `1×1` convolution produces four logits and `softmax` converts them to categorical probabilities. During evaluation, `argmax` produces exactly one predicted class per pixel; DSC is then accumulated over the whole split for each class:

`DSC_c = (2 |P_c ∩ G_c| + ε) / (|P_c| + |G_c| + ε)`.

This is distinct from pixel accuracy and from a soft, per-batch Dice surrogate. The final acceptance condition for Task 2 is **each** of the four test DSC values strictly greater than 0.9, not merely a mean above 0.9.

## Reproducible commands

Run from the repository root. On Rangpur, replace `/home/groups/comp3710/...` with the actual OASIS folder supplied for the lab and choose an epoch count based on validation DSC. Do not report results from `--max-samples` or `--*-limit` smoke tests as final results.

```bash
# Task 1: VAE — produces reconstructions.png and latent_manifold.png
python "Code/Part 4/Part4_L1_VAE.py" --data-root /path/to/keras_png_slices_data --epochs 50 --batch-size 32 --output-dir Temp/part4_vae

# Task 2: main submission — categorical MRI segmentation
python "Code/Part 4/Part4_L2_UNet.py" --data-root /path/to/keras_png_slices_data --epochs 80 --batch-size 16 --mixed-precision --checkpoint Temp/part4_unet/best.pt --output-dir Temp/part4_unet

# Repeatable demonstration: load the saved checkpoint and run test inference only
python "Code/Part 4/Part4_L2_UNet.py" --data-root /path/to/keras_png_slices_data --checkpoint Temp/part4_unet/best.pt --output-dir Temp/part4_unet_demo --inference-only

# Task 3: GAN — inspect both intermediate and final fixed-noise samples
python "Code/Part 4/Part4_L3_GAN.py" --batch-size 32 --epochs 100 --sample-every 5 --checkpoint-dir Temp/part4_gan
```

## Evidence to retain for the demonstration

`Temp/part4_unet/test_dsc_per_class.csv` is the quantitative evidence for Task 2 and `test_predictions.png` is the required qualitative test inference. Read the CSV before the demonstration: if any class is at or below 0.9, state that the target has not been met and continue training or revise the model rather than claiming completion. `training_history.csv` records the validation trajectory used to select the checkpoint.

For Task 1, retain `reconstructions.png`, `latent_manifold.png`, `loss_history.csv`, and `vae_oasis_best.pt`. The manifold is a two-dimensional PCA projection of VAE posterior means for unseen test slices; it satisfies the brief's dimensionality-reduction option without falsely suggesting that a 64-dimensional latent vector itself is two-dimensional.

For Task 3, retain `loss_curve.png`, `samples_epoch_*.png`, `samples.png`, and both model checkpoints. The instructor judges realism, so compare multiple fixed-noise checkpoints for anatomical diversity and reject a run whose outputs repeat essentially the same brain shape (mode collapse).

## Oral explanation checklist

The VAE encoder estimates a Gaussian distribution for each image through `mu` and `logvar`; the reparameterisation trick samples it while keeping gradients available. Reconstruction MSE preserves the input, while KL divergence regularises the posterior toward a standard normal distribution.

UNet reduces spatial resolution to capture contextual features, then restores it in the decoder. Skip connections pass high-resolution encoder features to the decoder, which preserves anatomical boundaries. Cross-entropy rewards the correct categorical class; Dice loss directly encourages overlap and is helpful for imbalanced masks. The reported DSC is based on hard test predictions, while the differentiable soft Dice is used only in the training loss.

GAN training alternates two objectives: the discriminator distinguishes real training slices from generated slices, and the generator attempts to make the discriminator predict “real.” A decrease in either BCE loss alone is not proof of quality; the saved image sequence and diversity of generated anatomy are necessary evidence.

## Sources and attribution

The implementation uses PyTorch, NumPy, Pillow, Matplotlib and scikit-learn. Cite any external tutorial, paper, code fragment or AI assistance actually used in the final GitHub README/report, including the original UNet and VAE papers where appropriate. The student must be able to explain every layer and result during the live demonstration.
