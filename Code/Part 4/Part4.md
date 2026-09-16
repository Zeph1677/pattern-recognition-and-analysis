# Part 4 — Recognition: compliance report and demonstration guide

## Scope and evidence status

Part 4 is worth 8 marks: 1 mark for the Advanced Git short course and 7 marks for the recognition tasks and engineering quality. The three scripts in this directory implement all three available task levels using the preprocessed OASIS MRI slice dataset. Claims below distinguish retained execution evidence from items that require the student's own external proof or instructor visual judgment.

| Lab requirement | Repository evidence | Verified status |
| --- | --- | --- |
| Git course (1 mark) | This must be evidenced by the student's edX completion record. | External evidence required |
| GitHub project and meaningful commits | Repository has source control and retained execution evidence; the student must be ready to show their GitHub account. | Student demonstration required |
| Task 1: VAE reconstruction and manifold | Job 592041 retained `reconstructions.png`, `latent_manifold.png`, loss history and `vae_oasis_best.pt`. | Execution evidence retained |
| Task 2: categorical UNet, DSC > 0.9 for every label, test inference | Job 592041 retained test predictions and DSC `0.9993 / 0.9648 / 0.9648 / 0.9786`. | Quantitative target met |
| Task 3: realistic OASIS GAN and training evidence | Job 592431 completed 100 epochs and retained fixed-noise samples, loss curve and checkpoints. | Training evidence retained; realism requires visual assessment |
| Engineering quality | Deterministic seed setup, command-line configuration, checkpoints, CSV metrics and image artefacts are included. | Evidence paths documented |

## Verified Rangpur execution evidence

Jobs 592041 and 592431 ran on NVIDIA A100-PCIE-40GB GPUs and their retained stderr files are empty. Job 592041 retains the VAE and UNet artefacts below `Log/p4_job/p4_592041/Temp/`; job 592431 ends after GAN epoch 100 with `Completed` and retains GAN artefacts below `Log/p4_job/p4_592431/Temp/`.

- VAE: `Log/p4_job/p4_592041/Temp/vae/reconstructions.png`, `latent_manifold.png`, `loss_history.csv`, and `vae_oasis_best.pt`.
- UNet: `Log/p4_job/p4_592041/Temp/unet/test_dsc_per_class.csv` and `test_predictions.png`. The CSV records hard full-test DSC values `0.9993`, `0.9648`, `0.9648`, and `0.9786` for classes 0–3 respectively.
- GAN: `Log/p4_job/p4_592431/Temp/gan/samples_epoch_*.png`, `loss_curve.png`, and milestone/resumable checkpoints. These prove training and preserve material for demonstration, but do not establish anatomical realism or diversity without an instructor-visible inspection of samples from multiple epochs.

The Advanced Git short course is separate from the repository. The student must retain and show the edX completion record; no source file or commit can substitute for that evidence.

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
python "Code/Part 4/Part4_L3_GAN.py" --batch-size 32 --epochs 100 --checkpoint-dir Temp/part4_gan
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
