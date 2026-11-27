# Face Reconstruction from Embeddings

A 1.48M-parameter CNN that rebuilds a 128x128 face from **158 numbers**: a 128-D [dlib](http://dlib.net/) face embedding plus 30 colour, pose and layout values.

> **Read this first:** the 30 extra values are measured from the original photo, so this is not reconstruction from the embedding alone. The outputs are likenesses, not copies. The final identity scores are optimistic because FaceNet is used both in training and for grading (see [the identity caveat](#the-identity-caveat)).

![First six test faces and their reconstructions](docs/images/1_test_faces.png)

## Contents
- [Try it on your own photo](#try-it-on-your-own-photo)
- [Test results](#test-results)
- [How it works](#how-it-works)
- [What goes into the input](#what-goes-into-the-input)
- [How small can the input be?](#how-small-can-the-input-be)
- [Losses and decoders](#losses-and-decoders)
- [The identity caveat](#the-identity-caveat)
- [Training](#training)
- [Reproduce](#reproduce)
- [Limitations](#limitations)
- [Data and responsible use](#data-and-responsible-use)

## Try it on your own photo

Weights: [TensoritisOrg/Facembed-1.5m](https://huggingface.co/TensoritisOrg/Facembed-1.5m) on Hugging Face. They download automatically on first use.

```bash
git clone https://github.com/kenedii/Face-Reconstruction-from-Embeddings.git
cd Face-Reconstruction-from-Embeddings

# Linux / macOS
bash scripts/setup_inference.sh
.venv-infer/bin/python scripts/reconstruct.py photo.jpg
```

```powershell
# Windows (install CMake and Visual Studio C++ Build Tools first, dlib needs them)
powershell -ExecutionPolicy Bypass -File scripts\setup_inference.ps1
.\.venv-infer\Scripts\python.exe scripts\reconstruct.py photo.jpg
```

| Output in `outputs/` | What it is |
|---|---|
| `photo_compare.png` | Aligned crop next to the reconstruction |
| `photo_recon.png` | Reconstruction only (128x128) |
| `photo.npy` | The 158 numbers |

You can pass several photos or a folder. Passing a saved `.npy` rebuilds the face from the 158 numbers alone. Use `--aligned` for original `img_align_celeba` files, `--weights file.safetensors` for local weights and `--cpu` to skip the GPU.

Other photos are automatically cropped to the CelebA layout first. The test results above were measured on CelebA only, so expect weaker results on other photos. This script has not yet been run end to end with the real face models. InsightFace downloads its `buffalo_l` models on first use; check [its terms](https://github.com/deepinsight/insightface) before any commercial use. Only use photos you have permission to use.

## Test results

19,512 test photos, average of 3 training seeds.

| LPIPS (AlexNet, lower is better) | SSIM | PSNR | FID (5,000 images, lower is better) | FaceNet top-1 / top-5, 999 people* |
|---|---|---|---|---|
| 0.246 | 0.478 | 14.61 dB | 56.4 | 59.1% / 77.1% |

\* FaceNet was also a training loss.

![Test metrics with test photos 7 to 12](docs/images/7_test_summary.png)

![Validation and test scores are close](docs/images/9_validation_vs_test.png)

### Every face in the saved test gallery

These are the first 32 test photos, with nothing removed. Hats, microphones and raised arms are lost, backgrounds and clothing become generic, and harder shots look soft.

![All 32 test gallery faces](docs/images/test_gallery_full.png)

<details>
<summary>Hand-picked successes and failures</summary>

These were chosen by eye from the 32 above to illustrate behaviour. They are not a random sample.

![Hand-picked successes and failures](docs/images/hand_picked_examples.png)
</details>

## How it works

![Architecture diagram](docs/images/architecture.png)

### Input (158 numbers)

| Part | Numbers |
|---|---|
| dlib face embedding | 128 |
| Median Lab colour of skin, hair, iris and background | 12 |
| Skin and hair lightness spread | 2 |
| Global image colour (Lab) | 3 |
| Pose (roll, yaw, pitch estimates) | 3 |
| 5 facial landmarks (x, y) | 10 |

The 30 non-embedding values are computed in [`appearance.py`](face_reconstruction/v3/appearance.py). The joined vector is normalised using training-set statistics.

### Decoder (1,483,587 parameters)

| Layer | Parameters |
|---|---|
| Linear, 158 to 4x4x256 | 651,264 |
| 5 upsample + residual blocks (4 to 128 px; channels 128, 64, 32, 32, 32) | 831,456 |
| 3x3 output convolution + tanh | 867 |

Each block is: nearest 2x upsample, 3x3 conv, GroupNorm, LeakyReLU, then a residual block with two 3x3 convs. The count excludes dlib and everything used only in training.

## What goes into the input

![Appearance values only, embedding only, and both](docs/images/2_what_each_input_does.png)

![Identity comes mostly from the embedding](docs/images/5_what_carries_identity.png)

### Other encoders

Stage 1 compared several frozen encoders. DINOv2 had the best LPIPS but retrieved identity poorly. The selection rule picked the lowest LPIPS among arms whose identity retrieval did not drop by more than one seed standard deviation from the dlib baseline, which led to dlib + appearance (E8).

![Encoder comparison chart](docs/images/encoder_comparison.png)

![Reconstructions from different encoders](docs/images/encoders_faces.png)

The "learned encoder" row (E10) trains its own image encoder, so it sees the full image. It is a reference for what the decoder can do, not an embedding method.

## How small can the input be?

One 64 px run per size. The 158-number input was compressed with PCA. These runs are labelled `D16` to `D512`; **`D256` and `D512` both really use all 158 dimensions**. A first pass of the same sweep on ArcFace is also in `results/stage1/` (`D*_E1`).

![Identity retrieval by input size](docs/images/4_input_size.png)

![Reconstructions by input size](docs/images/input_size_faces.png)

## Losses and decoders

![Effect of training losses](docs/images/3_sharper_with_losses.png)

Stage 2, seed 42, full validation set at 128 px:

| Arm | Change | LPIPS | Sharpness ratio (1.0 = originals) | FaceNet top-1 |
|---|---|---|---|---|
| L0 | Pixel L1 | 0.413 | 0.04 | 9.9% |
| L1 | + perceptual (LPIPS, VGG) | 0.268 | 0.19 | 16.9% |
| L2 | + FaceNet identity loss | 0.272 | 0.25 | 59.2% |
| L3 | + PatchGAN | 0.254 | 1.04 | 59.9% |
| L4 | Projection GAN instead | 0.254 | 0.95 | 59.9% |
| L5 | + feature matching (**selected**) | 0.247 | 0.58 | 59.9% |
| L6 | L4 with wider decoder + attention | 0.248 | 0.85 | 59.9% |
| L7 | L4 with FiLM conditioning | 0.251 | 0.85 | 59.4% |

L1 to L5 build on each other (L4 swaps the GAN type). L6 and L7 are variants of L4 without feature matching. The top two arms, L5 and L6, were re-run with two more seeds and L5 was selected. A higher sharpness ratio is not automatically better: noise raises it too.

![All stage 2 arms](docs/images/loss_ladder_faces.png)

## The identity caveat

![Score jumps when the grader is used in training](docs/images/6_grader_caveat.png)

Adding FaceNet as a training loss (L1 to L2) raised FaceNet top-1 from **16.9% to 59.2%**, while LPIPS did not improve (0.268 to 0.272). In the L2 row above, many faces also show **ghosted, duplicated facial features**. This suggests that much of the gain comes from satisfying FaceNet, not from faces that look more like the person. It does not show how much of the gain is real.

The comparison below shows the final scores are far above chance. It does **not** remove this problem. An independent recogniser is still needed; ArcFace is a candidate because the final model uses it neither as input nor as a loss. This has not been run.

![Test identity retrieval against chance](docs/images/8_test_identity.png)

## Training

| Item | Value |
|---|---|
| Data | CelebA, 196,666 images after processing: 155,585 train / 21,569 val / 19,512 test |
| Split | Identity-grouped by [`manifest.py`](face_reconstruction/manifest.py) |
| Final losses | L1 (1.0) + LPIPS-VGG (1.0) + FaceNet identity (0.5) + GAN (0.5 base, adaptively scaled) + feature matching (5.0) |
| GAN | Spectral-normalised projection PatchGAN, hinge loss, starts after epoch 10 |
| Optimiser | Adam, LR 3e-4, betas (0.5, 0.99), batch 32, BF16, EMA 0.999 |
| Stopping | Up to 50 epochs, patience 3 on validation LPIPS; seeds 42-44 stopped after 23-24 |
| Hardware | One RTX 4070 Ti SUPER |
| Compute | 58 runs, 817 epochs, about 2.07M steps, 91.1 h of logged epoch time |
| Wall time | About 4.6 days, including about 13.4 h of v3 data caching and baselines |

The wall time does not include building the manifest (step 2 below).

![Training curves for the three final seeds](docs/images/training_curves.png)

FaceNet top-1 is already high after the first epoch, while the images are still very soft (low sharpness ratio).

## Reproduce

Tested environment of the original run: Linux, Python 3.12, PyTorch 2.5.1 + CUDA 12.4. You also need room for CelebA plus uncompressed image caches, so check free disk space before starting.

### 1. Install

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt          # dlib builds from source: needs cmake and a C++ compiler
pip install --no-deps facenet-pytorch
```

Pretrained weights (InsightFace, FaceNet, VGG/AlexNet, CLIP, DINOv2, Inception) download on first use.

### 2. Build the identity-split manifest

```bash
bash scripts/prepare_celeba.sh
```

This writes `data/manifests/celeba_full_long_v2_usable.jsonl`. Check that the split sizes match the table above. The original manifest is not included, so this has not been compared file for file.

### 3. Run the study

```bash
MANIFEST=data/manifests/celeba_full_long_v2_usable.jsonl bash scripts/v3/queue_v3.sh
tail -f reports/queue-v3.log   # in another terminal
```

| Stage | What runs |
|---|---|
| 0 | Face detection, image caches, all embeddings, appearance values, baselines |
| 1 | Encoder comparison (3 seeds each), then the input-size sweeps |
| 2 | Loss and decoder arms; top two get 2 more seeds |
| 3 | CelebA data-mix run, 3 final seeds, test evaluation |

The queue is resumable: run the same command again after an interruption. Run selected stages with `STAGES="2 3"`. Stage 3 evaluates the test split, and each access is logged in `reports/v3_test_access.log`.

To train only the final recipe, after stage 0:

```bash
python -m face_reconstruction.v3 train --config configs/v3/stage3/s3_final_s42.yaml --auto-resume
python -m face_reconstruction.v3 evaluate --run runs/v3/stage3/s3_final_s42 --split val
```

`configs/v3/` holds the exact configs of the published runs. The code in this repo regenerates all 61 with identical contents (3 of them, the AdaFace arm, were skipped). `results/` holds their metrics, histories and metadata. Expect small differences between machines; training is not guaranteed to be bit-for-bit repeatable.

### Smoke test

```bash
V3_FAKE_NETS=1 python -m pytest tests/test_v3_smoke.py -q
```

It runs the pipeline on tiny random data with fake frozen networks. It checks code paths, not model quality.

### Changes made for this release

The model, training and evaluation code in `face_reconstruction/v3/` is unchanged. To make the repo standalone, the queue script now runs from the repo root and no longer publishes zips to a private webhook, `face_reconstruction/__main__.py` keeps only the data preparation commands, and `scripts/prepare_celeba.sh` collects the original data steps into one script.

## Repository layout

```
face_reconstruction/        data download, manifest and dlib preparation
face_reconstruction/v3/     caching, models, losses, training, evaluation, sweeps
scripts/                    reconstruct.py + setup, prepare_celeba.sh, v3/queue_v3.sh
configs/v3/                 exact experiment configs
results/                    saved metrics, histories, metadata, stage winners
tests/                      pipeline smoke test, alignment tests
docs/images/                figures
```

Datasets and model weights are not stored here. The weights are on [Hugging Face](https://huggingface.co/TensoritisOrg/Facembed-1.5m).

## Limitations

- Needs 30 values from the target photo, so a stored dlib embedding alone is not enough for this model.
- Final identity scores are not independent. No ArcFace or AdaFace grading has been done.
- dlib and FaceNet are pretrained elsewhere; overlap between their training data and the CelebA test people has not been checked. "Unseen" refers to the decoder's training split.
- Trained and tested on CelebA only. The FFHQ discriminator data mix was not run, the AdaFace arm was skipped, and the 256 px step was not run.
- Many comparisons use a single seed, as marked on the figures.

## Data and responsible use

The code is licensed under [GPL-3.0](LICENSE). That license does not grant rights to CelebA photos shown here or to third-party pretrained models.

Face examples come from [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) (Liu et al., *Deep Learning Face Attributes in the Wild*, ICCV 2015), shown to document this research. The dataset page states it is for non-commercial research only, and that the images are not the property of the lab that publishes it. Check the dataset terms before reusing any image from this repository.

Rebuilding faces from embeddings shows that embeddings can carry information about appearance. Treat face embeddings as sensitive biometric data. Do not use this work to identify, profile or impersonate anyone.
