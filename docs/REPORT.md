# Smart Waste-Sorting Assistant

**Deep Learning (FMISB21502) final project report** · Vilnius Tech, Faculty of Fundamental Sciences, December 2026  
**Author:** Sabuhi Aghayev, group DIPfu-24/2 (solo project)  
**Repository:** <https://github.com/stephens0n-0x/smart-waste-sorting>

All numbers come from the Kaggle run *smart-waste-sorting-pipeline*, Version 4 (one Tesla T4 GPU, 49 min).

## 1. Problem

The app takes a photo of **one waste item** and recommends a Lithuanian household bin, or says **"I'm not sure"**. There are eight classes: `paper`, `plastic`, `metal`, `glass`, `e_waste` (batteries), `organic` and `general` (residual), plus `reject` ("not a waste item"). The model card lists the edge cases. For example, a greasy pizza box goes to general, and a battery is e-waste, not metal. The users are residents and students. The costliest error is a battery in a household bin (fire risk), so the app abstains below a confidence threshold and always shows special-collection advice for batteries.

## 2. Data

**Sources.** With the instructor's permission I used public data instead of collecting photos myself:
- the `original/` folder of Garbage Dataset v2 (Kaggle);
- Intel scene photos for `reject`, without the *street* class, to avoid photos of people.

Source classes were mapped to bins (paper + cardboard → paper, battery → e_waste, biological → organic, trash → general). Clothes and shoes were dropped because textiles are collected separately in Lithuania. The dataset also ships two resized copies of every photo. I excluded them so that the same photo cannot appear in both training and test data.

**Cleaning.** Of 23,069 files, 1 tiny image and 11 exact duplicates were removed. Each class was capped at 1,200 images, leaving **7,637 images** with a training imbalance ratio of 2.7 (Appendix).

**Leak-free split.** Public data has no collector or session to split by. Instead, every image was embedded with CLIP ViT-B/32, and images with cosine similarity above 0.95 were joined into near-duplicate groups (869 images in multi-image groups). A stratified **group** split (70/15/15 → 5,467 / 1,133 / 1,037) keeps each group inside one split. No validation or test image has a training image above the threshold.

**Label check.** On 50 random training and validation images, CLIP zero-shot agreed with the dataset label on 38. The 12 disagreements are listed for manual review.

**External test.** 486 real photos taken by classmates for this course: a private Kaggle dataset that is not redistributed. They were **never used for training, tuning or choosing the threshold**.

## 3. Models

- **Baseline: small CNN, trained from scratch.**
  - Four blocks of [3×3 conv, BatchNorm, ReLU] × 2 with max-pooling (32 → 256 channels), global average pooling, dropout and a linear layer.
  - 1.18 M parameters, 128×128 input.
  - AdamW, warm-up + cosine schedule, 30 epochs.
- **Transfer learning: CLIP ViT-B/32**, a light vision-language model pre-trained on 400 M image–text pairs.
  - **Frozen:** a linear head on the frozen 512-d features.
  - **Partially fine-tuned:** the last *k* of 12 transformer blocks plus the head (backbone lr 3e-5, head lr 1e-3, 8 epochs, mixed precision).

All runs use GPU augmentation (random resized crop, ±10° rotation, flip, colour jitter) and keep the epoch with the best validation macro-F1. Every configuration was run with **3 seeds**, 30 logged runs in total.

## 4. Experiments (validation, mean ± std over 3 seeds)

| Model | Val accuracy | Val macro-F1 |
|---|---|---|
| CLIP zero-shot (text prompts, no training) | 0.771 | 0.724 |
| Small CNN (scratch) | 0.811 ± 0.012 | 0.799 ± 0.011 |
| CLIP frozen + linear head | 0.953 ± 0.001 | 0.950 ± 0.001 |
| CLIP fine-tuned, last 4 blocks | 0.967 ± 0.002 | 0.965 ± 0.002 |

Transfer learning is the decisive step. Frozen CLIP features beat the CNN by 15 F1 points, and fine-tuning adds 1.5 more.

**Ablations.** Each changes one thing from the default, with 3 seeds; the hypotheses were written before running.

| Ablation | Hypothesis | Val macro-F1 (Δ) | Verdict |
|---|---|---|---|
| No augmentation | over-fits, lower F1 | 0.958 (−0.007) | supported |
| Strong augmentation | little gain on clean images | 0.964 (−0.002) | supported |
| Unfreeze 2 blocks | under-adapts | 0.966 (+0.000) | not supported |
| Unfreeze all 12 | no gain, slower | 0.965 (−0.001) | supported (1.7× time) |
| Constant learning rate | worse than cosine | 0.959 (−0.006) | supported |

Augmentation and the cosine schedule matter; fine-tuning depth does not, since 2, 4 and 12 blocks are within noise. The selection rule (best mean validation macro-F1) picked **unfreeze-2**, which is also the cheapest model to train. The deployed checkpoint is the median seed.

## 5. Evaluation

**Test set** (used once, 1,037 images):

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| Small CNN | 0.805 ± 0.008 | 0.806 ± 0.010 |
| CLIP frozen | 0.952 ± 0.002 | 0.951 ± 0.003 |
| **CLIP fine-tuned, 2 blocks (final)** | **0.966 ± 0.003** | **0.963 ± 0.003** |

The weakest classes are **general** (F1 0.898) and **plastic** (0.947). The most frequent confusions are plastic → general, glass → plastic and plastic → glass: dirty plastic looks like residual waste, and clear PET looks like glass. Of the 31 wrong test predictions (3.0 %), simple rules assigned 13 to a background shortcut, 7 to look-alike classes, 6 to possible label noise and 5 to other causes.

**Stress set.** After the data was frozen, 390 hard images were made from test photos. τ is the "unsure" threshold.

| Condition | Final | CNN | Answered at τ | Correct when answered |
|---|---|---|---|---|
| dim light | 0.969 | 0.359 | 88 % | 100 % |
| blur | 0.938 | 0.609 | 83 % | 98 % |
| occlusion 35–50 % | 0.922 | 0.609 | 78 % | 98 % |
| low resolution + noise | 0.750 | 0.469 | 47 % | 97 % |
| small item in a cluttered scene | 0.614 | 0.043 | 30 % | 76 % |
| **all** (clean test: 0.970) | **0.854** | 0.441 | 66 % | 97 % |

The CNN collapses under every shift; the pre-trained features hold up. On hard photos the threshold makes the model abstain instead of guessing.

**"Unsure" answer.** The rule takes the highest validation accuracy among answered photos while still answering at least 90 % of them. It gave **τ = 0.95**. On the test set the app answers 90.4 % of photos, with 99.4 % accuracy on those.

**External test: classmates' real photos (486).** This is the most important result.

| Model | Accuracy | Answered at τ | Correct when answered |
|---|---|---|---|
| Small CNN | 0.309 ± 0.022 | 95 % | 32 % |
| **CLIP frozen** | **0.596 ± 0.005** | 52 % | 76 % |
| CLIP fine-tuned (final) | 0.567 ± 0.015 | 44 % | 78 % |

Accuracy falls from 0.97 to 0.57, for three reasons:
1. **Different class definitions.** The classmates' "municipal" folder holds socks and slippers, which were dropped as textiles. Their e-waste holds headphones and cables, while ours is batteries only.
2. **Background shortcut.** Most photos lie on a wooden floor, which the model reads as cardboard (general → paper 50 times).
3. **Fine-tuning trades robustness for in-domain accuracy.** The frozen model is better on real photos.

Classes that match the training definitions still do well (organic 0.97, paper 0.83, metal 0.81).

**Grad-CAM, read critically.** On CLIP, the maps are diffuse and often sit on borders or textured background, which matches the background shortcut. Which block looks more object-centred flips between runs. The CNN maps are more object-centred (heat in the centre 0.41 vs 0.13–0.21), yet the CNN is far less accurate. So where a model "looks" does not explain how well it classifies.

**A fix that did not help.** Retraining with class-weighted loss for the weak `general` class moved validation macro-F1 from 0.966 to 0.964 and stress accuracy from 0.854 to 0.841, so it was not adopted. The external test points to **data** (matching class definitions and backgrounds) as the fix with real potential.

## 6. Deployment

Each model was exported to ONNX, with normalisation and softmax inside the graph (maximum difference to PyTorch 1e-7). It was then dynamically quantized to int8 with ONNX Runtime. Only MatMul/Gemm layers are quantized, so the model also runs in a browser.

| Final model | Size | CPU latency (median, batch 1) | Test acc | Test macro-F1 |
|---|---|---|---|---|
| ONNX fp32 | 335.3 MB | 53 ms | 0.9701 | 0.9659 |
| **ONNX int8** | **91.3 MB** | **36 ms** | 0.9701 | 0.9651 |

Quantization makes the model **3.7× smaller and 1.5× faster** for −0.001 macro-F1. It agrees with fp32 on 99.4 % of test photos.

There are two front ends, both CPU-only:
- a **Gradio web app** (`app/app.py`): upload, webcam or paste; top 3 classes with confidence; bin advice; "I'm not sure" below τ; and a model selector;
- a **static website** (`web/`): the same model runs in the visitor's browser with ONNX Runtime Web, so photos never leave the device.

`demo_for_teacher.ipynb` re-runs the deployed models on a Kaggle CPU.

## 7. Limitations, ethics and next steps

A model trained on clean public photos reaches 0.97 in-domain but about 0.6 on real photos. Next steps:
- fine-tune on part of the classmates' photos and test on the rest;
- add floor and table backgrounds to augmentation;
- cover textiles and non-battery electronics.

The stress set is synthetic, and bin rules vary by municipality. No images are redistributed (the classmates' photos stay private), and the apps store nothing. An AI coding assistant (Claude, Anthropic) helped write code and text. This is logged in `docs/WORKLOG.md` and `CONTRIBUTION_LOG.md`.

## Appendix: images per class and split

| | paper | plastic | metal | glass | e_waste | organic | general | reject | total |
|---|---|---|---|---|---|---|---|---|---|
| train | 883 | 844 | 666 | 875 | 539 | 497 | 324 | 839 | 5,467 |
| val | 168 | 194 | 132 | 162 | 101 | 111 | 66 | 199 | 1,133 |
| test | 149 | 162 | 132 | 163 | 116 | 91 | 62 | 162 | 1,037 |
| classmates | 125 | 118 | 53 | 20 | 54 | 30 | 86 | — | 486 |
