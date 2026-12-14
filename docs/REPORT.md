# Smart Waste-Sorting Assistant — Project Report

Deep Learning (FMISB21502), Vilnius Tech · ⟨your name⟩ · December 2026
All numbers come from Kaggle run *smart-waste-sorting-pipeline*, **Version 4** (1× Tesla T4, 49 min). Version 2 (an
earlier run with the same code but no external test) is mentioned where it adds evidence.

## 1. Problem

People often hesitate over which bin an item belongs in. Mistakes contaminate recycling streams, and batteries in
household bins are a fire hazard. We built an app that takes a photo of **one waste item** and recommends a bin, or says
it is **unsure**. The classes follow Lithuanian household sorting: `paper`, `plastic`, `metal`, `glass`, `e_waste`
(batteries), `organic` and `general` (residual), plus `reject` ("not a waste item"). Definitions and edge cases are in
the model card: a greasy pizza box and a coated paper cup are general waste, and a battery is e-waste, not metal. The
users are residents and students. The costliest error is sending a battery to a household bin, so the app abstains below
a confidence threshold and always shows special-collection advice for batteries.

## 2. Data

**Training sources.** With the instructor's permission we used public data instead of our own photos: the `original/`
folder of the Garbage Dataset v2 (Kaggle) and Intel scene photos for `reject` (buildings, forest, glacier, mountain and
sea; *street* was excluded to avoid photos of people). Source classes were mapped to our bins (paper + cardboard → paper,
battery → e_waste, biological → organic, trash → general). Clothes and shoes were dropped because textiles are collected
separately in Lithuania. The dataset also ships two resized copies of every photo; these were excluded, otherwise the
same photo could appear in both training and test data.

**Cleaning.** Of 23,069 files we removed 1 tiny image and 11 exact duplicates (MD5); there were no corrupt files and no
cross-class conflicts. Each class was capped at 1,200 images, leaving **7,637 images** (general 452, organic 699,
e_waste 756, metal 930, others 1,200; training imbalance ratio 2.7). The metadata file has one row per image.

**Leak-free split.** The brief requires a split by collector or session, which public data does not have. Instead we
embedded every image with CLIP ViT-B/32 and joined images with cosine similarity above 0.95 into near-duplicate groups
(869 images in multi-image groups, the largest has 51). A stratified **group** split (70/15/15 → 5,467 / 1,133 / 1,037)
keeps each group inside one split. No validation or test image has a training image above the threshold; the median
similarity to the nearest training image is 0.90. The grouping is not bit-for-bit reproducible across GPU runs: Version 2
grouped 852 images and got a 1,110-image test set. The conclusions are the same in both runs.

**Label check.** For 50 random training and validation images, CLIP zero-shot agreed with the given label on 38. The
disagreements were reviewed by hand in `figures/label_check_grid.jpg`; ⟨n⟩ labels were changed.

**External test set.** 486 photos taken by our classmates for this course (shared folder *Lab 5_Waste Dataset*,
attached as a private Kaggle dataset; 4 "uncertain" photos skipped). Their folders map to our classes (general = their
"municipal" folder). **None of these photos was used for training, tuning or choosing the threshold.**

## 3. Models

*Baseline.* A small CNN trained from scratch: four blocks of [3×3 conv, BatchNorm, ReLU] × 2 with max-pooling
(32 → 256 channels), global average pooling, dropout 0.3 and a linear layer. It has 1.18 M parameters and takes 128×128
input. Training: AdamW (lr 2e-3), warm-up + cosine schedule, 30 epochs.

*Transfer learning.* CLIP ViT-B/32 is a light vision-language model pre-trained on 400 M image–text pairs (88 M
parameters with our head). We trained it two ways:
1. **Frozen:** a linear head on the frozen, L2-normalised 512-d features.
2. **Partial fine-tuning:** the last *k* of 12 transformer blocks plus the final norm and projection (backbone lr
   3e-5, head lr 1e-3, AdamW wd 0.05, warm-up + cosine, 8 epochs, mixed precision). The default is *k* = 4.

All runs use per-sample GPU augmentation (random resized crop, ±10° rotation, flip, colour jitter) and keep the epoch
with the best validation macro-F1. Every configuration was run with seeds 0, 1 and 2; the experiment log holds all 30
runs.

## 4. Experiments (validation, mean ± std over 3 seeds)

| Model | Val accuracy | Val macro-F1 |
|---|---|---|
| CLIP zero-shot (text prompts, no training) | 0.771 | 0.724 |
| Small CNN (scratch) | 0.811 ± 0.012 | 0.799 ± 0.011 |
| CLIP frozen + linear head | 0.953 ± 0.001 | 0.950 ± 0.001 |
| CLIP fine-tuned, last 4 blocks (default) | 0.967 ± 0.002 | 0.965 ± 0.002 |

Transfer learning is the decisive step: frozen CLIP features beat the CNN by 15 F1 points, and fine-tuning adds 1.5
more.

**Ablations** (one change at a time from the default, 3 seeds each):

| Ablation | Hypothesis (written before running) | Val macro-F1 (Δ vs 0.965) | Verdict |
|---|---|---|---|
| A. No augmentation | lowers F1 (over-fitting) | 0.958 ± 0.004 (−0.007) | **Supported**: drop is larger than the seed spread |
| A. Strong augmentation | little gain on clean images | 0.964 ± 0.003 (−0.002) | **Supported**: no gain |
| B. Unfreeze 2 blocks | under-adapts | 0.966 ± 0.003 (+0.000) | **Not supported**: 2 blocks are enough |
| B. Unfreeze all 12 | no clear gain, slower | 0.965 ± 0.004 (−0.001) | **Supported**: same F1, about 1.7× training time |
| C. Constant LR | slightly worse than cosine | 0.959 ± 0.003 (−0.006) | **Supported** |

Augmentation and the cosine schedule matter. Fine-tuning depth does not: 2, 4 and 12 blocks are within noise. The
selection rule (highest mean validation macro-F1) picked **unfreeze-2** as the final model. Its lead over unfreeze-4 is
0.0003, a tie, but it is also the cheaper model to train. The deployed checkpoint is the median seed.

## 5. Evaluation

**Test set (used once, 1,037 images).**

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| Small CNN | 0.805 ± 0.008 | 0.806 ± 0.010 |
| CLIP frozen | 0.952 ± 0.002 | 0.951 ± 0.003 |
| CLIP fine-tuned, 4 blocks | 0.965 ± 0.004 | 0.961 ± 0.004 |
| **CLIP fine-tuned, 2 blocks (final)** | **0.966 ± 0.003** | **0.963 ± 0.003** |

The deployed seed reaches accuracy 0.970 and macro-F1 0.966; Version 2 reached 0.976 / 0.975 on its own split.
Per class, the weakest are **general** (F1 0.898, precision 0.877) and **plastic** (0.947), while reject, e_waste and
organic are ≥ 0.98. The most frequent confusions are plastic → general (5), glass → plastic (5) and plastic → glass (3).
Dirty or crumpled plastic looks like residual waste, and clear PET looks like clear glass.

**Stress set.** After the dataset was frozen we built 390 hard images from test photos: dim light, blur, 35–50 %
occlusion, the item pasted small onto a cluttered outdoor scene, rotation, and low resolution with noise.

| Condition | Final acc | CNN acc | Answered at τ | Correct when answering |
|---|---|---|---|---|
| dim light | 0.969 | 0.359 | 88 % | 100 % |
| blur | 0.938 | 0.609 | 83 % | 98 % |
| occlusion | 0.922 | 0.609 | 78 % | 98 % |
| rotation | 0.953 | 0.594 | 77 % | 100 % |
| low resolution + noise | 0.750 | 0.469 | 47 % | 97 % |
| small item in a cluttered scene | **0.614** | 0.043 | 30 % | 76 % |
| **all** (clean test 0.970) | **0.854** | 0.441 | 66 % | 97 % |

Training photos are centred single items on clean backgrounds, so clutter and low resolution hurt most. The CNN
collapses under every shift, while the pre-trained features hold up. The threshold makes the model abstain on hard
photos rather than guess.

**Unsure answer.** The rule picks the threshold with the highest validation accuracy-on-answered while answering at least
90 % of validation photos. **Chosen: τ = 0.95** (validation: 91.1 % answered, 99.4 % correct). On test the app answers
90.4 % of photos with 99.4 % accuracy. The same rule gives τ = 0.70 for the frozen model and τ = 0.40 for the CNN.

**External test: classmates' photos (486, real-world).** This is the most important result of the project.

| Model | Accuracy | Macro-F1 | Answered at its τ | Correct when answering |
|---|---|---|---|---|
| Small CNN | 0.309 ± 0.022 | 0.171 | 95 % | 32 % |
| **CLIP frozen** | **0.596 ± 0.005** | **0.595** | 52 % (int8) | 76 % |
| CLIP fine-tuned (final) | 0.567 ± 0.015 | 0.580 | 44 % (int8) | 78 % |

(PyTorch, 3 seeds; the coverage columns use the deployed int8 ONNX files.) Accuracy falls from 0.97 to **0.57**. Three
reasons, read from `figures/external_examples.jpg` and the confusion matrix:
1. **Different class definitions.** The classmates' *municipal* folder holds socks, slippers and glasses, which we dropped
   as textiles. Their *e-waste* folder holds headphones, cables and lights, while our e_waste is batteries only. Recall:
   general 0.30, e_waste 0.20.
2. **Background shortcut.** Most photos lie on a wooden or laminate floor, and the model reads that texture as
   cardboard: general → paper (50), plastic → paper (27), e_waste → paper (17).
3. **Fine-tuning trades robustness for in-domain accuracy.** The frozen model is *worse* on our test set but *better* on
   real photos (0.60 vs 0.57). Fine-tuning specialised the features to the look of the source dataset.

The threshold still helps: the final model answers only 44 % of these photos, but 78 % of those answers are right.
Classes that match the training definitions do well (organic 0.97, paper 0.83, metal 0.81, glass 0.80).

**Grad-CAM.** We computed Grad-CAM on the patch tokens entering ViT block 12 (Version 1), and in later runs also on
block 10 and on the CNN's last convolution. Read critically, the CLIP maps are unreliable. In Version 2 block 10 looked
more object-centred than block 12 (heat in the central box 0.29 vs 0.17 on 8 images), but in Version 4 it was the
opposite (0.13 vs 0.21). Both are diffuse and often sit on borders or textured background (grass, floor), which matches
the background shortcut found in the external test. The CNN maps are consistently more object-centred (0.41 and 0.30),
yet the CNN is far less accurate, so where a model looks does not explain how well it classifies. For the 10 wrong test
predictions, the heat sat on caps, labels or reflections of transparent items, or on the background when the item was
small.

**Error analysis.** All 31 wrong test predictions (3.0 %) were assigned a cause by rules and then checked by eye:
background shortcut 13, look-alike classes 7, possible label noise 6, other 5. ⟨Adjust after your check.⟩

**Fix tried: class-weighted loss.** `general` had the lowest validation recall, so we retrained the final configuration
with inverse-frequency class weights (3 seeds). Validation macro-F1 moved from 0.966 to 0.964 and stress accuracy from
0.854 to 0.841: no improvement, so it was not adopted. In Version 2 it helped `general` recall a little; together this
says class imbalance is not the main problem. The external test points instead to **data**: matching class definitions
and backgrounds is the fix with real potential.

## 6. Deployment

We exported each model to ONNX (normalisation and softmax inside the graph; max difference to PyTorch 1e-7). The CLIP
models were dynamically quantized to int8 with ONNX Runtime, only MatMul/Gemm layers, so the model also runs in a
browser: ONNX Runtime Web has no `ConvInteger` kernel, and the patch-embedding convolution stays fp32.

| Final model | Size | CPU latency (median of 60, batch 1) | Test acc | Test macro-F1 |
|---|---|---|---|---|
| ONNX fp32 | 335.3 MB | 53.4 ms | 0.9701 | 0.9659 |
| ONNX int8 | **91.3 MB** | **36.1 ms** | 0.9701 | 0.9651 |

Quantization makes the model **3.7× smaller and 1.5× faster** for −0.0008 macro-F1, and it agrees with fp32 on 99.4 % of
test photos: acceptable for an advisory app. Latency was measured on Kaggle's shared 4-vCPU machine and varied between
runs, so it should be re-measured on the demo laptop.

We built two front ends, both running only on the CPU:
- **Gradio app** (`app/app.py`): upload, webcam or clipboard photo, top 3 classes with confidence, bin advice, an
  "I'm not sure" answer below τ, and a model drop-down (final / frozen / CNN).
- **Static website** (`web/`): the same models run in the visitor's browser with ONNX Runtime Web, so photos never
  leave the device. It can be hosted free on GitHub Pages.

A Kaggle demo notebook evaluates every deployed model on the classmates' photos on a CPU.

## 7. Limitations and ethics

The external test shows the main limitation: a model trained on clean public photos reaches 0.97 in-domain but about
0.6 on real photos, mostly because of class-definition mismatch and backgrounds. Next steps:
- fine-tune on part of the classmates' photos, keeping the rest for testing
- add floor and table backgrounds to the augmentation
- add textiles and non-battery electronics, or state those exclusions in the app

The stress set is synthetic, and bin rules vary by municipality. No images of people are intentionally included, no
images are redistributed (metadata stores paths only, and the classmates' photos stay private), and the apps store
nothing. An AI coding assistant helped write code and text; this is logged in `docs/WORKLOG.md`.

## Appendix A — images per class per split

| Class | Train | Val | Test | Total | Classmates' photos |
|---|---|---|---|---|---|
| paper | 883 | 168 | 149 | 1200 | 125 |
| plastic | 844 | 194 | 162 | 1200 | 118 |
| metal | 666 | 132 | 132 | 930 | 53 |
| glass | 875 | 162 | 163 | 1200 | 20 |
| e_waste | 539 | 101 | 116 | 756 | 54 |
| organic | 497 | 111 | 91 | 699 | 30 |
| general | 324 | 66 | 62 | 452 | 86 |
| reject | 839 | 199 | 162 | 1200 | — |
| **total** | **5467** | **1133** | **1037** | **7637** | **486** |
