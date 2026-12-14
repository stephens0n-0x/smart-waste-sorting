# Model card — Smart Waste-Sorting Assistant

> All numbers: Kaggle run `smart-waste-sorting-pipeline` Version 4 (Tesla T4, 49 min).

## Model details
- **Model:** CLIP ViT-B/32 image encoder (OpenAI, `openai/clip-vit-base-patch32`) with a linear classification head,
  partially fine-tuned (final configuration: last 2 of 12 blocks fine-tuned, 8 epochs, cosine LR; deployed seed 0 = median seed).
- **Baseline for comparison:** small CNN trained from scratch (4 conv blocks, ~1.2 M parameters, 128×128 input).
- **Deployed format:** ONNX, dynamic int8 quantization (ONNX Runtime), input `[B,3,224,224]` RGB in [0,1];
  normalisation and softmax are inside the graph. Size 91.3 MB (fp32: 335.3 MB); median CPU latency 36 ms per image on a 4-vCPU Kaggle CPU. Only MatMul/Gemm layers are quantized, so it also runs in browsers (ONNX Runtime Web).
- **Author:** Sabuhi Aghayev, Deep Learning (FMISB21502), Vilnius Tech, December 2026. Developed with an AI coding
  assistant (see `docs/WORKLOG.md`).

## Intended use
- **For:** residents and students in Lithuania who are unsure which household bin an item belongs in.
- **How:** photo of **one item**, reasonably close and well lit. The app shows the top 3 classes with confidence and
  a bin recommendation; below the confidence threshold (0.95, chosen on validation data) it answers "I'm not sure".
- **Not for:** industrial sorting, hazardous waste decisions, medical waste, legal compliance, photos with many mixed
  items, or any automated action without a human.
- **Cost of a wrong answer:** usually small (one item in the wrong bin, contaminating a recycling stream). The
  costliest error is **e-waste/batteries → household bin** (fire and toxic risk), which is why the app always shows the
  special-collection advice for batteries and abstains when unsure.

## Classes (definitions and edge cases)

| Class | Includes | Edge cases / excluded |
|---|---|---|
| `paper` | paper, newspapers, magazines, cardboard boxes (source: `paper` + `cardboard`) | Greasy pizza box or food-soiled paper → `general`. Coated paper cup → usually `general` (plastic lining). |
| `plastic` | plastic bottles, containers, bags, films | Bottle with a metal cap: classified by the main material. Dirty containers → `general`. |
| `metal` | drink cans, tins, foil, metal lids | Aerosol cans: metal but follow local rules. Batteries are **not** metal → `e_waste`. |
| `glass` | bottles and jars (source: brown/green/white glass) | Window glass, mirrors, ceramics, light bulbs are not container glass. |
| `e_waste` | batteries (source: `battery`) | The dataset only has batteries, so other electronics (phones, cables) are **not covered** - known limitation. |
| `organic` | food waste, peels, rotten fruit/vegetables (source: `biological`) | Food inside packaging → depends on packaging, often `general`. |
| `general` | mixed / residual, non-recyclable trash (source: `trash`) | Ambiguous mixed waste is not automatically `general`; the model may abstain instead. |
| `reject` | photos that are not a waste item: buildings, forests, glaciers, mountains, sea (Intel scenes) | Indoor non-waste objects are not represented - known limitation. |

Dropped source classes: `clothes`, `shoes` (textiles are collected separately in Lithuania).

## Data
- **Sources (public, instructor-approved):** Garbage Dataset v2 by Suman Kunwar (Kaggle `sumn2u/garbage-classification-v2`,
  MIT licence on Kaggle; `original/` folder only) and Intel Image Classification (Kaggle `puneet6060/intel-image-classification`).
- **Collection protocol replacement:** no photos were taken by the team; `metadata.csv` has one row per image with
  source dataset (as *collector*), original label, mapped label, MD5, size, near-duplicate group and split. Device,
  location and lighting are unknown for public data.
- **Cleaning:** corrupt and < 64 px images removed, exact duplicates (MD5) removed, files appearing under two classes
  removed, max 1,200 images per class (random, seed 42). 23,069 files → 7,637 images (paper 1200, plastic 1200, glass 1200, reject 1200, metal 930, e_waste 756, organic 699, general 452).
- **Label check:** on 50 random train/val images, CLIP zero-shot agreed with the dataset label on 38 of 50;
  the 12 disagreements are listed for manual review by the author.
- **Split:** group-aware stratified split 70/15/15. Groups = connected components of CLIP-embedding cosine
  similarity > 0.95 (869 images in multi-image groups); no test image above the threshold to any training image, so near-identical photos never cross splits (the public-data equivalent of "split by
  collector"). Split 5,467 / 1,133 / 1,037. The test split was used once.

## Metrics

**Test set** (1,037 public photos, 3 seeds, mean ± std):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Small CNN (scratch) | 0.805 ± 0.008 | 0.806 ± 0.010 |
| CLIP frozen + linear head | 0.952 ± 0.002 | 0.951 ± 0.003 |
| CLIP fine-tuned, last 2 blocks (final) | 0.966 ± 0.003 | 0.963 ± 0.003 |
| Deployed seed, ONNX int8 | 0.970 | 0.965 |

The weakest classes are general (F1 0.90) and plastic (0.95). With τ = 0.95 the model answers 90.4 % of test photos with
99.4 % accuracy.

**External test: classmates' real photos** (486, never used for training or tuning):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Small CNN | 0.31 | 0.17 |
| CLIP frozen | 0.60 | 0.59 |
| CLIP fine-tuned (final) | 0.57 | 0.58 |

At τ = 0.95 the final int8 model answers 44 % of these photos, and 78 % of those answers are correct.

## Stress-set results
On 390 synthetic hard versions of test photos (dim light, blur, occlusion, cluttered background, rotation, low resolution
+ noise), accuracy is 0.854, against 0.970 on the clean test set (the CNN baseline gets 0.441). The hardest conditions
are a small item in a cluttered scene (0.614) and low resolution + noise (0.750).

## Known failure cases and limits
- **Real-world photos:** accuracy drops to about 0.57–0.60, the most important limitation.
- **Background shortcut:** wooden or laminate floors are read as cardboard, so many items get predicted as paper.
- **Class definitions:** textiles (socks, shoes) were excluded from training and come out as paper or metal; e-waste
  other than batteries (headphones, cables) is not recognised (recall 0.20).
- **Transparent and shiny materials:** plastic ↔ glass ↔ metal confusions.
- **reject** covers outdoor scenes only.
- **Grad-CAM** maps for the CLIP model are diffuse and not stable between runs; use them qualitatively.

## Ethics
No people, faces or personal data are intentionally included; the Intel "street" category was excluded. No images are
redistributed in the repository. Uploaded photos in the app are processed in memory and not stored.
