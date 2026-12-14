# Work log and AI-assistant use

This log records how the project was built, including everything the AI coding assistant (Claude, Anthropic) did,
so the work is transparent for grading.

## Context
- Solo project (instructor's requirement is 3–4 students; I worked alone).
- The instructor allowed public datasets instead of self-collected photos for this submission.
- Compute: Kaggle notebook, 1× NVIDIA T4 GPU.

## Timeline

| When (2026) | What | Who |
|---|---|---|
| 3 Dec, 23:00 | Read the project brief and the shared-folder email; summarised all requirements | me + AI |
| 3 Dec, 23:10 | Chose datasets: Garbage Dataset v2 (10 classes) + Intel scenes for `reject`; mapped to 7 Lithuanian bin classes; dropped clothes/shoes | me + AI |
| 3 Dec, 23:15 | Decided to use CLIP ViT-B/32 as a light vision-language model: zero-shot reference, near-duplicate detection, label second opinion, transfer backbone | me + AI |
| 3 Dec, 23:15–00:30 | Wrote the full pipeline (`waste_pipeline.py` → notebook), tested end to end offline on fake data with a random-weight CLIP (smoke test). Bugs found and fixed: stress-set variable scope, missing config for the class-weight fix run, near-duplicate grouping failing on degenerate embeddings | AI, reviewed by me |
| 3 Dec | Wrote the Gradio app and tested it with the smoke-test ONNX model; wrote README, model card, report draft, results generator | AI, reviewed by me |
| 3 Dec, 23:45 | Checked the Kaggle dataset page: Garbage v2 ships every photo 3× (`original/`, `standardized_256/`, `standardized_384/`). Pipeline changed to read `original/` only, otherwise the same photo could appear in train and test | AI |
| 3 Dec, 23:50 | Created Kaggle notebook `smart-waste-sorting-pipeline`, attached both datasets, GPU T4, Internet on; **Version 1** Save & Run All | AI (in my browser, with my permission) |
| 4 Dec, 00:34 | Version 1 finished in 43 min. Test macro-F1: CNN 0.769 ± 0.015, CLIP frozen 0.953 ± 0.001, CLIP fine-tuned 0.974 ± 0.003 | — |
| 4 Dec, 00:40 | Reviewed Grad-CAM figures: maps from the last ViT block sat on image borders/background for almost all images (even correct ones), so the "background shortcut" error rule was not trustworthy | AI |
| 4 Dec, 00:50 | Side experiment (notebook `clip-cam-method-check`, CPU): 5 heat-map methods on 8 images with pretrained CLIP. Grad-CAM on tokens entering block 10 followed the object most often → chosen. Also added CNN Grad-CAM for comparison and a finer threshold grid (top threshold 0.95 was at the edge of the grid) | AI |
| 4 Dec, 01:00 | **Version 2** Save & Run All (later superseded by Version 4, see below) | AI |
| 4 Dec, 02:00 | Version 2 finished (41 min). Training/test numbers identical to Version 1 (same seeds) → reproducible. Block-10 Grad-CAM centre share 0.29 vs 0.17 for block 12 (CNN 0.41). Threshold 0.95 confirmed with the finer grid. int8 latency differed between runs (43.6 ms in v1, 75.4 ms in v2) → shared-CPU noise, to re-measure on my laptop | — |
| 4 Dec, 02:10 | Read all figures (Grad-CAM, method comparison) and wrote report, model card, README with the Version 2 numbers; built the presentation | AI |
| 4 Dec, 01:40 | Classmates' photos (shared course folder, 490 files) uploaded by me as a private Kaggle dataset; OneDrive had turned ':' into '&#x3a;' in one folder name, which Kaggle rejects, so I renamed it to "7. Municipal waste" | me |
| 4 Dec, 01:50 | Added to the pipeline: external test on the classmates' photos for every model, ONNX export of all three models with their own thresholds, model drop-down in the app, CPU demo notebook, `tools/evaluate_folder.py`. Redesigned the slides in a research-talk style | AI |
| 4 Dec, 02:20 | Built the static website (`web/`, ONNX Runtime Web). A headless-browser test showed the int8 CLIP models fail in the browser (no `ConvInteger` kernel), so quantization was limited to MatMul/Gemm layers | AI |
| 4 Dec, 02:30 | **Version 4** (final run): 49 min. Version 3 (same but browser-incompatible int8) was cancelled. The CLIP near-duplicate grouping changed slightly between runs (869 vs 852 grouped images), so the split and the numbers differ a little from Version 2; all reported numbers are from Version 4 | AI |
| 4 Dec, 03:50 | Key finding: on the classmates' photos accuracy drops to 0.57 (frozen CLIP 0.60). Causes read from the error gallery: class-definition mismatch (textiles, non-battery electronics) and a wooden-floor → paper shortcut. Grad-CAM block-10 vs block-12 comparison was not stable between runs, reported as such | AI |
| 14 Dec | Published the repository on GitHub (stephens0n-0x/smart-waste-sorting); classmates' photos excluded | AI (in my browser, with my permission) |
| 14 Dec | Report shortened to 4 pages and exported to PDF; contribution log filled in; presentation exported to .odp | AI |

## Design decisions (and why)
1. **Group-aware split instead of split by collector.** Public data has no collector/session, so CLIP near-duplicate
   groups play that role; a leakage check (max similarity of val/test images to train) is reported.
2. **Test set used once.** All model, ablation and threshold choices use validation macro-F1. The deployed seed is
   the *median* seed, not the best one.
3. **Ablations on the fine-tuned CLIP model**, one change at a time, 3 seeds each: augmentation (none / default /
   strong), fine-tuning depth (2 / 4 / 12 blocks), LR schedule (cosine / constant). Hypotheses written before running.
4. **Synthetic stress set** from test images (dim, blur, occlusion, clutter, rotation, low-res+noise) because no own
   photos were taken; the notebook also evaluates own hard photos automatically if a `stress` dataset is attached.
5. **Threshold rule:** highest validation accuracy-on-answered while answering ≥ 90 % of validation photos.
6. **Fix tried after error analysis:** class-weighted loss, judged on validation and stress data only.
7. **Deployment:** ONNX with normalisation + softmax inside the graph so the app needs only NumPy/Pillow/ONNX Runtime;
   dynamic int8 quantization.

## What I verified myself
- [ ] ran the app from a fresh clone following the README
- [ ] looked at the wrong test predictions and the automatic cause labels
- [ ] checked the 50-image label grid
- [ ] recorded the backup demo video
