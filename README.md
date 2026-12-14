# ♻️ Smart Waste-Sorting Assistant

Deep Learning (FMISB21502) final project, Vilnius Tech · Sabuhi Aghayev, group DIPfu-24/2. A web app that takes a photo of a waste item and recommends
the right bin (7 classes + "not a waste item"), says when it is **unsure**, and runs on a laptop CPU with an
int8-quantized ONNX model.

| | |
|---|---|
| Task | image classification: `paper, plastic, metal, glass, e_waste, organic, general` + `reject` |
| Data | public datasets (permission from the instructor): Garbage Dataset v2 (Kaggle `sumn2u/garbage-classification-v2`) + Intel scene images for `reject` |
| Models | small CNN from scratch (baseline) vs. CLIP ViT-B/32 transfer learning (frozen, then partial fine-tuning) |
| Product | Gradio app, top-3 predictions + confidence + "unsure" answer, ONNX int8 model |

**Headline.** Test set (public photos, 3 seeds): small CNN macro-F1 0.806 → CLIP frozen 0.951 → **CLIP fine-tuned
0.963**. With the "unsure" threshold (0.95) the app answers 90 % of test photos with 99.4 % accuracy. On **486 real
photos from classmates** accuracy drops to 0.57 (frozen CLIP: 0.60), because of different class definitions and a
floor-texture shortcut; see the report. The int8 ONNX model is 91 MB and 1.5× faster than fp32, for −0.001 macro-F1.

Report: [`docs/REPORT.pdf`](docs/REPORT.pdf) ([markdown](docs/REPORT.md)) · Contribution log: [`CONTRIBUTION_LOG.md`](CONTRIBUTION_LOG.md) · Model card: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) ·
Work log: [`docs/WORKLOG.md`](docs/WORKLOG.md) · Experiment log: [`outputs/experiments.csv`](outputs/experiments.csv) ·
All tables: `python tools/results_to_markdown.py outputs` → `docs/RESULTS.md` ·
Kaggle notebook: `sabuhi0x/smart-waste-sorting-pipeline` (Version 4)

## Repository layout

```
waste_sorting_pipeline.ipynb   the whole pipeline (data -> models -> evaluation -> ONNX), "Run All" on Kaggle
waste_pipeline.py              the same pipeline as a plain script (notebook is generated from it)
app/app.py                     Gradio app (ONNX Runtime, CPU, model dropdown)
web/                           static website, in-browser inference (GitHub Pages)
demo_for_teacher.ipynb         CPU demo notebook: every deployed model on the classmates' photos
tools/evaluate_folder.py       evaluate the ONNX models on any folder of photos
models/                        waste_clip_int8.onnx + deploy_config.json (classes, threshold, preprocessing)
outputs/                       metadata.csv, split_counts.csv, experiments.csv, all result tables, figures/
tools/results_to_markdown.py   builds docs/RESULTS.md from outputs/
docs/                          model card, report, results, work log
CONTRIBUTION_LOG.md            who did what (incl. AI assistant disclosure)
```

## 1. Install

Python 3.10–3.12.

```bash
git clone <this-repo-url> && cd smart-waste-sorting
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # app + evaluation tools only (CPU)
pip install pillow-heif                                  # optional: iPhone .heic photos
```

## 2. Run the app (no GPU needed)

The quantized models (`waste_clip_int8.onnx` 91 MB, `waste_clip_frozen_int8.onnx` 91 MB, `waste_cnn_fp32.onnx` 4.5 MB) are in `models/` (if it is missing, download `waste_clip_int8.onnx` from the GitHub
release and put it in `models/`).

```bash
python app/app.py          # open http://127.0.0.1:7860
```

### Website (runs the models in the visitor's browser)

`web/` is a static site: ONNX Runtime Web runs the int8 models client-side, so there is no server and photos never
leave the device. It reads `models/deploy_config.json` and the `.onnx` files.

- **Locally:** `python -m http.server 8000` in the repo root, then open http://localhost:8000/web/
- **Online (free):** push the repo including `models/` (each `.onnx` is < 100 MB), then GitHub → Settings → Pages →
  *Deploy from a branch* → `main` / `(root)`. The site is at `https://<user>.github.io/<repo>/web/`.
- Copy `outputs/external_results.json` to `models/` to show the classmates'-photos accuracy on the page.

### Test the deployed models on any photo folder (CPU)

```bash
python tools/evaluate_folder.py "path/to/Lab 5_Waste Dataset"     # all models in models/deploy_config.json
```
The app has a **Model** dropdown: CLIP fine-tuned (int8, final), CLIP frozen (int8) and the small CNN.

### Live demo notebook (Kaggle, CPU only)
`demo_for_teacher.ipynb` loads the ONNX models from the pipeline's output and evaluates them on the classmates'
photos: a results table per model, per-class recall, confusion matrix, a random gallery and an optional Gradio link.
Inputs: notebook output of `smart-waste-sorting-pipeline` + dataset `sabuhi0x/lab5-waste-shared-sabuhi` (private).

## 3. Reproduce training and evaluation

**On Kaggle (what we used, ~1 h on one T4):**
1. Import `waste_sorting_pipeline.ipynb` (File → Import Notebook).
2. Settings: Accelerator *GPU T4*, Internet *On*.
3. Add inputs `sumn2u/garbage-classification-v2`, `puneet6060/intel-image-classification` and (optional, private)
   the classmates' photos `sabuhi0x/lab5-waste-shared-sabuhi` for the external test.
4. *Save Version → Save & Run All*. Download `results_bundle.zip` from the Output tab.

**Locally with a CUDA GPU:**
```bash
pip install -r requirements-train.txt
kaggle datasets download -d sumn2u/garbage-classification-v2 -p data/garbage --unzip
kaggle datasets download -d puneet6060/intel-image-classification -p data/intel --unzip
WASTE_INPUT=data WASTE_WORK=. python waste_pipeline.py          # writes ./outputs
python tools/results_to_markdown.py outputs --out docs/RESULTS.md
cp outputs/waste_clip_int8.onnx outputs/deploy_config.json models/
```

**Fixed seeds:** global seed 42 (sampling, split, stress set seed 7), model seeds 0, 1, 2. GPU kernels are not fully
deterministic, so re-runs agree to within the reported spread, not bit-for-bit.

**Smoke test without GPU or downloads** (random weights, fake data - checks that the code runs end to end):
```bash
python tests/make_fake_data.py /tmp/fake
SMOKE=1 WASTE_INPUT=/tmp/fake WASTE_WORK=/tmp/smoke python waste_pipeline.py
```

## 4. Method in one paragraph

Images from the public dataset are mapped to 7 bin classes, cleaned (corrupt, tiny, exact duplicates, cross-class
conflicts), capped at 1,200 per class, and embedded with CLIP. Images whose CLIP embeddings are almost identical
(cosine > 0.95) form near-duplicate groups, and a **group-aware stratified split** (70/15/15) keeps every group inside
one split - this replaces the "split by collector" rule, which public data cannot follow. A small CNN (baseline) and
CLIP ViT-B/32 (frozen → partially fine-tuned) are trained with 3 seeds each; three ablations (augmentation,
fine-tuning depth, LR schedule) change one thing at a time. All choices use validation data; the test set is used
once. The final model is exported to ONNX, dynamically quantized to int8 and served by Gradio with a confidence
threshold chosen on validation data.

## 5. Ethics and privacy

No photos are committed to this repository - `metadata.csv` only stores paths into the public datasets. The `reject`
class skips the Intel "street" category to avoid photos of people. The app does not store uploaded photos.

## 6. AI assistant disclosure

Code, documents and the experiment plan were developed with the help of an AI coding assistant (Claude, Anthropic).
What it did and what I checked is recorded in [`docs/WORKLOG.md`](docs/WORKLOG.md) and
[`CONTRIBUTION_LOG.md`](CONTRIBUTION_LOG.md). I ran all experiments, reviewed the outputs and am responsible for the
content.
