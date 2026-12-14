# %% [markdown]
# # Smart Waste-Sorting Assistant — live demo (CPU only)
#
# This notebook shows how the **deployed ONNX models** behave on photos they have never seen: the photos our
# classmates collected for this course (shared folder *Lab 5_Waste Dataset*). No GPU and no training: it only loads
# the exported models, exactly like the web app does.
#
# **Inputs to attach (right panel → Add Input):**
# 1. Notebook output of `smart-waste-sorting-pipeline` (it holds `outputs/deploy_config.json` and the `.onnx` models)
# 2. Dataset `lab5-waste-shared-sabuhi` (the classmates' photos, private)
#
# Settings: Accelerator **None (CPU)**. Internet **On** only if you want the live Gradio app at the end.

# %%
import os, sys, re, json, time, subprocess
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

for mod, pip_name in [('onnxruntime', 'onnxruntime'), ('pillow_heif', 'pillow-heif')]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pip_name], check=False)
import onnxruntime as ort
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except Exception:
    pass
try:
    display
except NameError:
    display = print

INPUT = Path(os.environ.get('WASTE_INPUT', '/kaggle/input'))
cfg_path = next(INPUT.rglob('deploy_config.json'))
MDIR = cfg_path.parent
CFG = json.load(open(cfg_path))
CLASSES = CFG['classes']
print('models folder:', MDIR)
print('CPU:', os.cpu_count(), 'cores | onnxruntime', ort.__version__)

# %% [markdown]
# ## 1. The three deployed models

# %%
SPECS = [m for m in CFG.get('models', []) if (MDIR / m['file']).exists()]
SESS = {m['name']: ort.InferenceSession(str(MDIR / m['file']), providers=['CPUExecutionProvider']) for m in SPECS}
display(pd.DataFrame([dict(model=m['name'], file=m['file'], size_MB=round((MDIR / m['file']).stat().st_size / 2**20, 1),
                           input=f"{m['input_size']}×{m['input_size']}", unsure_threshold=m['threshold']) for m in SPECS]))

def preprocess(img, size, S=256):
    """Same as the app: short side → 256, centre crop 256, resize to the model input, [0,1] NCHW."""
    img = ImageOps.exif_transpose(img).convert('RGB')
    w, h = img.size; r = S / min(w, h)
    img = img.resize((max(S, round(w * r)), max(S, round(h * r))), Image.BILINEAR)
    w, h = img.size; l, t = (w - S) // 2, (h - S) // 2
    img = img.crop((l, t, l + S, t + S)).resize((size, size), Image.BILINEAR)
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]

# %% [markdown]
# ## 2. Load the classmates' photos
# Folders `1. Paper` … `7. Municipal waste` map to our classes; `8. Uncertain_review` is skipped.

# %%
KEYS = [('paper', 'paper'), ('plastic', 'plastic'), ('metal', 'metal'), ('glass', 'glass'), ('electronic', 'e_waste'),
        ('e-waste', 'e_waste'), ('organic', 'organic'), ('municipal', 'general'), ('general', 'general'), ('residual', 'general')]
def folder_class(name):
    m = re.match(r'^\s*\d+\s*[._)\-]\s*(.+)$', name)
    if not m: return None
    n = m.group(1).lower()
    if 'uncertain' in n: return 'skip'
    return next((c for k, c in KEYS if k in n), None)

EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.heic', '.heif', '.jfif'}
rows = []
for p in INPUT.rglob('*'):
    if p.suffix.lower() in EXT:
        cls = next((c for c in map(folder_class, p.relative_to(INPUT).parts[:-1]) if c), None)
        if cls and cls != 'skip':
            rows.append(dict(path=str(p), label=cls))
photos = pd.DataFrame(rows)
assert len(photos), 'No classmates photos found - attach the lab5 dataset'
imgs, keep = [], []
for p in photos.path:
    try:
        im = Image.open(p); im.load(); imgs.append(im); keep.append(True)
    except Exception:
        keep.append(False)
photos = photos[keep].reset_index(drop=True)
Y = photos.label.map(CLASSES.index).values
print(len(photos), 'photos')
display(photos.label.value_counts().rename('photos').to_frame())

# %% [markdown]
# ## 3. How every model performs on photos it has never seen
# `coverage` = share of photos the app answers (the rest get "I'm not sure"); `acc_answered` = accuracy on those.
# Latency is measured one photo at a time on this CPU.

# %%
def macro_f1(y, p, labels):
    f = []
    for c in labels:
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))

PROBS, res = {}, []
for m in SPECS:
    sess = SESS[m['name']]; P, lat = [], []
    for im in imgs:
        x = preprocess(im, m['input_size'])
        t = time.perf_counter(); P.append(sess.run(None, {'image': x})[0][0]); lat.append((time.perf_counter() - t) * 1000)
    P = np.array(P); PROBS[m['name']] = P
    pred, conf = P.argmax(1), P.max(1); ans = conf >= m['threshold']
    res.append(dict(model=m['name'], accuracy=round(float((pred == Y).mean()), 3),
                    macro_F1=round(macro_f1(Y, pred, sorted(set(Y))), 3),
                    coverage=f'{ans.mean():.0%}', acc_answered=round(float((pred[ans] == Y[ans]).mean()), 3) if ans.any() else None,
                    said_not_waste=f"{(pred == CLASSES.index('reject')).mean():.0%}",
                    median_ms=round(float(np.median(lat)), 1)))
res = pd.DataFrame(res); display(res)

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(res.model, res.accuracy, color=['#1F4E79', '#7A9CC6', '#B9B9B9'][:len(res)])
for i, v in enumerate(res.accuracy): ax.text(v + 0.01, i, f'{v:.2f}', va='center')
ax.set_xlim(0, 1); ax.set_xlabel('accuracy on classmates’ photos'); ax.invert_yaxis(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Per-class recall and the final model's confusion matrix

# %%
present = [c for c in CLASSES if c in set(photos.label)]
rec = pd.DataFrame({m: [float(((PROBS[m].argmax(1) == Y) & (Y == CLASSES.index(c))).sum() / max(1, (Y == CLASSES.index(c)).sum()))
                        for c in present] for m in PROBS}, index=present).round(2)
display(rec)

final = SPECS[0]['name']; pf = PROBS[final].argmax(1)
cm = np.zeros((len(CLASSES), len(CLASSES)), int)
for t, p in zip(Y, pf): cm[t, p] += 1
cm = cm[[CLASSES.index(c) for c in present]]
fig, ax = plt.subplots(figsize=(7, 5)); ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=45, ha='right'); ax.set_yticks(range(len(present))); ax.set_yticklabels(present)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        if cm[i, j]: ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=9, color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(final); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. A random gallery (final model)
# Green = correct, red = wrong, grey = the app would say "I'm not sure".

# %%
rng = np.random.default_rng(int(time.time()) % 1000)   # new photos every run
sel = rng.choice(len(photos), min(18, len(photos)), replace=False)
thr = SPECS[0]['threshold']; P = PROBS[final]
fig, axes = plt.subplots(3, 6, figsize=(18, 9.5))
for ax in axes.ravel(): ax.axis('off')
for ax, i in zip(axes.ravel(), sel):
    ax.imshow(ImageOps.exif_transpose(imgs[i]).convert('RGB'))
    p, c = P[i].argmax(), P[i].max()
    col = 'grey' if c < thr else ('green' if p == Y[i] else 'red')
    ax.set_title(f'true {CLASSES[Y[i]]}\npred {CLASSES[p]} ({c:.0%})' + (' → unsure' if c < thr else ''), color=col, fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Try any photo
# Upload a photo to this notebook (Add Input → Upload) or use any path, then run `classify(path)`.
# With Internet on, the last cell starts the same Gradio app as the repository, with a public link valid for 72 h.

# %%
def classify(path, model=None):
    m = next(s for s in SPECS if s['name'] == (model or final))
    p = SESS[m['name']].run(None, {'image': preprocess(Image.open(path), m['input_size'])})[0][0]
    top = np.argsort(p)[::-1][:3]
    verdict = "I'm not sure" if p[top[0]] < m['threshold'] else CLASSES[top[0]]
    print(f'{Path(path).name}: {verdict}  |  ' + ', '.join(f'{CLASSES[k]} {p[k]:.0%}' for k in top))

for i in sel[:3]:
    classify(photos.path[i])

# %%
RUN_GRADIO = True
if RUN_GRADIO:
    try:
        import gradio as gr
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gradio'], check=False); import gradio as gr
    def predict(img, model_name):
        if img is None: return {}, 'Upload a photo first.'
        m = next(s for s in SPECS if s['name'] == model_name)
        p = SESS[model_name].run(None, {'image': preprocess(img, m['input_size'])})[0][0]
        top = np.argsort(p)[::-1][:3]
        msg = (f"### I'm not sure (best guess {CLASSES[top[0]]}, {p[top[0]]:.0%})" if p[top[0]] < m['threshold']
               else f'### {CLASSES[top[0]]} ({p[top[0]]:.0%})')
        return {CLASSES[k]: float(p[k]) for k in top}, msg + '\n\nStudent project - it can be wrong; follow local sorting rules.'
    with gr.Blocks(title='Smart Waste-Sorting Assistant') as demo:
        gr.Markdown('# ♻️ Smart Waste-Sorting Assistant')
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type='pil', sources=['upload', 'webcam', 'clipboard'])
                sel_m = gr.Dropdown([s['name'] for s in SPECS], value=final, label='Model')
            with gr.Column():
                lab = gr.Label(num_top_classes=3); md = gr.Markdown()
        inp.change(predict, [inp, sel_m], [lab, md]); sel_m.change(predict, [inp, sel_m], [lab, md])
    demo.launch(share=True)
