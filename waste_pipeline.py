# %% [markdown]
# # Smart Waste-Sorting Assistant — full pipeline
#
# Deep Learning (FMISB21502), Vilnius Tech. One notebook, **Run All**, produces every result the project asks for:
#
# | Part | What happens here |
# |---|---|
# | Data | public datasets → 7 bin classes + reject, cleaning, CLIP near-duplicate groups, leak-free group split, metadata |
# | Models | small CNN from scratch, CLIP ViT-B/32 frozen features, CLIP partial fine-tuning |
# | Experiments | 3 ablations (augmentation, fine-tuning depth, LR schedule), every config × 3 seeds, experiment log |
# | Evaluation | test set used **once**: accuracy, macro-F1, per-class, confusion matrix; stress set; threshold & coverage; Grad-CAM; error analysis + one fix |
# | Deployment | ONNX export, int8 quantization, size / latency / accuracy table, files for the Gradio app |
#
# **Kaggle settings:** Accelerator = GPU T4 x1, Internet = On.
# **Inputs:** `sumn2u/garbage-classification-v2` and `puneet6060/intel-image-classification`.
# Optional: a dataset whose name contains `stress` with one sub-folder per class (your own hard photos).
#
# Expected run time on a T4: about 1 hour. Everything is written to `/kaggle/working/outputs`, and
# `results_bundle.zip` holds all of it (except the large fp32 ONNX file).

# %%
import os, sys, io, json, math, time, random, hashlib, shutil, subprocess, inspect, copy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def _ensure(mod, pip_name=None):
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pip_name or mod], check=False)
_ensure('onnx'); _ensure('onnxruntime')

import numpy as np, pandas as pd
from PIL import Image, ImageOps
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

try:
    display
except NameError:
    display = print

SMOKE = os.environ.get('SMOKE') == '1'          # tiny offline test mode (random weights), not for real results
INPUT = Path(os.environ.get('WASTE_INPUT', '/kaggle/input'))
OUT = Path(os.environ.get('WASTE_WORK', '/kaggle/working')) / 'outputs'
CKPT = Path(os.environ.get('WASTE_CKPT', '/tmp/ckpt'))
FIG = OUT / 'figures'
for d in (OUT, FIG, CKPT): d.mkdir(parents=True, exist_ok=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP = device == 'cuda'

GLOBAL_SEED = 42
SEEDS = [0, 1, 2]
CAP_PER_CLASS = 40 if SMOKE else 1200
MIN_SIDE = 64
DUP_THR = 0.95
CACHE = 256            # images cached once at 256x256 (short side resize + centre crop)
CLIP_SIZE = 224
CNN_SIZE = 128
EPOCHS_CNN = 1 if SMOKE else 30
EPOCHS_FT = 1 if SMOKE else 8
EPOCHS_PROBE = 3 if SMOKE else 100
CLIP_ID = 'openai/clip-vit-base-patch32'

CLASSES = ['paper', 'plastic', 'metal', 'glass', 'e_waste', 'organic', 'general', 'reject']
NC = len(CLASSES)
WASTE_MAP = {
    'paper': 'paper', 'cardboard': 'paper',
    'plastic': 'plastic',
    'metal': 'metal',
    'glass': 'glass', 'brown-glass': 'glass', 'green-glass': 'glass', 'white-glass': 'glass',
    'battery': 'e_waste',
    'biological': 'organic',
    'trash': 'general',
    # clothes / shoes dropped on purpose: textiles are collected separately in Lithuania
}
REJECT_FOLDERS = {'buildings', 'forest', 'glacier', 'mountain', 'sea'}   # Intel scenes; 'street' skipped (people)
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

RESULTS = {'smoke_test': SMOKE}
def save_results():
    json.dump(RESULTS, open(OUT / 'results.json', 'w'), indent=1, default=str)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if device == 'cuda': torch.cuda.manual_seed_all(s)

set_seed(GLOBAL_SEED)
T0 = time.time()
print('device', device, '| torch', torch.__version__, '| smoke', SMOKE)
if device == 'cuda': print(torch.cuda.get_device_name(0))

# %% [markdown]
# ## 1. Data: collect, map labels, clean

# %%
rows = []
for root, dirs, files in os.walk(INPUT, followlinks=True):
    rp = Path(root); parent = rp.name.lower(); rel = rp.relative_to(INPUT).parts
    if any('stress' in p.lower() for p in rel):
        continue                                    # own stress photos are handled separately
    if any(p.lower().startswith('standardized') for p in rel):
        continue                                    # Garbage v2 also ships resized copies (standardized_256/384): use 'original' only
    if parent in WASTE_MAP:
        label = WASTE_MAP[parent]
    elif parent in REJECT_FOLDERS and 'seg_pred' not in rel:
        label = 'reject'
    else:
        continue
    for f in files:
        if Path(f).suffix.lower() in IMG_EXT:
            rows.append(dict(path=str(rp / f), source=rel[0] if rel else '?', orig_label=parent, label=label))
df = pd.DataFrame(rows)
assert len(df), 'No images found - add both datasets as Input'
print(len(df), 'image files found')
display(pd.crosstab(df.orig_label, df.label))

def file_info(p):
    try:
        b = open(p, 'rb').read()
        Image.open(io.BytesIO(b)).verify()
        w, h = Image.open(io.BytesIO(b)).size
        return hashlib.md5(b).hexdigest(), w, h, True
    except Exception:
        return None, 0, 0, False

with ThreadPoolExecutor(16) as ex:
    info = list(ex.map(file_info, df.path))
df[['md5', 'width', 'height', 'ok']] = pd.DataFrame(info, index=df.index)
clean = {'files_found': len(df), 'corrupt': int((~df.ok).sum())}
df = df[df.ok]
small = df[['width', 'height']].min(axis=1) < MIN_SIDE
clean['too_small'] = int(small.sum()); df = df[~small]
n_lab = df.groupby('md5').label.nunique()
conflict = n_lab[n_lab > 1].index
clean['label_conflict_files'] = int(df.md5.isin(conflict).sum()); df = df[~df.md5.isin(conflict)]
n0 = len(df); df = df.drop_duplicates('md5'); clean['exact_duplicates_removed'] = n0 - len(df)
clean['available_per_class'] = df.label.value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict()
df = df.sample(frac=1, random_state=GLOBAL_SEED).groupby('label').head(CAP_PER_CLASS)
df = df.sort_values(['label', 'path']).reset_index(drop=True)
clean['kept'] = len(df)
RESULTS['cleaning'] = clean
print(json.dumps(clean, indent=1))

# %% [markdown]
# ## 2. Cache images (256×256) in memory and on the GPU

# %%
def load_square(p, S=CACHE):
    im = ImageOps.exif_transpose(Image.open(p)).convert('RGB')
    w, h = im.size; r = S / min(w, h)
    im = im.resize((max(S, round(w * r)), max(S, round(h * r))), Image.BILINEAR)
    w, h = im.size; l, t = (w - S) // 2, (h - S) // 2
    return np.asarray(im.crop((l, t, l + S, t + S)))

t = time.time()
with ThreadPoolExecutor(8) as ex:
    X = torch.from_numpy(np.stack(list(ex.map(load_square, df.path)))).permute(0, 3, 1, 2).contiguous()
Y = torch.tensor(df.label.map(CLASSES.index).values)
Xg, Yg = X.to(device), Y.to(device)
print('cache', tuple(X.shape), f'{X.numel()/1e9:.2f} GB', f'{time.time()-t:.0f}s')

MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

def resize(x, size):
    return x if x.shape[-1] == size else F.interpolate(x, size=(size, size), mode='bilinear', antialias=True, align_corners=False)

def prep_eval(xb, size):
    """uint8 [B,3,256,256] -> normalised float. Same as the app: whole 256 crop resized to `size`."""
    return (resize(xb.float() / 255, size) - MEAN) / STD

def augment(xb, size, level):
    """Per-sample GPU augmentation: random resized crop, rotation, flip, colour jitter, (strong: cutout)."""
    if level == 'none':
        return prep_eval(xb, size)
    x = resize(xb.float() / 255, int(size * 1.15))
    B, dev = x.shape[0], x.device
    strong = level == 'strong'
    U = lambda a, b: torch.empty(B, device=dev).uniform_(a, b)
    area, logr = U(0.45 if strong else 0.65, 1.0), U(math.log(3 / 4), math.log(4 / 3))
    sx = torch.sqrt(area * logr.exp()).clamp(max=1); sy = torch.sqrt(area / logr.exp()).clamp(max=1)
    ang = U(-1, 1) * math.radians(25 if strong else 10)
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    tx, ty = U(-1, 1) * (1 - sx), U(-1, 1) * (1 - sy)
    c, s = ang.cos(), ang.sin()
    theta = torch.stack([torch.stack([sx * c * flip, -sy * s, tx], 1), torch.stack([sx * s * flip, sy * c, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)
    j = 0.4 if strong else 0.2
    V = lambda: (1 + U(-j, j)).view(B, 1, 1, 1)
    m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * V() + m
    x = x * V()
    g = x.mean(1, keepdim=True); x = g + (x - g) * V()
    if strong:
        cs = (U(0.25, 0.4) * size).view(B, 1, 1); cx = (U(0, 1) * size).view(B, 1, 1); cy = (U(0, 1) * size).view(B, 1, 1)
        ar = torch.arange(size, device=dev).float()
        mask = ((ar.view(1, 1, -1) - cx).abs() < cs / 2) & ((ar.view(1, -1, 1) - cy).abs() < cs / 2)
        mask = (mask & (torch.rand(B, 1, 1, device=dev) < 0.5)).unsqueeze(1)
        x = torch.where(mask, torch.full_like(x, 0.5), x)
    return (x.clamp(0, 1) - MEAN) / STD

# %% [markdown]
# ## 3. CLIP (light vision-language model): embeddings, near-duplicate groups, leak-free split

# %%
from transformers import CLIPModel, CLIPConfig

def load_clip(attn='sdpa'):
    if SMOKE:   # offline test: tiny random CLIP with the same interface
        small = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=2)
        cfg = CLIPConfig(vision_config=dict(**small, image_size=224, patch_size=32), text_config=small, projection_dim=32)
        torch.manual_seed(1234)
        return CLIPModel(cfg)
    try:
        return CLIPModel.from_pretrained(CLIP_ID, attn_implementation=attn)
    except Exception:
        return CLIPModel.from_pretrained(CLIP_ID)

def tokenize(texts):
    if SMOKE:
        L = 14
        ids = torch.full((len(texts), L), 49407, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, t in enumerate(texts):
            tok = [49406] + [hash(w) % 40000 + 1 for w in t.split()][:L - 2] + [49407]
            ids[i, :len(tok)] = torch.tensor(tok); mask[i, :len(tok)] = 1
        return {'input_ids': ids, 'attention_mask': mask}
    from transformers import CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(CLIP_ID)
    return dict(tok(texts, padding=True, return_tensors='pt'))

clip = load_clip().to(device).eval()

@torch.no_grad()
def clip_image_emb(idx, bs=256):
    out = []
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
            f = clip.visual_projection(clip.vision_model(pixel_values=prep_eval(Xg[b], CLIP_SIZE)).pooler_output)
        out.append(F.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out).numpy()

@torch.no_grad()
def clip_text_emb(texts):
    tok = {k: v.to(device) for k, v in tokenize(texts).items()}
    f = clip.text_projection(clip.text_model(**tok).pooler_output)
    return F.normalize(f.float(), dim=-1).cpu().numpy()

t = time.time()
E = clip_image_emb(np.arange(len(df)))
if SMOKE:   # random-weight CLIP maps everything to one point; use random vectors with a few planted near-duplicates
    _r = np.random.default_rng(0); E = _r.normal(size=E.shape).astype(np.float32)
    E[1:3] = E[0] + 0.01 * _r.normal(size=(2, E.shape[1])); E /= np.linalg.norm(E, axis=1, keepdims=True)
np.save(OUT / 'clip_b32_embeddings.npy', E)
print('embeddings', E.shape, f'{time.time()-t:.0f}s')

# %%
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def near_dup_groups(E, thr, chunk=2048):
    N = len(E); Et = torch.from_numpy(E).to(device)
    nn_sim = np.zeros(N, dtype=np.float32); R, C = [], []
    for i in range(0, N, chunk):
        S = Et[i:i + chunk] @ Et.T
        r = torch.arange(S.shape[0], device=S.device)
        S[r, r + i] = -1
        nn_sim[i:i + len(r)] = S.max(1).values.cpu().numpy()
        a, b = torch.nonzero(S > thr, as_tuple=True)
        R.append((a + i).cpu().numpy()); C.append(b.cpu().numpy())
    R, C = np.concatenate(R), np.concatenate(C)
    _, groups = connected_components(coo_matrix((np.ones(len(R)), (R, C)), shape=(N, N)), directed=False)
    return groups, nn_sim

thr = DUP_THR
groups, nn_sim = near_dup_groups(E, thr)
while pd.Series(groups).value_counts().max() > 150 and thr < 0.985:     # avoid giant chained groups
    thr = round(thr + 0.01, 3); groups, nn_sim = near_dup_groups(E, thr)
df['group'], df['nn_sim'] = groups, nn_sim
gs = pd.Series(groups).value_counts()
RESULTS['near_duplicates'] = dict(threshold=thr, n_groups=int(len(gs)), images_in_multi_groups=int(gs[gs > 1].sum()),
                                  largest_group=int(gs.max()))
print(RESULTS['near_duplicates'])

plt.figure(figsize=(6, 3))
plt.hist(nn_sim, bins=60); plt.axvline(thr, color='r', ls='--', label=f'threshold {thr}')
plt.xlabel('cosine similarity to nearest other image (CLIP)'); plt.ylabel('images'); plt.legend(); plt.tight_layout()
plt.savefig(FIG / 'near_duplicate_similarity_hist.png', dpi=150); plt.close()

multi = gs[gs > 1].index[:6]
if len(multi):
    fig, axes = plt.subplots(len(multi), 2, figsize=(5, 2.4 * len(multi)), squeeze=False)
    for r, g in enumerate(multi):
        for c, i in enumerate(df.index[df.group == g][:2]):
            axes[r, c].imshow(X[i].permute(1, 2, 0).numpy()); axes[r, c].axis('off')
            axes[r, c].set_title(f'{df.label[i]} | sim={df.nn_sim[i]:.3f}', fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / 'near_duplicate_examples.jpg', dpi=110); plt.close()

# %%
sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=GLOBAL_SEED)
fold = np.full(len(df), -1)
for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(df)), df.label, df.group)):
    fold[idx] = k
df['split'] = np.where(fold < 3, 'test', np.where(fold < 6, 'val', 'train'))
assert (df.groupby('group').split.nunique() == 1).all(), 'a near-duplicate group crosses splits'

TR = np.where(df.split == 'train')[0]; VA = np.where(df.split == 'val')[0]; TE = np.where(df.split == 'test')[0]
leak = {}
tr_e = torch.from_numpy(E[TR]).to(device)
for name, ix in [('val', VA), ('test', TE)]:
    m = (torch.from_numpy(E[ix]).to(device) @ tr_e.T).max(1).values.cpu().numpy()
    leak[name] = dict(max_sim_to_train=round(float(m.max()), 4), share_above_threshold=round(float((m > thr).mean()), 4),
                      median_nearest_train_sim=round(float(np.median(m)), 4))
RESULTS['leakage_check'] = leak
print(leak)

counts = pd.crosstab(df.label, df.split, margins=True, margins_name='total').reindex(CLASSES + ['total'])[['train', 'val', 'test', 'total']]
counts.to_csv(OUT / 'split_counts.csv'); display(counts)
RESULTS['split_counts'] = counts.to_dict()
ntr = df.iloc[TR].label.value_counts().reindex(CLASSES)
CLASS_W = torch.tensor((ntr.sum() / (NC * ntr)).values, dtype=torch.float32, device=device)
RESULTS['imbalance_ratio_train'] = round(float(ntr.max() / ntr.min()), 3)
json.dump(dict(zip(CLASSES, CLASS_W.tolist())), open(OUT / 'class_weights.json', 'w'), indent=1)

df['image_id'] = [f'img_{i:05d}' for i in range(len(df))]
df['rel_path'] = [str(Path(p).relative_to(INPUT)) for p in df.path]
df['collector'] = 'public:' + df.source
df['device'] = df['location'] = df['lighting'] = 'unknown'
df[['image_id', 'rel_path', 'source', 'collector', 'device', 'location', 'lighting', 'orig_label', 'label',
    'md5', 'width', 'height', 'group', 'nn_sim', 'split']].to_csv(OUT / 'metadata.csv', index=False)
json.dump(CLASSES, open(OUT / 'classes.json', 'w'))
save_results()

# %% [markdown]
# ## 4. CLIP zero-shot reference and the 50-image label cross-check

# %%
PROMPTS = {
    'paper':   ['a photo of paper waste', 'a photo of a crumpled sheet of paper', 'a photo of a cardboard box', 'a photo of newspaper'],
    'plastic': ['a photo of plastic waste', 'a photo of a plastic bottle', 'a photo of a plastic bag', 'a photo of a plastic container'],
    'metal':   ['a photo of metal waste', 'a photo of an aluminium can', 'a photo of a tin can', 'a photo of scrap metal'],
    'glass':   ['a photo of a glass bottle', 'a photo of a glass jar', 'a photo of glass waste'],
    'e_waste': ['a photo of a battery', 'a photo of used batteries', 'a photo of electronic waste'],
    'organic': ['a photo of food waste', 'a photo of fruit and vegetable peels', 'a photo of rotten food'],
    'general': ['a photo of mixed household trash', 'a photo of general garbage', 'a photo of dirty non-recyclable waste'],
    'reject':  ['a photo of a landscape', 'a photo of a building', 'a photo of a forest', 'a photo of the sea', 'a photo of mountains'],
}
T = np.stack([clip_text_emb(PROMPTS[c]).mean(0) for c in CLASSES]); T /= np.linalg.norm(T, axis=1, keepdims=True)
zs_pred = (E @ T.T).argmax(1)
yv = Y.numpy()[VA]
zs = dict(val_acc=accuracy_score(yv, zs_pred[VA]), val_macro_f1=f1_score(yv, zs_pred[VA], average='macro'))
RESULTS['clip_zero_shot'] = {k: round(v, 4) for k, v in zs.items()}
print('CLIP zero-shot (val):', RESULTS['clip_zero_shot'])

EXP_LOG = OUT / 'experiments.csv'
if EXP_LOG.exists(): EXP_LOG.unlink()
def log_run(**kw):
    pd.DataFrame([{'time': time.strftime('%H:%M:%S'), **kw}]).to_csv(EXP_LOG, mode='a', header=not EXP_LOG.exists(), index=False)
log_run(run='clip_zero_shot', group='reference', seed='-', config='CLIP ViT-B/32, prompt ensemble, no training',
        val_acc=round(zs['val_acc'], 4), val_macro_f1=round(zs['val_macro_f1'], 4), best_epoch='-', train_time_s=0)

chk = df.iloc[np.concatenate([TR, VA])].sample(50, random_state=GLOBAL_SEED).copy()
chk['clip_guess'] = [CLASSES[i] for i in zs_pred[chk.index]]
chk['agree'] = chk.label == chk.clip_guess
chk['reviewer_label'] = ''     # fill in by hand after looking at the grid
chk[['image_id', 'rel_path', 'label', 'clip_guess', 'agree', 'reviewer_label']].to_csv(OUT / 'label_check.csv', index=False)
RESULTS['label_check_clip_agree_of_50'] = int(chk.agree.sum())
fig, axes = plt.subplots(5, 10, figsize=(20, 11))
for ax, (i, r) in zip(axes.ravel(), chk.iterrows()):
    ax.imshow(X[i].permute(1, 2, 0).numpy()); ax.axis('off')
    ax.set_title(f'{r.image_id[-5:]}\n{r.label}' + ('' if r.agree else f'\nCLIP: {r.clip_guess}'),
                 fontsize=8, color='black' if r.agree else 'red')
plt.tight_layout(); plt.savefig(FIG / 'label_check_grid.jpg', dpi=90); plt.close()
del clip; torch.cuda.empty_cache() if device == 'cuda' else None
save_results()

# %% [markdown]
# ## 5. Models and training loop
#
# * **SmallCNN** — 4 conv blocks (32→256 channels), BatchNorm, global average pooling, dropout. ~1.2 M parameters, 128×128 input.
# * **CLIPClassifier** — CLIP ViT-B/32 image encoder → 512-d projected, L2-normalised feature → dropout → linear head.
#   `unfreeze=0` is the frozen feature extractor; `unfreeze=k` trains the last *k* of 12 transformer blocks.
#
# Every run keeps the epoch with the best **validation** macro-F1. The test set is not touched in this section.

# %%
class SmallCNN(nn.Module):
    def __init__(self, n, drop=0.3):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(256, n))
    def forward(self, x):
        return self.head(self.features(x))

class CLIPClassifier(nn.Module):
    def __init__(self, n, unfreeze=4, drop=0.1, attn='sdpa'):
        super().__init__()
        c = load_clip(attn)
        self.vision, self.proj = c.vision_model, c.visual_projection
        for p in self.parameters(): p.requires_grad = False
        layers = self.vision.encoder.layers
        self.unfreeze = min(unfreeze, len(layers))
        for l in list(layers)[len(layers) - self.unfreeze:]:
            for p in l.parameters(): p.requires_grad = True
        if self.unfreeze > 0:
            for m in (self.vision.post_layernorm, self.proj):
                for p in m.parameters(): p.requires_grad = True
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(self.proj.out_features, n))
    def features(self, x):
        return F.normalize(self.proj(self.vision(pixel_values=x).pooler_output), dim=-1) * 10.0
    def forward(self, x):
        return self.head(self.features(x))

def n_params(m, trainable=False):
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not trainable))

@torch.no_grad()
def predict_probs(model, idx, size, X_src=None, bs=256):
    X_src = Xg if X_src is None else X_src
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
            logits = model(prep_eval(X_src[b], size))
        out.append(logits.float().softmax(-1).cpu())
    return torch.cat(out).numpy()

def metrics(y, p):
    return dict(acc=float(accuracy_score(y, p)), macro_f1=float(f1_score(y, p, average='macro', labels=range(NC))))

def snapshot(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad} | {n for n, _ in model.named_buffers()}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keep}

def build(cfg):
    if cfg['kind'] == 'cnn':
        return SmallCNN(NC, cfg['drop'])
    return CLIPClassifier(NC, cfg['unfreeze'], cfg['drop'])

def train(cfg, seed, name, group):
    set_seed(seed)
    model = build(cfg).to(device)
    size, bs, E_ = cfg['size'], cfg['bs'], cfg['epochs']
    if cfg['kind'] == 'cnn':
        groups = [{'params': model.parameters(), 'lr': cfg['lr']}]
    else:
        head = list(model.head.parameters()); hid = {id(p) for p in head}
        bb = [p for p in model.parameters() if p.requires_grad and id(p) not in hid]
        groups = [{'params': head, 'lr': cfg['lr_head']}] + ([{'params': bb, 'lr': cfg['lr_backbone']}] if bb else [])
    opt = torch.optim.AdamW(groups, weight_decay=cfg['wd'])
    spe = math.ceil(len(TR) / bs); total = E_ * spe; warm = spe
    def lr_lambda(s):
        if s < warm: return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) if cfg['sched'] == 'cosine' else 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    loss_fn = nn.CrossEntropyLoss(weight=CLASS_W if cfg.get('class_weight') else None)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP)
    g = torch.Generator().manual_seed(seed)
    trg = torch.from_numpy(TR).to(device)
    best, hist, t = (-1, None, -1), [], time.time()
    for ep in range(E_):
        model.train()
        perm = trg[torch.randperm(len(TR), generator=g).to(device)]
        tl = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            xb = augment(Xg[b], size, cfg['aug'])
            with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
                loss = loss_fn(model(xb).float(), Yg[b])
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(b)
        m = metrics(yv, predict_probs(model, VA, size).argmax(1))
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(TR), **{'val_' + k: v for k, v in m.items()}))
        if m['macro_f1'] > best[0]:
            best = (m['macro_f1'], snapshot(model), ep + 1)
    model.load_state_dict(best[1], strict=False)
    dt = time.time() - t
    vm = metrics(yv, predict_probs(model, VA, size).argmax(1))
    torch.save(best[1], CKPT / f'{name}_s{seed}.pt')
    log_run(run=name, group=group, seed=seed, config=json.dumps({k: v for k, v in cfg.items() if k != 'kind'}),
            val_acc=round(vm['acc'], 4), val_macro_f1=round(vm['macro_f1'], 4), best_epoch=best[2], train_time_s=round(dt, 1))
    pd.DataFrame(hist).to_csv(OUT / 'histories' / f'{name}_s{seed}.csv', index=False) if (OUT / 'histories').exists() else None
    print(f'{name:18s} seed {seed}: val acc {vm["acc"]:.4f}  macro-F1 {vm["macro_f1"]:.4f}  (best ep {best[2]}, {dt:.0f}s)')
    return model, vm

(OUT / 'histories').mkdir(exist_ok=True)
VAL = {}        # name -> list of val metrics per seed
def run_config(name, cfg, group):
    VAL[name] = []
    for s in SEEDS:
        model, vm = train(cfg, s, name, group)
        VAL[name].append(vm)
        del model
        if device == 'cuda': torch.cuda.empty_cache()

def summary(names):
    r = []
    for n in names:
        a = np.array([v['acc'] for v in VAL[n]]); f = np.array([v['macro_f1'] for v in VAL[n]])
        r.append(dict(run=n, val_acc_mean=a.mean(), val_acc_std=a.std(ddof=1) if len(a) > 1 else 0,
                      val_f1_mean=f.mean(), val_f1_std=f.std(ddof=1) if len(f) > 1 else 0))
    return pd.DataFrame(r).round(4)

# %% [markdown]
# ## 6. Baseline: small CNN from scratch (3 seeds)

# %%
CNN_CFG = dict(kind='cnn', size=CNN_SIZE, epochs=EPOCHS_CNN, bs=64, lr=2e-3, wd=5e-4, drop=0.3, aug='default', sched='cosine')
m0 = SmallCNN(NC); RESULTS['cnn_params'] = n_params(m0); del m0
run_config('cnn_baseline', CNN_CFG, 'baseline')
display(summary(['cnn_baseline']))

# %% [markdown]
# ## 7. Transfer learning with CLIP ViT-B/32
# ### 7a. Frozen feature extractor (linear head on frozen CLIP features, 3 seeds)

# %%
probe_model = CLIPClassifier(NC, unfreeze=0).to(device).eval()
RESULTS['clip_params_total'] = n_params(probe_model)

@torch.no_grad()
def frozen_feats(idx, bs=256):
    out = []
    for i in range(0, len(idx), bs):
        with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
            out.append(probe_model.features(prep_eval(Xg[idx[i:i + bs]], CLIP_SIZE)).float())
    return torch.cat(out)

FTR, FVA = frozen_feats(TR), frozen_feats(VA)
PROBE_CFG = dict(kind='clip_frozen', size=CLIP_SIZE, epochs=EPOCHS_PROBE, bs=256, lr=1e-3, wd=1e-4, drop=0.1, aug='none (features cached)', sched='cosine')
VAL['clip_frozen'] = []
for s in SEEDS:
    set_seed(s); t = time.time()
    head = nn.Sequential(nn.Dropout(PROBE_CFG['drop']), nn.Linear(FTR.shape[1], NC)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=PROBE_CFG['lr'], weight_decay=PROBE_CFG['wd'])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, PROBE_CFG['epochs'])
    g = torch.Generator().manual_seed(s); ytr = Yg[torch.from_numpy(TR).to(device)]
    best = (-1, None, 0)
    for ep in range(PROBE_CFG['epochs']):
        head.train(); perm = torch.randperm(len(TR), generator=g).to(device)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = F.cross_entropy(head(FTR[b]), ytr[b]); opt.zero_grad(); loss.backward(); opt.step()
        sch.step(); head.eval()
        with torch.no_grad(): m = metrics(yv, head(FVA).argmax(1).cpu().numpy())
        if m['macro_f1'] > best[0]: best = (m['macro_f1'], copy.deepcopy(head.state_dict()), ep + 1)
    head.load_state_dict(best[1]); probe_model.head = head
    vm = metrics(yv, predict_probs(probe_model, VA, CLIP_SIZE).argmax(1))
    torch.save(snapshot(probe_model), CKPT / f'clip_frozen_s{s}.pt')
    VAL['clip_frozen'].append(vm)
    log_run(run='clip_frozen', group='transfer', seed=s, config=json.dumps({k: v for k, v in PROBE_CFG.items() if k != 'kind'}),
            val_acc=round(vm['acc'], 4), val_macro_f1=round(vm['macro_f1'], 4), best_epoch=best[2], train_time_s=round(time.time() - t, 1))
    print(f'clip_frozen seed {s}: val acc {vm["acc"]:.4f} macro-F1 {vm["macro_f1"]:.4f}')
del probe_model, FTR, FVA
if device == 'cuda': torch.cuda.empty_cache()
display(summary(['cnn_baseline', 'clip_frozen']))

# %% [markdown]
# ### 7b. Partial fine-tuning (default: last 4 of 12 blocks, 3 seeds)
# Why CLIP ViT-B/32: it is a light vision-language model (~88 M image-encoder parameters) pre-trained on 400 M
# image–text pairs, so its features already separate everyday objects and materials; the /32 patch size keeps
# CPU latency low enough for a laptop demo. Unfreezing only the last blocks adapts the high-level features to
# waste materials while the generic low-level features stay fixed, which limits over-fitting on ~6.7k images.

# %%
FT_CFG = dict(kind='clip', size=CLIP_SIZE, epochs=EPOCHS_FT, bs=64, lr_head=1e-3, lr_backbone=3e-5, wd=0.05,
              drop=0.1, unfreeze=4, aug='default', sched='cosine')
run_config('clip_ft', FT_CFG, 'transfer')
display(summary(['cnn_baseline', 'clip_frozen', 'clip_ft']))
save_results()

# %% [markdown]
# ## 8. Three ablations (one change at a time from the default fine-tuning config, 3 seeds each)

# %%
ABLATIONS = {
    'A_augmentation': dict(
        hypothesis='Removing augmentation lowers validation macro-F1 (more over-fitting); strong augmentation '
                   '(bigger crops/rotation, colour jitter, cutout) gives little extra on clean validation images.',
        variants={'ft_aug_none': {'aug': 'none'}, 'ft_aug_strong': {'aug': 'strong'}}),
    'B_finetune_depth': dict(
        hypothesis='Unfreezing only 2 blocks under-adapts (lower F1 than 4); unfreezing all 12 blocks gives no clear '
                   'gain over 4 and costs more training time.',
        variants={'ft_unfreeze2': {'unfreeze': 2}, 'ft_unfreeze12': {'unfreeze': 12}}),
    'C_lr_schedule': dict(
        hypothesis='A constant learning rate (after warm-up) ends slightly worse than cosine decay, because the '
                   'last epochs do not settle into a minimum.',
        variants={'ft_const_lr': {'sched': 'constant'}}),
}
for ab, spec in ABLATIONS.items():
    print('\n==', ab, '|', spec['hypothesis'])
    for name, change in spec['variants'].items():
        run_config(name, {**FT_CFG, **change}, f'ablation_{ab}')

rows = []
for ab, spec in ABLATIONS.items():
    base = summary(['clip_ft']).iloc[0]
    for name, change in spec['variants'].items():
        s = summary([name]).iloc[0]
        rows.append(dict(ablation=ab, variant=name, change=json.dumps(change),
                         val_f1=f"{s.val_f1_mean:.4f} ± {s.val_f1_std:.4f}", default_f1=f"{base.val_f1_mean:.4f} ± {base.val_f1_std:.4f}",
                         delta_f1=round(s.val_f1_mean - base.val_f1_mean, 4),
                         delta_acc=round(s.val_acc_mean - base.val_acc_mean, 4)))
abl = pd.DataFrame(rows); abl.to_csv(OUT / 'ablations.csv', index=False); display(abl)
RESULTS['ablations'] = dict(hypotheses={k: v['hypothesis'] for k, v in ABLATIONS.items()}, table=abl.to_dict('records'))

all_names = ['cnn_baseline', 'clip_frozen', 'clip_ft'] + [n for s in ABLATIONS.values() for n in s['variants']]
val_summary = summary(all_names); val_summary.to_csv(OUT / 'val_summary.csv', index=False); display(val_summary)
RESULTS['val_summary'] = val_summary.to_dict('records')

ALL_CFGS = {'clip_ft': FT_CFG, **{n: {**FT_CFG, **c} for s in ABLATIONS.values() for n, c in s['variants'].items()}}
cand = val_summary[val_summary.run.isin(list(ALL_CFGS) + ['clip_frozen'])].sort_values('val_f1_mean', ascending=False)
FINAL = cand.iloc[0].run
FINAL_CFG = ALL_CFGS.get(FINAL, None)
f1s = [v['macro_f1'] for v in VAL[FINAL]]
DEPLOY_SEED = SEEDS[int(np.argsort(f1s)[len(f1s) // 2])]          # median seed, not the luckiest one
RESULTS['final_model'] = dict(name=FINAL, config=FINAL_CFG, deployed_seed=DEPLOY_SEED,
                              rule='highest mean validation macro-F1; deployed seed = median seed')
print('FINAL model:', FINAL, '| deployed seed:', DEPLOY_SEED)
save_results()

# training curves of the default fine-tuning run vs baseline
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for n in ['cnn_baseline', 'clip_ft']:
    h = pd.read_csv(OUT / 'histories' / f'{n}_s0.csv')
    ax[0].plot(h.epoch, h.train_loss, label=n); ax[1].plot(h.epoch, h.val_macro_f1, label=n)
ax[0].set_title('train loss'); ax[1].set_title('validation macro-F1'); [a.legend() or a.set_xlabel('epoch') for a in ax]
plt.tight_layout(); plt.savefig(FIG / 'training_curves.png', dpi=150); plt.close()

# %% [markdown]
# ## 9. Final evaluation — the test set is used here, once
#
# Models were chosen above on validation data only. Nothing below changes any model or the threshold rule.

# %%
def load_model(name, seed, attn='sdpa'):
    if name == 'cnn_baseline':
        m = SmallCNN(NC, CNN_CFG['drop'])
    elif name == 'clip_frozen':
        m = CLIPClassifier(NC, 0, PROBE_CFG['drop'], attn)
    else:
        m = CLIPClassifier(NC, ALL_CFGS[name]['unfreeze'], ALL_CFGS[name]['drop'], attn)
    m.load_state_dict(torch.load(CKPT / f'{name}_s{seed}.pt'), strict=False)
    return m.to(device).eval()

size_of = lambda n: CNN_SIZE if n == 'cnn_baseline' else CLIP_SIZE
yt = Y.numpy()[TE]
test_rows = []
for n in dict.fromkeys(['cnn_baseline', 'clip_frozen', 'clip_ft', FINAL]):
    ms = []
    for s in SEEDS:
        m = load_model(n, s); ms.append(metrics(yt, predict_probs(m, TE, size_of(n)).argmax(1))); del m
    a = np.array([x['acc'] for x in ms]); f = np.array([x['macro_f1'] for x in ms])
    test_rows.append(dict(model=n, test_acc=f'{a.mean():.4f} ± {a.std(ddof=1):.4f}', test_macro_f1=f'{f.mean():.4f} ± {f.std(ddof=1):.4f}',
                          per_seed_f1=[round(x, 4) for x in f]))
test_tbl = pd.DataFrame(test_rows); test_tbl.to_csv(OUT / 'test_results.csv', index=False); display(test_tbl)
RESULTS['test_results'] = test_rows

model = load_model(FINAL, DEPLOY_SEED)
P_te = predict_probs(model, TE, CLIP_SIZE); p_te = P_te.argmax(1)
P_va = predict_probs(model, VA, CLIP_SIZE)
rep = classification_report(yt, p_te, labels=range(NC), target_names=CLASSES, digits=4, output_dict=True, zero_division=0)
pd.DataFrame(rep).T.round(4).to_csv(OUT / 'test_per_class.csv')
print(classification_report(yt, p_te, labels=range(NC), target_names=CLASSES, digits=4, zero_division=0))
RESULTS['deployed_test'] = dict(metrics(yt, p_te), per_class={c: {k: round(rep[c][k], 4) for k in ('precision', 'recall', 'f1-score')} for c in CLASSES})

cm = confusion_matrix(yt, p_te, labels=range(NC))
fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(NC)); ax.set_xticklabels(CLASSES, rotation=45, ha='right'); ax.set_yticks(range(NC)); ax.set_yticklabels(CLASSES)
for i in range(NC):
    for j in range(NC):
        ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=8)
ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(f'Test confusion matrix — {FINAL} (seed {DEPLOY_SEED})')
plt.tight_layout(); plt.savefig(FIG / 'confusion_matrix_test.png', dpi=150); plt.close()
off = [(cm[i, j], CLASSES[i], CLASSES[j]) for i in range(NC) for j in range(NC) if i != j and cm[i, j] > 0]
RESULTS['top_confusions'] = [dict(true=t_, pred=p_, count=int(c_)) for c_, t_, p_ in sorted(off, reverse=True)[:3]]
print('Top confusions:', RESULTS['top_confusions'])
save_results()

# %% [markdown]
# ## 10. Confidence threshold (chosen on validation) and coverage vs accuracy

# %%
def coverage_table(P, y, ths):
    conf, pred = P.max(1), P.argmax(1); r = []
    for t in ths:
        a = conf >= t
        r.append(dict(threshold=t, coverage=a.mean(), acc_answered=(pred[a] == y[a]).mean() if a.any() else np.nan,
                      macro_f1_answered=f1_score(y[a], pred[a], average='macro') if a.any() else np.nan))
    return pd.DataFrame(r).round(4)

THS = [0.0, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99]
cov_val = coverage_table(P_va, yv, THS)
ok = cov_val[cov_val.coverage >= 0.90]
THRESH = float(ok.sort_values(['acc_answered', 'threshold'], ascending=[False, True]).iloc[0].threshold)
cov_val.to_csv(OUT / 'coverage_val.csv', index=False); display(cov_val)
cov_test = coverage_table(P_te, yt, THS); cov_test.to_csv(OUT / 'coverage_test.csv', index=False)
RESULTS['threshold'] = dict(value=THRESH, rule='highest validation accuracy-on-answered while answering at least 90% of validation photos',
                            val=cov_val[cov_val.threshold == THRESH].to_dict('records')[0],
                            test=cov_test[cov_test.threshold == THRESH].to_dict('records')[0])
print('Chosen threshold:', THRESH, RESULTS['threshold'])
plt.figure(figsize=(5, 3.5))
plt.plot(cov_val.coverage, cov_val.acc_answered, 'o-', label='validation')
plt.plot(cov_test.coverage, cov_test.acc_answered, 's--', label='test (reported only)')
for _, r in cov_val.iterrows(): plt.annotate(f'{r.threshold:g}', (r.coverage, r.acc_answered), fontsize=7)
plt.xlabel('coverage (share of photos answered)'); plt.ylabel('accuracy on answered'); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG / 'coverage_vs_accuracy.png', dpi=150); plt.close()
save_results()

# %% [markdown]
# ## 11. Stress set
# Hard versions of **test** photos created after the data was frozen: dim light, blur, occlusion, cluttered
# background, unusual rotation, low resolution + noise (64 per condition, 8 per class). If a dataset with
# `stress` in its name is attached (sub-folders named like the classes), those real photos are evaluated too.

# %%
def blur(x, k=9, sigma=3.0):
    ax_ = torch.arange(k, device=x.device).float() - k // 2
    w = torch.exp(-ax_ ** 2 / (2 * sigma ** 2)); w = w / w.sum()
    x = F.conv2d(F.pad(x, (k // 2,) * 4, mode='reflect'), w.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(x, w.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)

rng = np.random.default_rng(7)
te_df = df.iloc[TE]
reject_bg = TE[te_df.label.values == 'reject']
def pick(classes, n_per):
    return np.concatenate([rng.choice(TE[te_df.label.values == c], min(n_per, (te_df.label == c).sum()), replace=False) for c in classes])

stress_x, stress_y, stress_c = [], [], []
def add(cond, idx, xs):
    stress_x.append((xs.clamp(0, 1) * 255).round().to(torch.uint8)); stress_y.append(Y[idx].numpy()); stress_c.extend([cond] * len(idx))

for cond in ['dim_light', 'blur', 'occlusion', 'clutter', 'rotation', 'low_res_noise']:
    cls = [c for c in CLASSES if c != 'reject'] if cond == 'clutter' else CLASSES
    idx = pick(cls, 64 // len(cls) + (1 if cond == 'clutter' else 0))
    x = Xg[idx].float() / 255
    if cond == 'dim_light':
        x = (x ** 1.6) * 0.30
    elif cond == 'blur':
        x = blur(x)
    elif cond == 'occlusion':
        for i in range(len(x)):
            s = int(CACHE * rng.uniform(0.35, 0.5)); l, t_ = rng.integers(0, CACHE - s, 2)
            x[i, :, t_:t_ + s, l:l + s] = torch.tensor(rng.uniform(0, 1, 3), device=device).view(3, 1, 1).float()
    elif cond == 'clutter':
        bg = Xg[rng.choice(reject_bg, len(idx))].float() / 255 if len(reject_bg) else torch.rand_like(x) * 0.5
        s = int(CACHE * 0.55)
        small = F.interpolate(x, (s, s), mode='bilinear', antialias=True, align_corners=False)
        for i in range(len(x)):
            l, t_ = rng.integers(0, CACHE - s, 2); bg[i, :, t_:t_ + s, l:l + s] = small[i]
        x = bg
    elif cond == 'rotation':
        x = torch.stack([torch.rot90(xi, int(rng.integers(1, 4)), (1, 2)) for xi in x])
    elif cond == 'low_res_noise':
        x = F.interpolate(F.interpolate(x, (48, 48), mode='bilinear', antialias=True, align_corners=False), (CACHE, CACHE), mode='bilinear', align_corners=False)
        x = x + torch.randn_like(x) * 0.06
    add(cond, idx, x)

own = [p for p in INPUT.iterdir() if 'stress' in p.name.lower()] if INPUT.exists() else []
own_rows = []
for d in own:
    for root, _, files in os.walk(d, followlinks=True):
        c = Path(root).name.lower()
        if c in CLASSES:
            own_rows += [(str(Path(root) / f), CLASSES.index(c)) for f in files if Path(f).suffix.lower() in IMG_EXT]
if own_rows:
    xs = torch.from_numpy(np.stack([load_square(p) for p, _ in own_rows])).permute(0, 3, 1, 2).to(device)
    stress_x.append(xs); stress_y.append(np.array([c for _, c in own_rows])); stress_c.extend(['own_photos'] * len(own_rows))

XS = torch.cat(stress_x); YS = np.concatenate(stress_y); CS = np.array(stress_c)
RESULTS['stress_set_size'] = {c: int((CS == c).sum()) for c in dict.fromkeys(CS)}
cnn_med_seed = SEEDS[int(np.argsort([v['macro_f1'] for v in VAL['cnn_baseline']])[1])]
cnn = load_model('cnn_baseline', cnn_med_seed)
P_s = predict_probs(model, np.arange(len(XS)), CLIP_SIZE, XS)
P_s_cnn = predict_probs(cnn, np.arange(len(XS)), CNN_SIZE, XS)
srows = []
for c in list(dict.fromkeys(CS)) + ['ALL']:
    m_ = np.ones(len(CS), bool) if c == 'ALL' else CS == c
    conf = P_s[m_].max(1); ans = conf >= THRESH
    srows.append(dict(condition=c, n=int(m_.sum()),
                      final_acc=accuracy_score(YS[m_], P_s[m_].argmax(1)), final_macro_f1=f1_score(YS[m_], P_s[m_].argmax(1), average='macro'),
                      cnn_acc=accuracy_score(YS[m_], P_s_cnn[m_].argmax(1)),
                      coverage_at_threshold=ans.mean(), acc_answered=(P_s[m_].argmax(1)[ans] == YS[m_][ans]).mean() if ans.any() else np.nan))
stress_tbl = pd.DataFrame(srows).round(4); stress_tbl.to_csv(OUT / 'stress_results.csv', index=False); display(stress_tbl)
RESULTS['stress_results'] = stress_tbl.to_dict('records')
RESULTS['test_vs_stress'] = dict(test_acc=RESULTS['deployed_test']['acc'], stress_acc=float(stress_tbl[stress_tbl.condition == 'ALL'].final_acc.iloc[0]))

fig, axes = plt.subplots(len(dict.fromkeys(CS)), 6, figsize=(12, 2.1 * len(dict.fromkeys(CS))), squeeze=False)
for r, c in enumerate(dict.fromkeys(CS)):
    ii = np.where(CS == c)[0][:6]
    for k, i in enumerate(ii):
        ax = axes[r, k]; ax.imshow(XS[i].permute(1, 2, 0).cpu().numpy()); ax.axis('off')
        pr = P_s[i].argmax()
        ax.set_title(f'{c}\n{CLASSES[YS[i]]}→{CLASSES[pr]} {P_s[i].max():.2f}', fontsize=7, color='green' if pr == YS[i] else 'red')
plt.tight_layout(); plt.savefig(FIG / 'stress_examples.jpg', dpi=100); plt.close()
del cnn
save_results()

# %% [markdown]
# ## 12. Grad-CAM (10 correct + 10 wrong test predictions)
# For a ViT, Grad-CAM uses the 7×7 patch tokens entering a transformer block. Version 1 of this notebook used the
# **last** block (12); its maps landed mostly on image borders — a known weakness of CLIP ViTs, whose last-layer
# patch tokens carry global "register-like" information. A side experiment (notebook `clip-cam-method-check`,
# 5 methods on 8 images) showed that the tokens entering **block 10** give maps that follow the object far more
# often, so block 10 is the main setting here; a block-12 vs block-10 comparison and classic Grad-CAM on the CNN
# baseline (last conv block) are saved as well. `centre_share` is the share of the heat-map inside the central
# 50%×50% box (uniform map = 0.25); below 0.25 we flag "looks at background".

# %%
CAM_BLOCK = -3     # tokens entering block 10 of 12

def gradcam(m, idx, X_src=None, block=CAM_BLOCK):
    X_src = Xg if X_src is None else X_src
    acts = {}
    target_layer = m.vision.encoder.layers[block].layer_norm1
    h1 = target_layer.register_forward_hook(lambda mod, i, o: acts.__setitem__('a', o))
    cams, preds = [], []
    m.eval()
    for i in idx:
        x = prep_eval(X_src[i:i + 1], CLIP_SIZE).float().requires_grad_(True)
        with torch.enable_grad():
            logits = m(x); c = logits.argmax(1).item()
            a = acts['a']; g, = torch.autograd.grad(logits[0, c], a)
        w = g[0, 1:].mean(0)
        cam = F.relu((a[0, 1:] * w).sum(-1)).detach()
        n = int(math.sqrt(cam.numel())); cam = cam.view(1, 1, n, n)
        cam = F.interpolate(cam, (CLIP_SIZE, CLIP_SIZE), mode='bilinear', align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cams.append(cam.cpu().numpy()); preds.append(c)
    h1.remove()
    return np.stack(cams), np.array(preds)

def centre_share(cam):
    s = cam.shape[0]; q = s // 4
    return float(cam[q:s - q, q:s - q].sum() / (cam.sum() + 1e-8))

model_fp32 = load_model(FINAL, DEPLOY_SEED).float()
right = np.where(p_te == yt)[0]; wrong = np.where(p_te != yt)[0]
sel_r = rng.choice(right, min(10, len(right)), replace=False); sel_w = rng.choice(wrong, min(10, len(wrong)), replace=False)
gc_rows = []
for tag, sel in [('correct', sel_r), ('wrong', sel_w)]:
    if not len(sel): continue
    cams, _ = gradcam(model_fp32, TE[sel])
    fig, axes = plt.subplots(2, len(sel), figsize=(2.1 * len(sel), 4.6), squeeze=False)
    for k, (j, cam) in enumerate(zip(sel, cams)):
        img = resize(Xg[TE[j]:TE[j] + 1].float() / 255, CLIP_SIZE)[0].permute(1, 2, 0).cpu().numpy()
        cs = centre_share(cam)
        axes[0, k].imshow(img); axes[0, k].axis('off')
        axes[0, k].set_title(f'true {CLASSES[yt[j]]}\npred {CLASSES[p_te[j]]} {P_te[j].max():.2f}', fontsize=7)
        axes[1, k].imshow(img); axes[1, k].imshow(cam, cmap='jet', alpha=0.45); axes[1, k].axis('off')
        axes[1, k].set_title(f'centre {cs:.2f}', fontsize=7)
        gc_rows.append(dict(set=tag, image_id=df.image_id.iloc[TE[j]], true=CLASSES[yt[j]], pred=CLASSES[p_te[j]],
                            conf=round(float(P_te[j].max()), 4), centre_share=round(cs, 3), looks_at_background=cs < 0.25))
    plt.suptitle(f'Grad-CAM — {tag} test predictions'); plt.tight_layout()
    plt.savefig(FIG / f'gradcam_{tag}.jpg', dpi=110); plt.close()
gc = pd.DataFrame(gc_rows); gc.to_csv(OUT / 'gradcam_summary.csv', index=False); display(gc)
RESULTS['gradcam'] = gc.groupby('set').agg(n=('image_id', 'size'), mean_centre_share=('centre_share', 'mean'),
                                           looks_at_background=('looks_at_background', 'sum')).reset_index().to_dict('records')
save_results()

# block-12 vs block-10 comparison and CNN Grad-CAM on the same images
def cnn_gradcam(m, idx):
    acts = {}
    h = m.features[-1].register_forward_hook(lambda mod, i, o: acts.__setitem__('a', o))
    out = []
    m.eval()
    for i in idx:
        x = prep_eval(Xg[i:i + 1], CNN_SIZE).float()
        with torch.enable_grad():
            lg = m(x); c = lg.argmax(1).item(); a = acts['a']; g, = torch.autograd.grad(lg[0, c], a)
        cam = F.relu((a[0] * g[0].mean((1, 2)).view(-1, 1, 1)).sum(0)).detach()
        cam = F.interpolate(cam[None, None], (CLIP_SIZE, CLIP_SIZE), mode='bilinear', align_corners=False)[0, 0]
        out.append(((cam - cam.min()) / (cam.max() - cam.min() + 1e-8)).cpu().numpy())
    h.remove()
    return np.stack(out)

cmp_idx = TE[np.concatenate([sel_r[:4], sel_w[:4]])]
cam12, _ = gradcam(model_fp32, cmp_idx, block=-1)
cam10, _ = gradcam(model_fp32, cmp_idx, block=CAM_BLOCK)
cnn_m = load_model('cnn_baseline', cnn_med_seed).float()
camc = cnn_gradcam(cnn_m, cmp_idx); del cnn_m
fig, axes = plt.subplots(4, len(cmp_idx), figsize=(2.1 * len(cmp_idx), 9), squeeze=False)
for k, i in enumerate(cmp_idx):
    img = resize(Xg[i:i + 1].float() / 255, CLIP_SIZE)[0].permute(1, 2, 0).cpu().numpy()
    for r, (cam, name) in enumerate([(None, CLASSES[Y[i]]), (cam12[k], 'CLIP block 12'), (cam10[k], 'CLIP block 10'), (camc[k], 'CNN last conv')]):
        axes[r, k].imshow(img); axes[r, k].axis('off')
        if cam is not None:
            axes[r, k].imshow(cam, cmap='jet', alpha=0.45); axes[r, k].set_title(f'{name}  centre {centre_share(cam):.2f}', fontsize=7)
        else:
            axes[r, k].set_title(f'true {name}', fontsize=8)
plt.tight_layout(); plt.savefig(FIG / 'gradcam_method_comparison.jpg', dpi=100); plt.close()
RESULTS['gradcam_method_comparison'] = dict(
    clip_block12_mean_centre=round(float(np.mean([centre_share(c) for c in cam12])), 3),
    clip_block10_mean_centre=round(float(np.mean([centre_share(c) for c in cam10])), 3),
    cnn_mean_centre=round(float(np.mean([centre_share(c) for c in camc])), 3))
print(RESULTS['gradcam_method_comparison'])

# %% [markdown]
# ## 13. Error analysis: every wrong test prediction, grouped by cause
# Causes are first assigned by simple rules (in this priority order), then the grid should be checked by eye:
# 1. **possible label noise** — CLIP zero-shot agrees with the model, not the label, and the model is confident (> 0.9)
# 2. **dark / low contrast** — mean brightness < 0.25 or contrast (std) < 0.08
# 3. **background shortcut** — Grad-CAM centre share < 0.25
# 4. **look-alike classes** — a known visually similar pair (plastic/glass, paper/general, plastic/general, metal/general, metal/e_waste, plastic/metal, organic/general)
# 5. **other / unclear**

# %%
LOOKALIKE = {frozenset(p) for p in [('plastic', 'glass'), ('paper', 'general'), ('plastic', 'general'), ('metal', 'general'),
                                     ('metal', 'e_waste'), ('plastic', 'metal'), ('organic', 'general')]}
err_rows = []
cams_w, _ = gradcam(model_fp32, TE[wrong]) if len(wrong) else (np.zeros((0, CLIP_SIZE, CLIP_SIZE)), None)
for k, j in enumerate(wrong):
    i = TE[j]; img = Xg[i].float() / 255
    t_, p_ = CLASSES[yt[j]], CLASSES[p_te[j]]; conf = float(P_te[j].max())
    bright, contrast = float(img.mean()), float(img.std())
    cs = centre_share(cams_w[k])
    if CLASSES[zs_pred[i]] == p_ and conf > 0.9: cause = 'possible label noise'
    elif bright < 0.25 or contrast < 0.08: cause = 'dark / low contrast'
    elif cs < 0.25: cause = 'background shortcut'
    elif frozenset((t_, p_)) in LOOKALIKE: cause = 'look-alike classes'
    else: cause = 'other / unclear'
    err_rows.append(dict(image_id=df.image_id.iloc[i], rel_path=df.rel_path.iloc[i], true=t_, pred=p_, conf=round(conf, 3),
                         clip_zero_shot=CLASSES[zs_pred[i]], brightness=round(bright, 3), centre_share=round(cs, 3), cause=cause))
err = pd.DataFrame(err_rows); err.to_csv(OUT / 'error_analysis.csv', index=False)
cause_counts = err.cause.value_counts() if len(err) else pd.Series(dtype=int)
display(cause_counts)
RESULTS['error_causes'] = cause_counts.to_dict(); RESULTS['n_test_errors'] = int(len(err)); RESULTS['n_test'] = int(len(TE))

if len(err):
    n = min(len(err), 60); cols = 10; rws = math.ceil(n / cols)
    fig, axes = plt.subplots(rws, cols, figsize=(2 * cols, 2.3 * rws), squeeze=False)
    for ax in axes.ravel(): ax.axis('off')
    for ax, (_, r), j in zip(axes.ravel(), err.head(n).iterrows(), wrong[:n]):
        ax.imshow(X[TE[j]].permute(1, 2, 0).numpy())
        ax.set_title(f'{r.true}→{r.pred} {r.conf:.2f}\n{r.cause}', fontsize=6)
    plt.tight_layout(); plt.savefig(FIG / 'all_test_errors.jpg', dpi=90); plt.close()
del model_fp32
save_results()

# %% [markdown]
# ### One fix tried: class-weighted loss
# The confusions concentrate on a few classes, so we retrain the final configuration with inverse-frequency class
# weights (3 seeds). The effect is measured on **validation** and on the **stress set** — the test set is not reused
# for this decision.

# %%
if FINAL_CFG is not None:
    ALL_CFGS['fix_class_weight'] = {**FINAL_CFG, 'class_weight': True}
    run_config('fix_class_weight', ALL_CFGS['fix_class_weight'], 'fix')
    fx = summary([FINAL, 'fix_class_weight'])
    m_fix = load_model('fix_class_weight', DEPLOY_SEED)
    P_s_fix = predict_probs(m_fix, np.arange(len(XS)), CLIP_SIZE, XS); del m_fix
    fx['stress_acc_seed_' + str(DEPLOY_SEED)] = [accuracy_score(YS, P_s.argmax(1)), accuracy_score(YS, P_s_fix.argmax(1))]
    va_rec = lambda name: [round(x, 4) for x in precision_recall_fscore_support(
        yv, predict_probs(load_model(name, DEPLOY_SEED), VA, CLIP_SIZE).argmax(1), labels=range(NC), zero_division=0)[1]]
    fx['val_recall_per_class'] = [va_rec(FINAL), va_rec('fix_class_weight')]
    display(fx); fx.to_csv(OUT / 'fix_class_weight.csv', index=False)
    RESULTS['fix_class_weight'] = fx.to_dict('records')
    save_results()

# %% [markdown]
# ## 14. Deployment: ONNX export, int8 quantization, size / latency / accuracy

# %%
import onnx, onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

class Deploy(nn.Module):
    """Takes RGB float images in [0,1], shape [B,3,224,224]; returns class probabilities."""
    def __init__(self, m):
        super().__init__(); self.m = m
        self.register_buffer('mean', MEAN.cpu().clone()); self.register_buffer('std', STD.cpu().clone())
    def forward(self, x):
        return self.m((x - self.mean) / self.std).softmax(-1)

dep = Deploy(load_model(FINAL, DEPLOY_SEED, attn='eager').float().cpu()).eval()
FP32 = OUT / 'waste_clip_fp32.onnx'; INT8 = OUT / 'waste_clip_int8.onnx'
kw = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
torch.onnx.export(dep, torch.rand(1, 3, CLIP_SIZE, CLIP_SIZE), str(FP32), input_names=['image'], output_names=['probs'],
                  dynamic_axes={'image': {0: 'batch'}, 'probs': {0: 'batch'}}, opset_version=17, **kw)
onnx.checker.check_model(str(FP32))
try:
    from onnxruntime.quantization.shape_inference import quant_pre_process
    PRE = OUT / '_pre.onnx'; quant_pre_process(str(FP32), str(PRE)); src_q = PRE
except Exception as e:
    print('pre-processing skipped:', e); src_q = FP32
quantize_dynamic(str(src_q), str(INT8), weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm'])
if (OUT / '_pre.onnx').exists(): (OUT / '_pre.onnx').unlink()

with torch.no_grad():
    ref = dep(resize(Xg[TE[:8]].float().cpu() / 255, CLIP_SIZE)).numpy()

def ort_eval(path, n_lat=60):
    so = ort.SessionOptions(); sess = ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])
    probs = []
    for i in range(0, len(TE), 64):
        xb = resize(Xg[TE[i:i + 64]].float() / 255, CLIP_SIZE).cpu().numpy().astype(np.float32)
        probs.append(sess.run(None, {'image': xb})[0])
    probs = np.concatenate(probs)
    lat = []
    for k in range(n_lat + 5):
        xb = resize(Xg[TE[k % len(TE)]:TE[k % len(TE)] + 1].float() / 255, CLIP_SIZE).cpu().numpy().astype(np.float32)
        t = time.perf_counter(); sess.run(None, {'image': xb}); dt = (time.perf_counter() - t) * 1000
        if k >= 5: lat.append(dt)
    return probs, float(np.median(lat))

rows_q = []
for name, path in [('ONNX fp32', FP32), ('ONNX int8 (dynamic)', INT8)]:
    pr, lat = ort_eval(path)
    m_ = metrics(yt, pr.argmax(1))
    rows_q.append(dict(model=name, size_MB=round(path.stat().st_size / 2 ** 20, 1), cpu_latency_ms_median=round(lat, 1),
                       test_acc=round(m_['acc'], 4), test_macro_f1=round(m_['macro_f1'], 4),
                       agreement_with_pytorch=round(float((pr.argmax(1) == p_te).mean()), 4)))
    if name == 'ONNX fp32':
        print('max |onnx - torch| prob diff on 8 images:', float(np.abs(pr[:8] - ref).max()))
q_tbl = pd.DataFrame(rows_q); q_tbl.to_csv(OUT / 'quantization_comparison.csv', index=False); display(q_tbl)
RESULTS['quantization'] = dict(table=rows_q, cpu=f'{os.cpu_count()} vCPU (Kaggle), onnxruntime {ort.__version__}, batch 1, median of 60 images')

# %% [markdown]
# ### 14b. Export every model for the app (CNN, CLIP frozen, CLIP fine-tuned)
# Each model gets its own "unsure" threshold, chosen on validation with the same rule as the final model.
# Only MatMul/Gemm layers are quantized: ONNX Runtime Web (the website) has no ConvInteger kernel, and the
# patch-embedding convolution is tiny, so keeping it in fp32 costs almost nothing.

# %%
def choose_threshold(P, y):
    tbl = coverage_table(P, y, THS)
    ok = tbl[tbl.coverage >= 0.90]
    return float(ok.sort_values(['acc_answered', 'threshold'], ascending=[False, True]).iloc[0].threshold)

def export_onnx(m, size, path):
    d = Deploy(m.float().cpu()).eval()
    torch.onnx.export(d, torch.rand(1, 3, size, size), str(path), input_names=['image'], output_names=['probs'],
                      dynamic_axes={'image': {0: 'batch'}, 'probs': {0: 'batch'}}, opset_version=17, **kw)
    onnx.checker.check_model(str(path))

med_seed = lambda name: SEEDS[int(np.argsort([v['macro_f1'] for v in VAL[name]])[len(SEEDS) // 2])]
frozen_seed = med_seed('clip_frozen')
CNN_ONNX = OUT / 'waste_cnn_fp32.onnx'
FROZEN_FP32 = OUT / '_frozen_fp32.onnx'; FROZEN_INT8 = OUT / 'waste_clip_frozen_int8.onnx'
export_onnx(load_model('cnn_baseline', cnn_med_seed), CNN_SIZE, CNN_ONNX)
export_onnx(load_model('clip_frozen', frozen_seed, attn='eager'), CLIP_SIZE, FROZEN_FP32)
quantize_dynamic(str(FROZEN_FP32), str(FROZEN_INT8), weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm']); FROZEN_FP32.unlink()

thr_cnn = choose_threshold(predict_probs(load_model('cnn_baseline', cnn_med_seed), VA, CNN_SIZE), yv)
thr_frozen = choose_threshold(predict_probs(load_model('clip_frozen', frozen_seed), VA, CLIP_SIZE), yv)
MODELS_CFG = [
    dict(name='CLIP fine-tuned (int8) - final', file='waste_clip_int8.onnx', input_size=CLIP_SIZE, threshold=THRESH),
    dict(name='CLIP frozen + linear head (int8)', file='waste_clip_frozen_int8.onnx', input_size=CLIP_SIZE, threshold=thr_frozen),
    dict(name='Small CNN from scratch', file='waste_cnn_fp32.onnx', input_size=CNN_SIZE, threshold=thr_cnn),
]
json.dump(dict(classes=CLASSES, threshold=THRESH, input_size=CLIP_SIZE, resize_crop=CACHE, model=FINAL, seed=DEPLOY_SEED,
               models=MODELS_CFG,
               preprocessing='RGB; resize short side to 256 (bilinear); centre crop 256; resize to input_size; scale to [0,1]; NCHW float32. '
                             'Normalisation and softmax are inside each ONNX graph.'),
          open(OUT / 'deploy_config.json', 'w'), indent=1)
RESULTS['app_models'] = [dict(m, size_MB=round((OUT / m['file']).stat().st_size / 2 ** 20, 1)) for m in MODELS_CFG]
print(RESULTS['app_models'])
save_results()

# %% [markdown]
# ## 15. External test: classmates' photos from the shared course folder
# Real photos taken by other students for this course (shared folder *Lab 5_Waste Dataset*), attached as a private
# Kaggle dataset. Folders `1. Paper` … `7. Municipal (general/residual) waste` map to our classes;
# `8. Uncertain_review` is skipped. None of these photos was used for training, tuning or threshold choice, so this is
# a true out-of-distribution test of every model and of the deployed ONNX files. It has no `reject` photos, so a
# `reject` prediction counts as an error (the app would say "not a waste item").

# %%
import re
EXT_IMG = IMG_EXT | {'.heic', '.heif', '.jfif'}
try:
    import pillow_heif
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pillow-heif'], check=False)
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except Exception as e:
    print('HEIC support unavailable:', e)

EXT_KEYS = [('paper', 'paper'), ('plastic', 'plastic'), ('metal', 'metal'), ('glass', 'glass'), ('electronic', 'e_waste'),
            ('e-waste', 'e_waste'), ('organic', 'organic'), ('municipal', 'general'), ('general', 'general'), ('residual', 'general')]
def ext_class(folder):
    m = re.match(r'^\s*\d+\s*[._)\-]\s*(.+)$', folder)
    if not m: return None
    n = m.group(1).lower()
    if 'uncertain' in n: return 'skip'
    for k, c in EXT_KEYS:
        if k in n: return c
    return None

ext = []
for root, dirs, files in os.walk(INPUT, followlinks=True):
    cls = next((c for c in map(ext_class, Path(root).relative_to(INPUT).parts) if c), None)
    if cls in (None, 'skip'): continue
    ext += [dict(path=str(Path(root) / f), label=cls) for f in files if Path(f).suffix.lower() in EXT_IMG]
ext = pd.DataFrame(ext)
RESULTS['external_test'] = {'found': int(len(ext))}
if len(ext):
    def safe_load(p):
        try: return load_square(p)
        except Exception: return None
    with ThreadPoolExecutor(8) as ex:
        arrs = list(ex.map(safe_load, ext.path))
    ok_ = np.array([a is not None for a in arrs])
    ext = ext[ok_].reset_index(drop=True); arrs = [a for a in arrs if a is not None]
    md5s = [hashlib.md5(a.tobytes()).hexdigest() for a in arrs]
    keep = ~pd.Series(md5s).duplicated().values
    ext = ext[keep].reset_index(drop=True); arrs = [a for a, k in zip(arrs, keep) if k]
    XE = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous().to(device)
    YE = ext.label.map(CLASSES.index).values
    ext_labels = sorted(set(YE))
    RESULTS['external_test'].update(unreadable=int((~ok_).sum()), duplicates_removed=int((~keep).sum()), used=int(len(ext)),
                                    per_class=ext.label.value_counts().reindex([c for c in CLASSES if c != 'reject']).fillna(0).astype(int).to_dict())
    print(RESULTS['external_test'])
    ext.assign(split='external').to_csv(OUT / 'external_metadata.csv', index=False)

    def ext_metrics(P):
        pred = P.argmax(1); conf = P.max(1)
        r = dict(acc=accuracy_score(YE, pred), macro_f1=f1_score(YE, pred, labels=ext_labels, average='macro', zero_division=0),
                 predicted_reject=float((pred == CLASSES.index('reject')).mean()))
        return r, pred, conf

    rows_e = []
    eidx = np.arange(len(ext))
    for n in ['cnn_baseline', 'clip_frozen', FINAL]:
        accs, f1s = [], []
        for sd in SEEDS:
            m = load_model(n, sd); r, _, _ = ext_metrics(predict_probs(m, eidx, size_of(n), XE)); del m
            accs.append(r['acc']); f1s.append(r['macro_f1'])
        rows_e.append(dict(model=n, kind='PyTorch, 3 seeds', ext_acc=f'{np.mean(accs):.4f} ± {np.std(accs, ddof=1):.4f}',
                           ext_macro_f1=f'{np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f}'))

    def onnx_probs(path, size):
        sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider']); out = []
        for i in range(0, len(ext), 64):
            xb = resize(XE[i:i + 64].float() / 255, size).cpu().numpy().astype(np.float32)
            out.append(sess.run(None, {'image': xb})[0])
        return np.concatenate(out)

    app_rows = []
    for mc in MODELS_CFG + [dict(name='CLIP fine-tuned (fp32 ONNX)', file='waste_clip_fp32.onnx', input_size=CLIP_SIZE, threshold=THRESH)]:
        P = onnx_probs(OUT / mc['file'], mc['input_size'])
        r, pred, conf = ext_metrics(P)
        ans = conf >= mc['threshold']
        app_rows.append(dict(model=mc['name'], threshold=mc['threshold'], ext_acc=round(r['acc'], 4), ext_macro_f1=round(r['macro_f1'], 4),
                             coverage=round(float(ans.mean()), 4),
                             acc_answered=round(float((pred[ans] == YE[ans]).mean()), 4) if ans.any() else np.nan,
                             predicted_reject=round(r['predicted_reject'], 4)))
        if mc['file'] == 'waste_clip_int8.onnx':
            P_final_ext, pred_final_ext = P, pred
    ext_tbl = pd.DataFrame(rows_e); app_tbl = pd.DataFrame(app_rows)
    ext_tbl.to_csv(OUT / 'external_results_seeds.csv', index=False); app_tbl.to_csv(OUT / 'external_results_app_models.csv', index=False)
    display(ext_tbl); display(app_tbl)
    RESULTS['external_test'].update(seeds=rows_e, app_models=app_rows)
    # numbers shown on the website (accuracy of each deployed model on the classmates' photos)
    _acc = {r['model']: r['ext_acc'] for r in app_rows}
    json.dump({'final': _acc[MODELS_CFG[0]['name']], 'frozen': _acc[MODELS_CFG[1]['name']], 'cnn': _acc[MODELS_CFG[2]['name']]},
              open(OUT / 'external_results.json', 'w'))

    rep_e = classification_report(YE, pred_final_ext, labels=range(NC), target_names=CLASSES, output_dict=True, zero_division=0)
    RESULTS['external_test']['final_int8_per_class_recall'] = {c: round(rep_e[c]['recall'], 4) for c in CLASSES if c != 'reject'}
    cm_e = confusion_matrix(YE, pred_final_ext, labels=range(NC))
    fig, ax = plt.subplots(figsize=(7, 6)); ax.imshow(cm_e, cmap='Oranges')
    ax.set_xticks(range(NC)); ax.set_xticklabels(CLASSES, rotation=45, ha='right'); ax.set_yticks(range(NC)); ax.set_yticklabels(CLASSES)
    for i in range(NC):
        for j in range(NC):
            if cm_e[i, j]: ax.text(j, i, cm_e[i, j], ha='center', va='center', fontsize=8, color='white' if cm_e[i, j] > cm_e.max() / 2 else 'black')
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title('External test (classmates’ photos) — final int8 model')
    plt.tight_layout(); plt.savefig(FIG / 'confusion_matrix_external.png', dpi=150); plt.close()
    off_e = [(cm_e[i, j], CLASSES[i], CLASSES[j]) for i in range(NC) for j in range(NC) if i != j and cm_e[i, j] > 0]
    RESULTS['external_test']['top_confusions'] = [dict(true=t_, pred=p_, count=int(c_)) for c_, t_, p_ in sorted(off_e, reverse=True)[:5]]

    rng_e = np.random.default_rng(3)
    show = np.concatenate([rng_e.choice(np.where(pred_final_ext == YE)[0], min(10, int((pred_final_ext == YE).sum())), replace=False),
                           rng_e.choice(np.where(pred_final_ext != YE)[0], min(20, int((pred_final_ext != YE).sum())), replace=False)])
    fig, axes = plt.subplots(3, 10, figsize=(20, 7.5))
    for ax in axes.ravel(): ax.axis('off')
    for ax, i in zip(axes.ravel(), show):
        ax.imshow(XE[i].permute(1, 2, 0).cpu().numpy())
        ok_i = pred_final_ext[i] == YE[i]
        ax.set_title(f'{CLASSES[YE[i]]}→{CLASSES[pred_final_ext[i]]} {P_final_ext[i].max():.2f}', fontsize=7, color='green' if ok_i else 'red')
    plt.suptitle('External test: 10 correct (top row) and 20 wrong predictions of the final int8 model')
    plt.tight_layout(); plt.savefig(FIG / 'external_examples.jpg', dpi=90); plt.close()
    pd.DataFrame(dict(path=ext.path, true=ext.label, pred=[CLASSES[k] for k in pred_final_ext],
                      conf=P_final_ext.max(1).round(4))).to_csv(OUT / 'external_predictions.csv', index=False)
else:
    print('No external dataset attached (folders like "1. Paper") - section skipped.')
save_results()

# %% [markdown]
# ## 16. Bundle everything for download

# %%
RESULTS['runtime_minutes'] = round((time.time() - T0) / 60, 1)
RESULTS['versions'] = dict(python=sys.version.split()[0], torch=torch.__version__, onnxruntime=ort.__version__,
                           transformers=__import__('transformers').__version__, gpu=torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu')
save_results()
bundle = OUT.parent / 'results_bundle.zip'
import zipfile
with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob('*'):
        if p.is_file() and p.name != 'waste_clip_fp32.onnx':
            z.write(p, p.relative_to(OUT.parent))
print(f'done in {RESULTS["runtime_minutes"]} min ->', bundle, f'{bundle.stat().st_size/2**20:.0f} MB')
