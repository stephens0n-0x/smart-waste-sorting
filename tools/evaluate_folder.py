"""Test the deployed ONNX models on a folder of photos (CPU only), e.g. the classmates' shared dataset.

Folder layout: one sub-folder per class, named like the shared course folder ("1. Paper", "2. Plastic", ...,
"7. Municipal waste") or like our classes ("paper", "e_waste", ...). "Uncertain_review" folders are skipped.

    python tools/evaluate_folder.py "path/to/Lab 5_Waste Dataset" [--models models/deploy_config.json]

Prints accuracy, macro-F1, coverage at each model's threshold and median latency, and writes
external_eval_<model>.csv with one prediction per photo.
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'app'))
from app import preprocess  # same preprocessing as the app

KEYS = [('paper', 'paper'), ('plastic', 'plastic'), ('metal', 'metal'), ('glass', 'glass'), ('electronic', 'e_waste'),
        ('e-waste', 'e_waste'), ('e_waste', 'e_waste'), ('organic', 'organic'), ('municipal', 'general'),
        ('general', 'general'), ('residual', 'general')]
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.heic', '.heif', '.jfif'}

def folder_class(name):
    n = re.sub(r'^\s*\d+\s*[._)\-]\s*', '', name).lower()
    if 'uncertain' in n:
        return 'skip'
    return next((c for k, c in KEYS if k in n), None)

def macro_f1(y, p, labels):
    f = []
    for c in labels:
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('folder'); ap.add_argument('--models', default='models/deploy_config.json')
    a = ap.parse_args()
    try:
        import pillow_heif; pillow_heif.register_heif_opener()
    except ImportError:
        pass
    cfg = json.load(open(a.models)); classes = cfg['classes']; mdir = Path(a.models).parent
    items = []
    for p in Path(a.folder).rglob('*'):
        if p.suffix.lower() in EXT:
            cls = next((c for c in map(folder_class, p.relative_to(a.folder).parts[:-1]) if c), None)
            if cls and cls != 'skip':
                items.append((p, cls))
    print(f'{len(items)} photos found')
    imgs, ys, paths = [], [], []
    for p, c in items:
        try:
            imgs.append(Image.open(p)); ys.append(classes.index(c)); paths.append(p)
        except Exception:
            print('unreadable:', p)
    y = np.array(ys); labels = sorted(set(ys))
    specs = [m for m in cfg.get('models', []) if (mdir / m['file']).exists()] or \
            [dict(name='final', file='waste_clip_int8.onnx', input_size=cfg['input_size'], threshold=cfg['threshold'])]
    print(f"{'model':40s} {'acc':>6s} {'macroF1':>8s} {'coverage':>9s} {'acc@thr':>8s} {'ms':>6s}")
    for m in specs:
        sess = ort.InferenceSession(str(mdir / m['file']), providers=['CPUExecutionProvider'])
        P, lat = [], []
        for im in imgs:
            x = preprocess(im, dict(cfg, input_size=m['input_size']))
            t = time.perf_counter(); P.append(sess.run(None, {'image': x})[0][0]); lat.append((time.perf_counter() - t) * 1000)
        P = np.array(P); pred = P.argmax(1); conf = P.max(1); ans = conf >= m['threshold']
        acc = float((pred == y).mean()); f1 = macro_f1(y, pred, labels)
        acc_ans = float((pred[ans] == y[ans]).mean()) if ans.any() else float('nan')
        print(f"{m['name'][:40]:40s} {acc:6.3f} {f1:8.3f} {ans.mean():9.1%} {acc_ans:8.3f} {np.median(lat):6.1f}")
        out = Path(f"external_eval_{re.sub(r'[^A-Za-z0-9]+', '_', m['name']).strip('_')}.csv")
        with open(out, 'w') as f:
            f.write('path,true,pred,confidence\n')
            for p_, yt, pr, cf in zip(paths, y, pred, conf):
                f.write(f'"{p_}",{classes[yt]},{classes[pr]},{cf:.4f}\n')

if __name__ == '__main__':
    main()
