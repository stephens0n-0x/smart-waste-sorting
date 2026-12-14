"""Smart Waste-Sorting Assistant - Gradio web app (CPU only, runs the quantized ONNX model).

Run:  python app/app.py            -> open http://127.0.0.1:7860
Options: --model models/waste_clip_int8.onnx --config models/deploy_config.json --share
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
import gradio as gr

ROOT = Path(__file__).resolve().parent.parent

BIN_ADVICE = {
    'paper':   ('Paper / cardboard bin', 'Clean, dry paper and flattened cardboard. Greasy or food-soiled paper (e.g. a dirty pizza box) goes to general waste.'),
    'plastic': ('Plastic & packaging bin', 'Empty plastic bottles, containers, bags and films. Rinse if dirty.'),
    'metal':   ('Metal packaging (with plastic in most Lithuanian municipalities)', 'Cans, tins, foil, metal lids. Empty them first.'),
    'glass':   ('Glass bin', 'Bottles and jars only. Not window glass, mirrors, ceramics or light bulbs.'),
    'e_waste': ('Special collection - batteries / e-waste', 'Never put batteries in household bins: use the collection boxes in shops or a waste collection site.'),
    'organic': ('Bio / food waste bin', 'Food scraps, peels, coffee grounds. No plastic bags unless they are certified compostable.'),
    'general': ('General (mixed / residual) waste', 'Items that are dirty, mixed-material or not recyclable.'),
    'reject':  ('Not a waste item', 'The photo does not seem to show a waste item. Take a closer photo of one item on a plain background.'),
}
PRETTY = {'e_waste': 'e-waste (battery)', 'general': 'general waste', 'reject': 'not a waste item'}

def preprocess(img: Image.Image, cfg) -> np.ndarray:
    """Identical to the training pipeline: short side -> 256, centre crop 256, resize to 224, [0,1] NCHW."""
    S, out = cfg.get('resize_crop', 256), cfg.get('input_size', 224)
    img = ImageOps.exif_transpose(img).convert('RGB')
    w, h = img.size; r = S / min(w, h)
    img = img.resize((max(S, round(w * r)), max(S, round(h * r))), Image.BILINEAR)
    w, h = img.size; l, t = (w - S) // 2, (h - S) // 2
    img = img.crop((l, t, l + S, t + S)).resize((out, out), Image.BILINEAR)
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]

def build(model_path, cfg_path):
    cfg = json.load(open(cfg_path))
    classes = cfg['classes']
    mdir = Path(cfg_path).parent
    # every model listed in deploy_config.json whose file is present; else the single --model file
    specs = [m for m in cfg.get('models', []) if (mdir / m['file']).exists()] or \
            [dict(name=Path(model_path).stem, file=str(model_path), input_size=cfg['input_size'], threshold=cfg['threshold'])]
    sessions = {m['name']: (ort.InferenceSession(str(mdir / m['file']) if not Path(m['file']).is_absolute() else m['file'],
                                                 providers=['CPUExecutionProvider']), m) for m in specs}

    def predict(img, model_name):
        if img is None:
            return {}, 'Upload a photo first.'
        sess, spec = sessions[model_name]
        thr = float(spec['threshold'])
        t = time.perf_counter()
        probs = sess.run(None, {'image': preprocess(img, dict(cfg, input_size=spec['input_size']))})[0][0]
        ms = (time.perf_counter() - t) * 1000
        top = np.argsort(probs)[::-1][:3]
        scores = {PRETTY.get(classes[i], classes[i]): float(probs[i]) for i in top}
        best, conf = classes[top[0]], float(probs[top[0]])
        if conf < thr:
            msg = (f"### 🤔 I'm not sure\nMy best guess is **{PRETTY.get(best, best)}** but only with {conf:.0%} confidence "
                   f"(threshold {thr:.0%}).\nTry a closer, well-lit photo of a single item, or check the local sorting rules.")
        else:
            bin_name, tip = BIN_ADVICE[best]
            msg = f"### ➡️ {bin_name}\n**{PRETTY.get(best, best)}** - {conf:.0%} confident.\n\n{tip}"
        return scores, msg + f"\n\n<sub>{model_name} · inference {ms:.0f} ms on CPU</sub>"

    with gr.Blocks(title='Smart Waste-Sorting Assistant') as demo:
        gr.Markdown('# ♻️ Smart Waste-Sorting Assistant\nUpload a photo of **one waste item** and get a bin recommendation.')
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type='pil', label='Photo of a waste item', sources=['upload', 'webcam', 'clipboard'])
                choice = gr.Dropdown(list(sessions), value=list(sessions)[0], label='Model')
                btn = gr.Button('Classify', variant='primary')
            with gr.Column():
                top3 = gr.Label(num_top_classes=3, label='Top 3 predictions')
                out = gr.Markdown()
        gr.Markdown(
            '> ⚠️ **About this app.** Student project for Deep Learning (FMISB21502), Vilnius Tech. It is trained on public '
            'photo datasets with 7 waste classes + "not an item", and **it can be wrong** - especially in dim light, '
            'with several items in one photo, or for objects it never saw (e.g. e-waste other than batteries). When it is '
            'unsure it says so. Always follow your municipality\'s sorting rules. Photos are processed locally and not stored.')
        btn.click(predict, [inp, choice], [top3, out]); inp.change(predict, [inp, choice], [top3, out])
        choice.change(predict, [inp, choice], [top3, out])
    return demo

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(ROOT / 'models' / 'waste_clip_int8.onnx'))
    ap.add_argument('--config', default=str(ROOT / 'models' / 'deploy_config.json'))
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--share', action='store_true')
    a = ap.parse_args()
    build(a.model, a.config).launch(server_port=a.port, share=a.share)
