"""Create a tiny fake dataset with the same folder layout as the real Kaggle inputs (for SMOKE=1 runs)."""
import numpy as np, os, sys
BASE = sys.argv[1] if len(sys.argv) > 1 else '/tmp/fake'
from PIL import Image
rng=np.random.default_rng(0)
root=f'{BASE}/garbage-classification-v2/garbage-dataset'
for c in ['battery','biological','cardboard','clothes','glass','metal','paper','plastic','shoes','trash']:
    os.makedirs(f'{root}/{c}',exist_ok=True)
    for i in range(60):
        Image.fromarray(rng.integers(0,255,(80,90,3),dtype=np.uint8)).save(f'{root}/{c}/{c}{i}.jpg')
# exact dup, cross-class conflict, corrupt, tiny
import shutil
shutil.copy(f'{root}/metal/metal0.jpg', f'{root}/metal/metal_dup.jpg')
shutil.copy(f'{root}/plastic/plastic0.jpg', f'{root}/trash/conflict.jpg')
open(f'{root}/paper/broken.jpg','wb').write(b'notanimage')
Image.fromarray(np.zeros((20,20,3),np.uint8)).save(f'{root}/paper/tiny.jpg')
for s in ['seg_train/seg_train','seg_test/seg_test']:
    for c in ['buildings','forest','glacier','mountain','sea','street']:
        os.makedirs(f'{BASE}/intel-image-classification/{s}/{c}',exist_ok=True)
        for i in range(15):
            Image.fromarray(rng.integers(0,255,(150,150,3),dtype=np.uint8)).save(f'{BASE}/intel-image-classification/{s}/{c}/{i}.jpg')
os.makedirs(f'{BASE}/intel-image-classification/seg_pred/seg_pred',exist_ok=True)
Image.fromarray(rng.integers(0,255,(150,150,3),dtype=np.uint8)).save(f'{BASE}/intel-image-classification/seg_pred/seg_pred/x.jpg')
