"""Step 1: load InfraredSolarModules dataset, make stratified 70/15/15 split, save as .npz"""
import json, os, sys, numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

root = sys.argv[1] if len(sys.argv) > 1 else "../data/InfraredSolarModules"
out = sys.argv[2] if len(sys.argv) > 2 else "../results/dataset.npz"
meta = json.load(open(os.path.join(root, "module_metadata.json")))
CLASSES = ["No-Anomaly", "Cell", "Cell-Multi", "Cracking", "Hot-Spot", "Hot-Spot-Multi",
           "Shadowing", "Diode", "Diode-Multi", "Vegetation", "Soiling", "Offline-Module"]
X, y = [], []
for k in sorted(meta, key=int):
    img = Image.open(os.path.join(root, meta[k]["image_filepath"])).convert("L")
    X.append(np.array(img, dtype=np.uint8)); y.append(CLASSES.index(meta[k]["anomaly_class"]))
X, y = np.stack(X), np.array(y)
print("images:", X.shape, "classes:", np.bincount(y))
idx = np.arange(len(y))
tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=42)
va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=42)
np.savez_compressed(out, X=X, y=y, train=tr, val=va, test=te, classes=np.array(CLASSES))
print("train/val/test:", len(tr), len(va), len(te))
