"""Green computing (GC) pipeline on the SAME model, with an accuracy threshold taken from the base paper.
Stage 0: our model without GC (ResNet-18, trained by train.py, tag stage0_resnet18)
GC-1  : 50% global magnitude pruning + short fine-tuning
GC-2  : pruning again to 75% sparsity + short fine-tuning
GC-3  : INT8 post-training static quantization
After every stage the test accuracy is compared with the threshold (base paper: 85.9% for 12 classes)."""
import json, time, io, gzip, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torch.nn.utils.prune as prune
from sklearn.metrics import accuracy_score, f1_score
from codecarbon import OfflineEmissionsTracker
from models import build

import os, sys
THRESHOLD = 0.859; TEACHER = os.environ.get("TEACHER", "stage0_resnet18"); ALPHA, TEMP = 0.7, 4.0
KD_EPOCHS, FT_EPOCHS = int(os.environ.get("KD_EPOCHS", 60)), int(os.environ.get("FT_EPOCHS", 6))
STUDENT = os.environ.get("STUDENT", "simplecnn")
SMOKE = os.environ.get("SMOKE") == "1"; OUT = "../results/gc_smoke.json" if SMOKE else f"../results/gc_{TEACHER}.json"
torch.set_num_threads(2); torch.manual_seed(42); np.random.seed(42)
d = np.load("../results/dataset.npz"); tj = json.load(open(f"../results/runs/{TEACHER}.json")); mean, std = tj["norm"]
X = torch.tensor((d["X"].astype(np.float32) / 255.0 - mean) / std).unsqueeze(1); y = torch.tensor(d["y"])
Xtr, ytr, Xva, yva, Xte, yte = X[d["train"]], y[d["train"]], X[d["val"]], y[d["val"]], X[d["test"]], y[d["test"]]
if SMOKE: Xtr, ytr = Xtr[:1000], ytr[:1000]
def tracker(): return OfflineEmissionsTracker(country_iso_code="BGD", log_level="error", save_to_file=False, measure_power_secs=5, tracking_mode="process")
def flipv(x, v): return x.flip(3) if v == 1 else x.flip(2) if v == 2 else x.flip(2).flip(3) if v == 3 else x

@torch.no_grad()
def logits(m, Xs, bs=500): m.eval(); return torch.cat([m(Xs[i:i + bs]) for i in range(0, len(Xs), bs)])
def metrics(m, Xs, ys):
    p = logits(m, Xs).argmax(1).numpy(); ys = ys.numpy()
    return dict(acc=accuracy_score(ys, p), macro_f1=f1_score(ys, p, average="macro"),
                bin_acc=accuracy_score(ys != 0, p != 0), bin_f1=f1_score(ys != 0, p != 0),
                per_class_f1=f1_score(ys, p, average=None).tolist(), pred=p.tolist())
def sizes(m):
    b = io.BytesIO(); torch.save(m.state_dict(), b); raw = b.getvalue()
    return len(raw) / 1e6, len(gzip.compress(raw, 9)) / 1e6
def nonzero(m): return int(sum((p != 0).sum().item() for p in m.parameters()))
def latency_ms(m, reps=20 if SMOKE else 300):
    torch.set_num_threads(1); x = Xte[:1]
    with torch.no_grad():
        for _ in range(30): m(x)
        t = time.perf_counter()
        for _ in range(reps): m(x)
    torch.set_num_threads(2); return (time.perf_counter() - t) / reps * 1000
def infer_energy(m, passes=1 if SMOKE else 5):
    tk = tracker(); tk.start(); t = time.perf_counter(); n = 0
    with torch.no_grad():
        for _ in range(passes):
            for i in range(0, len(Xte), 256): m(Xte[i:i + 256]); n += len(Xte[i:i + 256])
    dt = time.perf_counter() - t; tk.stop()
    return n / dt, tk.final_emissions_data.energy_consumed * 3.6e6 / n * 1000   # img/s, J per 1000 images

def augment(xb):
    pad = F.pad(xb, (2, 2, 2, 2), mode="reflect"); dx, dy = np.random.randint(0, 5), np.random.randint(0, 5)
    return pad[:, :, dy:dy + 40, dx:dx + 24]

R = {}
def record(name, m, train_kwh, extra=None, quantized=False):
    r = metrics(m, Xte, yte); thr, jpk = infer_energy(m)
    raw, gz = sizes(m) if not quantized else (None, None)
    if quantized:
        b = io.BytesIO(); torch.jit.save(torch.jit.trace(m, Xte[:1]), b); raw = len(b.getvalue()) / 1e6; gz = len(gzip.compress(b.getvalue(), 9)) / 1e6
    r.update(stage=name, train_energy_kwh=train_kwh, train_co2_kg=train_kwh * 0.69613, latency_ms=latency_ms(m), throughput=thr,
             joule_per_1k=jpk, size_mb=raw, size_gzip_mb=gz, params=sum(p.numel() for p in m.parameters()) if not quantized else R["GC-2"]["params"],
             nonzero_params=nonzero(m) if not quantized else R["GC-2"]["nonzero_params"],
             passes=r["acc"] >= THRESHOLD, **(extra or {}))
    R[name] = r
    print(f"[{name}] acc {r['acc']*100:.2f}% macroF1 {r['macro_f1']*100:.2f}% bin {r['bin_acc']*100:.2f}% | size {raw:.3f} MB (gz {gz:.3f}) | "
          f"lat {r['latency_ms']:.2f} ms | {jpk:.1f} J/1k | train {train_kwh*1000:.2f} Wh | {'PASS' if r['passes'] else 'BELOW'} threshold", flush=True)
    json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in R.items()}, open(OUT, "w"), indent=1)

R_models = {}
# ---------- Stage 0: heavy model, no GC ----------
teacher = build(tj["model"]); teacher.load_state_dict(torch.load(f"../results/runs/{TEACHER}.pt")); teacher.eval()
record("Stage 0", teacher, tj["train_energy_kwh"], dict(train_time_s=tj["train_time_s"], history=tj["history"]))

# ---------- GC-1 and GC-2: magnitude pruning of the SAME model + fine-tuning ----------
def prune_and_finetune(model, amount_total, epochs, lr=5e-4):
    """global L1 unstructured pruning until `amount_total` of conv/linear weights are zero, then fine-tune with CE"""
    m = copy.deepcopy(model)
    targets = [(mod, "weight") for mod in m.modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
    total = sum(mod.weight.numel() for mod, _ in targets)
    # the weights that are already zero are the smallest, so asking for amount_total of all weights
    # keeps the old zeros and removes only the extra ones needed to reach the new sparsity
    prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=int(amount_total * total))
    after = metrics(m, Xte, yte)["acc"]; print(f"  right after pruning to {amount_total:.0%}: test acc {after:.4f}", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(ytr) / 128)); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(ytr)); tl = 0
        for i in range(0, len(ytr), 128):
            idx = perm[i:i + 128]; xb = augment(flipv(Xtr[idx], np.random.randint(4))); yb = ytr[idx]
            loss = F.cross_entropy(m(xb), yb, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tl += loss.item() * len(idx)
        mv = metrics(m, Xva, yva); hist.append(dict(epoch=ep + 1, loss=tl / len(ytr), val_acc=mv["acc"], val_f1=mv["macro_f1"]))
        print(f"  ep {ep+1:02d} loss {tl/len(ytr):.4f} val acc {mv['acc']:.4f} f1 {mv['macro_f1']:.4f}", flush=True)
        if mv["macro_f1"] > best: best = mv["macro_f1"]; best_state = copy.deepcopy(m.state_dict())
    m.load_state_dict(best_state)
    for mod, nm in targets: prune.remove(mod, nm)
    return m, hist, after

for name, amt in [("GC-1", 0.5), ("GC-2", 0.75)]:
    src = teacher if name == "GC-1" else R_models["GC-1"]
    tk = tracker(); tk.start(); t0 = time.time()
    pm, hist, after = prune_and_finetune(src, amt, FT_EPOCHS)
    tk.stop(); R_models[name] = pm
    torch.save(pm.state_dict(), f"../results/runs/{TEACHER}_{name.lower()}.pt") if not SMOKE else None
    record(name, pm, tk.final_emissions_data.energy_consumed, dict(train_time_s=time.time() - t0, history=hist, sparsity=amt, acc_right_after_prune=after))

# ---------- GC-3: INT8 post-training static quantization of the pruned model ----------
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
torch.backends.quantized.engine = "x86"
tk = tracker(); tk.start(); t0 = time.time()
qm = prepare_fx(copy.deepcopy(R_models["GC-2"]).eval(), get_default_qconfig_mapping("x86"), example_inputs=(Xte[:1],))
cal = Xtr[torch.randperm(len(ytr))[:2000]]
with torch.no_grad():
    for i in range(0, 2000, 250): qm(cal[i:i + 250])
qm = convert_fx(qm); tk.stop()
record("GC-3", qm, tk.final_emissions_data.energy_consumed, dict(train_time_s=time.time() - t0), quantized=True)
print("done")
