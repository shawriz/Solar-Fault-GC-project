"""Step 2: train one deep model, track energy with CodeCarbon, evaluate on the test set.
usage: python train.py <model> [--epochs 20] [--seed 42] [--no-weight] [--no-aug] [--tag name]"""
import argparse, json, time, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from codecarbon import OfflineEmissionsTracker
from models import build

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("--epochs", type=int, default=20); p.add_argument("--seed", type=int, default=42)
p.add_argument("--bs", type=int, default=128); p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--no-weight", action="store_true"); p.add_argument("--no-aug", action="store_true")
p.add_argument("--tag", default=None); p.add_argument("--data", default="../results/dataset.npz")
a = p.parse_args(); tag = a.tag or a.model
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(2)
os.makedirs("../results/runs", exist_ok=True)

# ----- data -----
d = np.load(a.data); X = d["X"].astype(np.float32) / 255.0; y = d["y"]
mean, std = X[d["train"]].mean(), X[d["train"]].std()
X = torch.tensor((X - mean) / std).unsqueeze(1); y = torch.tensor(y)
Xtr, ytr, Xva, yva, Xte, yte = X[d["train"]], y[d["train"]], X[d["val"]], y[d["val"]], X[d["test"]], y[d["test"]]
n_cls = 12

def augment(xb):
    """random horizontal/vertical flip + random shift up to 2 px (reflect padding)"""
    B = xb.size(0)
    m = torch.rand(B) < 0.5; xb[m] = xb[m].flip(3)
    m = torch.rand(B) < 0.5; xb[m] = xb[m].flip(2)
    pad = F.pad(xb, (2, 2, 2, 2), mode="reflect")
    dx, dy = np.random.randint(0, 5), np.random.randint(0, 5)
    return pad[:, :, dy:dy + 40, dx:dx + 24]

# class-balanced weights (inverse square-root frequency, normalised to mean 1)
cnt = torch.bincount(ytr, minlength=n_cls).float()
w = (1.0 / cnt.sqrt()); w = w / w.mean()
crit = nn.CrossEntropyLoss(weight=None if a.no_weight else w, label_smoothing=0.05)

model = build(a.model.replace("_noweight", "").replace("_noaug", ""))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
steps = a.epochs * int(np.ceil(len(ytr) / a.bs))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.2)

@torch.no_grad()
def predict(m, Xs, bs=512):
    m.eval(); return torch.cat([m(Xs[i:i + bs]).argmax(1) for i in range(0, len(Xs), bs)])

hist, best_f1, best_state = [], -1, None
tracker = OfflineEmissionsTracker(country_iso_code="BGD", log_level="error", save_to_file=False,
                                  measure_power_secs=5, tracking_mode="process")
tracker.start(); t0 = time.time()
for ep in range(a.epochs):
    model.train(); perm = torch.randperm(len(ytr)); tl, tc = 0.0, 0
    for i in range(0, len(ytr), a.bs):
        idx = perm[i:i + a.bs]; xb, yb = Xtr[idx].clone(), ytr[idx]
        if not a.no_aug: xb = augment(xb)
        opt.zero_grad(); out = model(xb); loss = crit(out, yb); loss.backward(); opt.step(); sched.step()
        tl += loss.item() * len(idx); tc += (out.argmax(1) == yb).sum().item()
    pv = predict(model, Xva); vf1 = f1_score(yva, pv, average="macro"); vacc = accuracy_score(yva, pv)
    with torch.no_grad(): vloss = crit(model(Xva), yva).item()
    hist.append(dict(epoch=ep + 1, train_loss=tl / len(ytr), train_acc=tc / len(ytr), val_loss=vloss, val_acc=vacc, val_f1=vf1))
    if vf1 > best_f1: best_f1 = vf1; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"[{tag}] ep {ep+1:02d} loss {tl/len(ytr):.4f} acc {tc/len(ytr):.4f} | val acc {vacc:.4f} f1 {vf1:.4f} | {time.time()-t0:.0f}s", flush=True)
train_time = time.time() - t0; tracker.stop(); e = tracker.final_emissions_data

model.load_state_dict(best_state); torch.save(best_state, f"../results/runs/{tag}.pt")
pt = predict(model, Xte).numpy(); yt = yte.numpy()
bin_t, bin_p = (yt != 0).astype(int), (pt != 0).astype(int)   # anomaly (1) vs no-anomaly (0)
res = dict(tag=tag, model=a.model, seed=a.seed, epochs=a.epochs, class_weight=not a.no_weight, augment=not a.no_aug,
           params=sum(x.numel() for x in model.parameters()), train_time_s=train_time,
           train_energy_kwh=e.energy_consumed, train_co2_kg=e.emissions, best_val_f1=best_f1,
           test_acc=accuracy_score(yt, pt), test_macro_f1=f1_score(yt, pt, average="macro"),
           test_weighted_f1=f1_score(yt, pt, average="weighted"),
           test_macro_precision=precision_score(yt, pt, average="macro", zero_division=0),
           test_macro_recall=recall_score(yt, pt, average="macro"),
           per_class_f1=f1_score(yt, pt, average=None).tolist(),
           bin_acc=accuracy_score(bin_t, bin_p), bin_f1=f1_score(bin_t, bin_p),
           bin_precision=precision_score(bin_t, bin_p), bin_recall=recall_score(bin_t, bin_p),
           confusion=confusion_matrix(yt, pt).tolist(), history=hist, norm=[float(mean), float(std)])
json.dump(res, open(f"../results/runs/{tag}.json", "w"), indent=1)
print(f"[{tag}] TEST acc {res['test_acc']:.4f} macroF1 {res['test_macro_f1']:.4f} | binary acc {res['bin_acc']:.4f} | "
      f"energy {e.energy_consumed*1000:.2f} Wh, CO2 {e.emissions*1000:.2f} g, time {train_time/60:.1f} min")
