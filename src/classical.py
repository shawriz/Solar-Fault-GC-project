"""Classical machine-learning baselines: HOG + SVM, and Random Forest on raw pixels."""
import json, time, numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from codecarbon import OfflineEmissionsTracker

d = np.load("../results/dataset.npz"); X, y = d["X"].astype(np.float32) / 255.0, d["y"]
tr, te = d["train"], d["test"]
hogf = np.array([hog(im, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2)) for im in X])
setups = {"hog_svm": (hogf, lambda: SVC(C=10, gamma="scale", class_weight="balanced")),
          "rf_pixels": (X.reshape(len(X), -1), lambda: RandomForestClassifier(300, class_weight="balanced", n_jobs=2, random_state=42))}
for tag, (F, mk) in setups.items():
    sc = StandardScaler().fit(F[tr]); Ftr, Fte = sc.transform(F[tr]), sc.transform(F[te])
    tk = OfflineEmissionsTracker(country_iso_code="BGD", log_level="error", save_to_file=False, measure_power_secs=5, tracking_mode="process")
    tk.start(); t0 = time.time(); clf = mk().fit(Ftr, y[tr]); tt = time.time() - t0; tk.stop(); e = tk.final_emissions_data
    pt, yt = clf.predict(Fte), y[te]; bt, bp = (yt != 0).astype(int), (pt != 0).astype(int)
    res = dict(tag=tag, model=tag, train_time_s=tt, train_energy_kwh=e.energy_consumed, train_co2_kg=e.emissions,
               test_acc=accuracy_score(yt, pt), test_macro_f1=f1_score(yt, pt, average="macro"),
               test_weighted_f1=f1_score(yt, pt, average="weighted"),
               test_macro_precision=precision_score(yt, pt, average="macro", zero_division=0),
               test_macro_recall=recall_score(yt, pt, average="macro"), per_class_f1=f1_score(yt, pt, average=None).tolist(),
               bin_acc=accuracy_score(bt, bp), bin_f1=f1_score(bt, bp), bin_precision=precision_score(bt, bp), bin_recall=recall_score(bt, bp),
               confusion=confusion_matrix(yt, pt).tolist(), n_features=F.shape[1])
    json.dump(res, open(f"../results/runs/{tag}.json", "w"), indent=1)
    print(f"[{tag}] acc {res['test_acc']:.4f} macroF1 {res['test_macro_f1']:.4f} bin acc {res['bin_acc']:.4f} time {tt:.0f}s energy {e.energy_consumed*1000:.2f} Wh")
