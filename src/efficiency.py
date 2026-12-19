"""Step 3: efficiency of each trained model on CPU: size, MACs, latency, throughput, inference energy.
Also INT8 post-training static quantization of the lightweight models."""
import json, os, time, copy, io, numpy as np, torch
from torch.utils.flop_counter import FlopCounterMode
from sklearn.metrics import accuracy_score, f1_score
from codecarbon import OfflineEmissionsTracker
from models import build

torch.set_num_threads(2); torch.manual_seed(0)
d = np.load("../results/dataset.npz"); X = d["X"].astype(np.float32) / 255.0; y = d["y"]
runs = ["simplecnn", "solarlitenet", "solarlitenet_noattn"]
out = {}

def size_mb(m):
    b = io.BytesIO(); torch.save(m.state_dict(), b); return b.getbuffer().nbytes / 1e6

def evaluate(m, Xt, yt):
    with torch.no_grad(): p = torch.cat([m(Xt[i:i+500]).argmax(1) for i in range(0, len(Xt), 500)]).numpy()
    return accuracy_score(yt, p), f1_score(yt, p, average="macro"), p

def latency_ms(m, x1, reps=300):
    torch.set_num_threads(1)
    with torch.no_grad():
        for _ in range(30): m(x1)
        t = time.perf_counter()
        for _ in range(reps): m(x1)
        r = (time.perf_counter() - t) / reps * 1000
    torch.set_num_threads(2); return r

def throughput_and_energy(m, Xt, passes=5):
    tk = OfflineEmissionsTracker(country_iso_code="BGD", log_level="error", save_to_file=False, measure_power_secs=1, tracking_mode="process")
    tk.start(); t = time.perf_counter(); n = 0
    with torch.no_grad():
        for _ in range(passes):
            for i in range(0, len(Xt), 256): m(Xt[i:i+256]); n += len(Xt[i:i+256])
    dt = time.perf_counter() - t; tk.stop(); e = tk.final_emissions_data.energy_consumed
    return n / dt, e / n * 1000 * 3.6e6   # images/s, joules per 1000 images

for tag in runs:
    r = json.load(open(f"../results/runs/{tag}.json")); mean, std = r["norm"]
    Xn = torch.tensor((X - mean) / std).unsqueeze(1); Xt, yt = Xn[d["test"]], y[d["test"]]
    m = build(r["model"]); m.load_state_dict(torch.load(f"../results/runs/{tag}.pt")); m.eval()
    with FlopCounterMode(display=False) as fc: m(Xt[:1])
    acc, f1, _ = evaluate(m, Xt, yt)
    thr, jpk = throughput_and_energy(m, Xt)
    out[tag] = dict(params=sum(p.numel() for p in m.parameters()), macs_m=fc.get_total_flops() / 2e6, size_mb=size_mb(m),
                    latency_ms=latency_ms(m, Xt[:1]), throughput=thr, joule_per_1k=jpk, acc=acc, f1=f1)
    print(tag, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[tag].items()}, flush=True)

    if False:     # INT8 post-training static quantization (FX graph mode)
        from torch.ao.quantization import get_default_qconfig_mapping
        from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
        torch.backends.quantized.engine = "x86"
        qm = prepare_fx(copy.deepcopy(m), get_default_qconfig_mapping("x86"), example_inputs=(Xt[:1],))
        Xcal = Xn[d["train"]][torch.randperm(len(d["train"]))[:2000]]
        with torch.no_grad():
            for i in range(0, 2000, 250): qm(Xcal[i:i+250])
        qm = convert_fx(qm)
        qacc, qf1, _ = evaluate(qm, Xt, yt); qthr, qjpk = throughput_and_energy(qm, Xt)
        b = io.BytesIO(); torch.jit.save(torch.jit.trace(qm, Xt[:1]), b)
        b2 = io.BytesIO(); torch.jit.save(torch.jit.trace(m, Xt[:1]), b2)
        out[tag + "_int8"] = dict(params=out[tag]["params"], macs_m=out[tag]["macs_m"], size_mb=b.getbuffer().nbytes / 1e6,
                                  fp32_script_mb=b2.getbuffer().nbytes / 1e6, latency_ms=latency_ms(qm, Xt[:1]),
                                  throughput=qthr, joule_per_1k=qjpk, acc=qacc, f1=qf1)
        print(tag + "_int8", {k: round(v, 4) if isinstance(v, float) else v for k, v in out[tag + "_int8"].items()}, flush=True)
json.dump(out, open("../results/efficiency.json", "w"), indent=1)
