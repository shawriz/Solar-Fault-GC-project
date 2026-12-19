# Prompt for Claude Code

Copy everything below the line and paste it into Claude Code, opened inside an empty project folder on your Windows PC.

---

I am a CSE student (group of four) doing a CSE407 Green Computing research project: **"Deep Learning-Based Fault Detection in Solar Panels for Sustainable Energy Utilization"**. Write the full Python code for the experiments described below. I work natively on Windows 10 (not WSL), in Command Prompt. Keep the code simple and readable, with short comments, and after writing it give me a step-by-step layman walkthrough of exactly what to type to run each part.

## 1. Dataset
- Use the public **InfraredSolarModules** dataset: https://github.com/RaptorMaps/InfraredSolarModules
- The zip `2020-02-14_InfraredSolarModules.zip` contains an `images/` folder and `module_metadata.json` (`{"<id>": {"image_filepath": "images/<id>.jpg", "anomaly_class": "<class>"}}`).
- 20,000 grayscale IR images, each 40 px high × 24 px wide, 12 classes. Use this fixed class order:
  `No-Anomaly, Cell, Cell-Multi, Cracking, Hot-Spot, Hot-Spot-Multi, Shadowing, Diode, Diode-Multi, Vegetation, Soiling, Offline-Module`
- Script `prepare_data.py`: take the dataset folder path as an argument, load all images as uint8 arrays, make a **stratified 70/15/15 train/val/test split with random_state=42** (scikit-learn `train_test_split` twice), save everything to `results/dataset.npz`.

## 2. Preprocessing and augmentation
- Scale pixels to 0..1, then standardise with the mean and std of the **training set only**.
- Training augmentation on the fly: random horizontal flip, random vertical flip, random shift of up to 2 px using reflect padding.

## 3. Models (`models.py`)
- **ResNet-18** (torchvision, `weights=None`, 12 classes): replace `conv1` with a 3×3 conv, stride 1, 1 input channel; keep the max-pool.
- **SimpleCNN** (lite model): conv3×3(1→32)-BN-ReLU, conv(32→32)-BN-ReLU, maxpool, conv(32→64), conv(64→64), maxpool, conv(64→128), maxpool → flatten (128×5×3) → FC 256 → ReLU → dropout 0.3 → FC 12. About 0.63M parameters.
- **SolarLiteNet** (only for the preliminary experiment): stem conv3×3 1→32, then 6 depthwise-separable residual blocks (depthwise 3×3 + pointwise 1×1 + BN, squeeze-and-excitation with reduction 4, skip connection with 1×1 projection when shape changes), widths 48, 64, 96, 128, 160, 192 with strides 1, 2, 1, 2, 1, 2, then global average pool, dropout 0.2, FC 12. About 0.21M parameters.

## 4. Energy tracking
- Use **CodeCarbon** `OfflineEmissionsTracker(country_iso_code="BGD", tracking_mode="process")` around every training run and around inference tests. Save energy (kWh) and CO2 (kg) in the results.
- Run experiments one after another, never at the same time.

## 5. The green computing pipeline (main experiment)
**Threshold = 85.9% 12-class test accuracy**, taken from our base paper: Le et al., "Remote anomaly detection and classification of solar photovoltaic modules based on deep neural network," Sustainable Energy Technologies and Assessments, vol. 48, 101545, 2021 (they report 94% binary and 85.9% 12-class). Also report binary accuracy (No-Anomaly vs all 11 fault classes merged).

Green computing is always applied to the SAME model that was trained in Stage 0 (we never swap to a different architecture). Run the whole pipeline twice, as two paths:
- **Heavy path:** model = ResNet-18
- **Lite path:** model = SimpleCNN

Steps for each path (`gc_pipeline.py`, takes the Stage 0 run name as input):
- **Stage 0 (no green computing):** train the model with cross-entropy (label smoothing 0.05), no class weights, AdamW (weight decay 1e-4), batch 128, OneCycle LR with 20% warm-up (max 1e-3 for ResNet-18, 2e-3 for SimpleCNN), 35 epochs. After each epoch compute validation macro-F1 and keep the best weights. Test it and compare with the threshold (always continue to GC-1).
- **GC-1, pruning 50%:** `torch.nn.utils.prune.global_unstructured` with `L1Unstructured` on all Conv2d and Linear weights so that 50% of them are zero. Fine-tune 6 epochs with cross-entropy, cosine LR starting at 5e-4, same augmentation, keep best validation epoch, then `prune.remove`. If test accuracy < threshold → STOP.
- **GC-2, pruning again to 75%:** take the GC-1 model and prune globally until 75% of the weights are zero (pass `amount = int(0.75 * total_weights)`; the old zeros are the smallest so they stay pruned). Fine-tune 6 epochs the same way. If test accuracy < threshold → STOP and keep GC-1.
- **GC-3, INT8 quantization:** PyTorch FX graph mode post-training static quantization of the GC-2 model (`prepare_fx` / `convert_fx`, `get_default_qconfig_mapping("x86")`, `torch.backends.quantized.engine = "x86"`), calibrate with 2,000 random training images, no retraining. If test accuracy < threshold → STOP and keep GC-2.
- Maximum 3 green computing steps. Print a clear PASS / BELOW line after each stage.

## 6. For every stage record
12-class test accuracy, macro-F1, per-class F1, binary accuracy and F1, confusion matrix, training energy (Wh) and CO2 (g), total parameters, non-zero parameters, model file size (MB) and gzip-compressed size, CPU latency for one image (single thread, 30 warm-up runs, average of 300), throughput and inference energy in joules per 1,000 images (5 passes over the test set, batch 256), and PASS/BELOW threshold. Save all of this to `results/gc_<stage0 run name>.json` (one file per path).

## 7. Extra baselines (preliminary experiment)
- `classical.py`: HOG (skimage, 9 orientations, 4×4 px per cell, 2×2 cells per block) + SVM (RBF, C=10, balanced class weights); Random Forest (300 trees, balanced) on raw pixels. Track energy with CodeCarbon too.
- `train.py`: a general training script (model name, epochs, lr, `--no-weight`, `--no-aug`, `--tag`) used to train SimpleCNN, SolarLiteNet and SolarLiteNet without SE for 20 epochs with class-balanced cross-entropy (weights ∝ 1/sqrt(class count), normalised to mean 1).

## 8. Figures (`make_figures.py`, matplotlib, 200 dpi PNG in `figures/`)
1. Workflow diagram of Stage 0 → GC-1 → GC-2 → GC-3 with the threshold checks.
2. One sample image per class (inferno colormap).
3. Class distribution bar chart.
4. Before/after bar charts per stage for BOTH paths side by side: accuracy (with a dashed red line at 85.9%), gzip model size, inference energy per 1,000 images, CPU latency.
5. Validation accuracy curves of Stage 0 for both paths.
6. Per-class F1 of Stage 0 vs the final green model (heavy path).
7. Normalised confusion matrix of the final green model.

## 9. Also
- A `requirements.txt` (torch, torchvision, scikit-learn, scikit-image, codecarbon, matplotlib, numpy, pillow).
- A `run_all.bat` that runs every step in order.
- Use the GPU automatically if CUDA is available, but quantization (GC-3) and latency tests must run on CPU.
- After writing the code, explain to me in simple steps: how to install Python packages, where to put the dataset, which command to type for each step, and where to find the results and figures.
