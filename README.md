# Deep Learning-Based Fault Detection in Solar Panels (CSE407 project code)

This folder has all the code, results and figures used in the paper.

## What is inside

| Folder / file | What it is |
|---|---|
| `src/prepare_data.py` | Loads the 20,000 IR images and makes the 70/15/15 split |
| `src/classical.py` | HOG + SVM and Random Forest baselines |
| `src/models.py` | ResNet-18, SimpleCNN and SolarLiteNet |
| `src/train.py` | Trains one model (Stage 0 or preliminary), measures energy with CodeCarbon, tests it |
| `src/gc_pipeline.py` | Green computing pipeline on the same model: GC-1 prune 50%, GC-2 prune 75%, GC-3 INT8, threshold check (85.9%) |
| `src/efficiency.py` | Size, speed and inference energy of the preliminary models |
| `src/fig_data.py`, `src/fig_workflow.py`, `src/fig_gc.py` | All figures and tables |
| `src/run_all.sh` | Runs every experiment in order |
| `results/gc_stage0_resnet18.json`, `results/gc_stage0_simplecnn.json` | Heavy and lite path results for every stage |
| `results/runs/*.json` | Results of every training run (metrics, energy, history) |
| `results/gc_tables.md` | All result tables in one place |
| `figures/` | All figures used in the paper |

Model weight files (.pt) are not included because the ResNet-18 files are about 45 MB each. Running the scripts makes them again.

## How to run it again on a Windows PC (step by step)

1. Install Python 3.11 or newer from python.org. During install, tick **"Add Python to PATH"**.
2. Download the dataset: open https://github.com/RaptorMaps/InfraredSolarModules, click the file
   `2020-02-14_InfraredSolarModules.zip`, then click **Download**. Unzip it. You will get a folder
   `InfraredSolarModules` with `images` and `module_metadata.json` inside.
3. Open this project folder, click on the address bar, type `cmd` and press Enter. A black window opens.
4. Type this and press Enter (it installs the libraries, takes a few minutes):
   ```
   pip install -r requirements.txt
   ```
5. Go into the `src` folder:
   ```
   cd src
   ```
6. Make the data split. Change the path to where you unzipped the dataset:
   ```
   python prepare_data.py "C:\path\to\InfraredSolarModules" ../results/dataset.npz
   ```
7. Run the experiments one by one (each line is one step):
   ```
   python classical.py
   python train.py simplecnn --epochs 20
   python train.py solarlitenet --epochs 20
   python train.py solarlitenet_noattn --epochs 20
   python efficiency.py
   python train.py resnet18 --epochs 35 --lr 1e-3 --no-weight --tag stage0_resnet18
   set TEACHER=stage0_resnet18
   python gc_pipeline.py
   python train.py simplecnn --epochs 35 --no-weight --tag stage0_simplecnn
   set TEACHER=stage0_simplecnn
   python gc_pipeline.py
   python fig_data.py
   python fig_workflow.py
   python fig_gc.py
   ```
   The ResNet-18 line takes about 1 hour on a 2-core CPU. For a quick demo in class, run the lite path only (the SimpleCNN lines), it takes about 15 minutes.

Note: the scripts run on CPU. Numbers can change a little on a different PC, as energy and speed depend on the hardware.
