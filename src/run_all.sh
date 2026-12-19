#!/bin/bash
# Runs every experiment of the paper one after another (sequential, so energy numbers do not mix).
cd "$(dirname "$0")"
# preliminary experiment
python3 classical.py
python3 train.py simplecnn --epochs 20
python3 train.py solarlitenet --epochs 20
python3 train.py solarlitenet_noattn --epochs 20
python3 efficiency.py
# heavy path: Stage 0 + GC-1..3
python3 train.py resnet18 --epochs 35 --lr 1e-3 --no-weight --tag stage0_resnet18
TEACHER=stage0_resnet18 python3 gc_pipeline.py
# lite path: Stage 0 + GC-1..3
python3 train.py simplecnn --epochs 35 --no-weight --tag stage0_simplecnn
TEACHER=stage0_simplecnn python3 gc_pipeline.py
# figures and tables
python3 fig_data.py; python3 fig_workflow.py; python3 fig_gc.py
