#!/usr/bin/env python3
"""
Training script for the Cerrado wildfire spread benchmark.

Usage:
    python src/train.py --config configs/wbcedice_aug.yaml

This script implements the training loop used in the paper:
- 5-seed protocol (each seed induces an independent data partition for Cerrado)
- Early stopping on validation F1
- Threshold selection on validation set
- Evaluation on held-out test set
"""
import argparse
import os
import time
import yaml
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# The training loop below is extracted from the benchmark notebook.
# Adapt paths and imports as needed for your environment.

#  Tabela detalhada: 1 linha por (modelo, seed) 
detail_rows = []
for name in MODELS_TO_RUN:
    for seed in SPLIT_SEEDS:
        m = all_seed_results[name][seed]
        detail_rows.append({
            'Modelo': name, 'Seed': seed,
            'F1': m['F1'], 'Precision': m['Precision'], 'Recall': m['Recall'],
            'IoU': m['IoU'], 'AUC-PR': m['AUC-PR'], 'Thr': all_seed_thrs[name][seed],
            'TP': m['TP'], 'FP': m['FP'], 'FN': m['FN'],
        })
df_detail = pd.DataFrame(detail_rows)
print('=== RESULTADOS POR (MODELO, SEED) ===')
print(df_detail.to_string(index=False))
df_detail.to_csv(os.path.join(OUTPUT_DIR, f'results_by_seed_{LOSS_FN}_aug{USE_AUGMENTATION}.csv'), index=False)
print(f'\nSalvo: results_by_seed_{LOSS_FN}_aug{USE_AUGMENTATION}.csv')

