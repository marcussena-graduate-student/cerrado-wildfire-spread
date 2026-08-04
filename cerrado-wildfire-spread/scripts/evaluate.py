#!/usr/bin/env python3
"""
Evaluate a saved checkpoint on the test set.

Usage:
    python scripts/evaluate.py --checkpoint path/to/model.pth --config configs/wbcedice_aug.yaml
"""
import argparse
import os
import numpy as np
import torch
import yaml

from src.models import MODEL_REGISTRY
from src.metrics import relaxed_precision_recall, compute_lift


def main():
    parser = argparse.ArgumentParser(description='Evaluate a checkpoint')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    print(f"Evaluating: {args.checkpoint}")
    print(f"Config: {args.config}, seed: {args.seed}")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model_name = os.path.basename(args.checkpoint).split('_seed')[0]
    threshold = ckpt.get('threshold', 0.5)

    # Instantiate model
    n_ch = len(config.get('dataset', {}).get('input_features', range(16)))
    model = MODEL_REGISTRY[model_name](n_ch)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    print(f"Model: {model_name}, threshold: {threshold:.4f}")

    # TODO: Load test data and evaluate
    # See src/data/dataset.py for loading and splitting.
    # After collecting predictions, compute metrics:
    #   from src.metrics import compute_metrics, find_optimal_threshold
    #   probs, labels = collect_probs_labels(model, test_loader)
    #   metrics = compute_metrics(probs, labels, threshold)
    #   print(metrics)

    print("Evaluation pipeline ready. Load test data to complete.")


if __name__ == '__main__':
    main()
