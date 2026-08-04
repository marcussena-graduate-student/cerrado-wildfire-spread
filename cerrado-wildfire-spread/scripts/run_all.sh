#!/usr/bin/env bash
# Reproduce all experiments from the paper.
# Requires: dataset downloaded (see data/README.md), GPU with >= 16 GB.
#
# Estimated time: ~48 hours on a single V100 / T4 (4 configs × 6 models × 5 seeds).

set -e

echo "=== Cerrado Wildfire Spread Benchmark — Full Reproduction ==="
echo ""

for config in configs/*.yaml; do
    echo "--- Running: $config ---"
    python src/train.py --config "$config"
    echo ""
done

echo "=== All experiments complete. Results in results/ ==="
