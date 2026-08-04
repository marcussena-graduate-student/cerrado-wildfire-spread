# Cerrado Wildfire Spread — A Regional Benchmark for Next-Day Fire Spread Prediction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

The first deep learning benchmark for next-day wildfire spread prediction in
the Brazilian Cerrado. This repository accompanies the paper *"[TÍTULO DO
PAPER]"* ([venue], [ano]).

## Overview

Wildfire spread prediction has been studied mostly for the contiguous United
States. This benchmark extends the task to tropical savanna, with a regional
dataset of ~31,000 samples (2015–2024) and a controlled evaluation of six
segmentation architectures. Under an identical protocol, we find that next-day
spread in the Cerrado is intrinsically harder to predict than in CONUS, even
after adjusting for its more severe class imbalance.

## Dataset

- **~31,000 samples**, 64×64 km tiles at 1 km resolution
- **16 input channels** (vegetation, terrain, weather, drought, anthropogenic,
  previous-day fire mask) + 1 target (next-day fire mask)
- **2015–2024**, dry season, Brazilian Cerrado biome
- Restricted to tiles with **confirmed frontal propagation**
- Fire source: VIIRS VNP14A1 (Collection 2)

The dataset is archived on Zenodo: **[DOI link]**

Download it with:
```bash
python data/download_data.py
```

## Installation

```bash
git clone https://github.com/USUARIO/cerrado-wildfire-spread.git
cd cerrado-wildfire-spread
pip install -r requirements.txt
```

## Reproducing the benchmark

```bash
# train and evaluate all six architectures under the primary configuration
bash scripts/run_all.sh

# or a single configuration
python src/train.py --config configs/wbcedice_aug.yaml
```

Aggregated metrics are written to `results/`. See
`notebooks/01_reproduce_benchmark.ipynb` for a step-by-step walkthrough.

## Models

Six segmentation architectures: U-Net, Attention U-Net, R2U-Net, WPN,
APAU-Net, and ASUFM. The four leading CNNs are statistically indistinguishable
on this dataset.

## Results (primary configuration: WBCEDice, with augmentation)

| Model     | F1              | AUC-PR          |
|-----------|-----------------|-----------------|
| U-Net     | 0.143 ± 0.007   | 0.067 ± 0.005   |
| AttU-Net  | 0.144 ± 0.005   | 0.067 ± 0.004   |
| WPN       | 0.143 ± 0.007   | 0.067 ± 0.004   |
| APAU-Net  | 0.140 ± 0.006   | 0.065 ± 0.003   |
| R2U-Net   | 0.127 ± 0.007   | 0.057 ± 0.004   |
| ASUFM     | 0.106 ± 0.006   | 0.041 ± 0.003   |

Full results, including spatially-relaxed metrics and the NDWS cross-regime
comparison, are in the paper and under `results/`.

## Data sources and licensing

This dataset is derived from publicly available sources. Please respect the
terms of each:
- VIIRS active fire (NASA, public domain)
- [demais fontes: MODIS, ERA5/GEE, MapBiomas, WorldPop — com seus termos]

Code is released under the MIT License. The derived dataset is released under
CC-BY-4.0. If you use this benchmark, please cite:

```bibtex
@inproceedings{SEU_BIBTEX,
  title     = {...},
  author    = {...},
  booktitle = {...},
  year      = {...}
}
```

## Contact

[Nome], [instituição] — [email]
