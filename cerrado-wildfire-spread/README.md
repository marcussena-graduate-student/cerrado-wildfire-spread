# Cerrado Wildfire Spread — A Regional Benchmark for Next-Day Fire Spread Prediction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21798260.svg)](https://doi.org/10.5281/zenodo.21798260)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

The first deep learning benchmark for next-day wildfire spread prediction in
the Brazilian Cerrado. This repository accompanies the paper *"Wildfire Spread Prediction in the Brazilian Cerrado:
A Regional Benchmark with Deep Learning
Architectures"* (Rio de Janeiro, 2026).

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

The dataset is archived on Zenodo: **https://zenodo.org/records/21798260**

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

This dataset is derived from publicly available remote-sensing products.
The derived dataset is released under CC-BY-4.0 (see LICENSE-DATA).
Users must provide attribution to the original data sources:

- **Fire detections:** VIIRS VNP14A1 V002 (NASA, public domain).
  Giglio, L. (2023). doi:10.5067/VIIRS/VNP14A1.002
- **Vegetation indices (NDVI, EVI):** MODIS MOD13A2 V061 (NASA, public domain).
  Didan, K. (2021). doi:10.5067/MODIS/MOD13A2.061
- **Surface temperature (LST):** MODIS MOD11A1 (NASA, public domain).
- **Terrain (elevation, slope, aspect):** NASA SRTM V3 (public domain).
  Farr, T.G. et al. (2007). Rev. Geophys., 45.
- **Weather (temperature, wind, humidity, precipitation):** ERA5 reanalysis
  (Copernicus Climate Change Service). Generated using Copernicus Climate
  Change Service information (2024). Hersbach, H. et al. (2020). QJRMS.
- **Drought index (PDSI):** TerraClimate (CC0, public domain).
  Abatzoglou, J.T. et al. (2018). Scientific Data, 5, 170191.
- **Population density:** WorldPop (CC-BY-4.0).
  WorldPop & CIESIN (2018). doi:10.5258/SOTON/WP00675

```bibtex
@inproceedings{SEU_BIBTEX,
  title     = {...},
  author    = {...},
  booktitle = {...},
  year      = {...}
}
```

## Contact

Marcus V. Lima Sena, Instituto Militar de Engenharia — marcus.sena@ime.eb.br
