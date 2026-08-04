# Dataset

The Cerrado wildfire spread dataset (~31,000 samples) is too large for Git.
It is archived on Zenodo with a persistent DOI.

## Download

```bash
python download_data.py
```

Or manually from: https://doi.org/10.5281/zenodo.XXXXXXX

## Format

Each sample is a `.npz` file containing:
- **Input channels (16):** NDVI, EVI, NBR, elevation, slope, aspect,
  temperature_min, temperature_max, wind_speed, wind_direction, sph,
  precipitation, LST_day, PDSI, world_pop, PrevFireMask
- **Target (1):** FireMask (next-day fire mask, including persistence)
- **Metadata:** centroid coordinates, date, propagation metrics

## Splits

- Train: 25,050 samples (80%)
- Validation: 3,042 samples (10%)
- Test: 3,203 samples (10%)

Splits are temporal and group-aware (all tiles from the same day are in the
same partition). Each seed induces an independent partition; the five seeds
used in the paper are 7, 42, 123, 2024, 31415.

## Statistics

- Fire-pixel prevalence: 0.343% (train: 0.346%)
- Resolution: 64×64 km at 1 km/pixel
- Period: 2015–2024, dry season (May–October)
- Biome: Brazilian Cerrado (IBGE polygon, 99.0% of tile centroids within)
