
# Yenagoa Urban Expansion and Environmental Modelling

## Project Overview

This project investigates land-use and land-cover dynamics,
urban expansion and spatial environmental patterns in
Yenagoa, Bayelsa State, Nigeria.

It integrates land-cover change modelling, remote sensing,
geostatistics, spatial statistics and spatial regression.

## Research Objectives

1. Analyse land-cover changes between 2000, 2010 and 2020.
2. Identify major land-cover transitions and urban expansion.
3. Model transition potentials and future 2030 scenarios.
4. Investigate spatial autocorrelation and environmental patterns.
5. Compare spatial interpolation methods.
6. Evaluate global and geographically varying relationships.
7. Produce reproducible maps, figures, tables and reports.

## Study Area

Yenagoa, Bayelsa State, Nigeria.

## Main Technologies

- Python
- QGIS
- GDAL
- GeoPandas
- Rasterio
- Scikit-learn
- PySAL
- JupyterLab

## Project Structure

- data/: research datasets
- notebooks/: interactive analysis
- src/: reusable Python scripts
- outputs/: maps, figures and tables
- qgis/: QGIS project files
- reports/: research reports
- docs/: methodology and documentation

## Reproducibility

All analytical steps will be documented.
Original datasets will be preserved separately
from processed data.

## Status

Phase 1: Project setup.
Phase 2: Data acquisition and preparation.


## Project Visual Results

### Study Area
![Yenagoa Study Area](reports/screenshots/01_yenagoa_lga_boundary.png)

### Historical Land Cover Classification

| 2000 | 2010 | 2020 |
|---|---|---|
| ![2000](outputs/maps/05_yenagoa_landcover_2000.png) | ![2010](outputs/maps/06_yenagoa_landcover_2010.png) | ![2020](outputs/maps/07_yenagoa_landcover_2020.png) |

### Land-Cover Change (2000–2020)
![Land Cover Change](outputs/maps/08_yenagoa_change_2000_2020.png)

### 2030 Land-Cover Projection
![2030 Projection](outputs/maps/12_landcover_projection_2030.png)

### Spatial Clustering Analysis
![Built-up LISA Clusters](outputs/maps/13_lisa_builtup_clusters_2020.png)
