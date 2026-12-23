import os
import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
import matplotlib.pyplot as plt

from shapely.geometry import box
from libpysal.weights import Queen
from esda.moran import Moran, Moran_Local

# --------------------------------------------------
# 1. FILE PATHS AND SETTINGS
# --------------------------------------------------

RASTER = "data/processed/landcover/yenagoa_lulc_reclass_2020.tif"
OUTPUT_TABLES = "outputs/tables"
OUTPUT_MAPS = "outputs/maps"
OUTPUT_SPATIAL = "data/processed/spatial"

os.makedirs(OUTPUT_TABLES, exist_ok=True)
os.makedirs(OUTPUT_MAPS, exist_ok=True)
os.makedirs(OUTPUT_SPATIAL, exist_ok=True)

# Reclassified land-cover codes
VEGETATION = 2
BUILT_UP = 4

# Aggregate 17 x 17 pixels.
# At 30 m resolution this is approximately 510 m.
BLOCK_SIZE = 17

# --------------------------------------------------
# 2. READ RASTER
# --------------------------------------------------

with rasterio.open(RASTER) as src:
    raster = src.read(1)
    transform = src.transform
    crs = src.crs
    nodata = src.nodata

print("Raster loaded:", raster.shape)
print("CRS:", crs)

if crs is None or not crs.is_projected:
    raise ValueError("A projected raster CRS is required.")

# --------------------------------------------------
# 3. AGGREGATE INTO GRID CELLS
# --------------------------------------------------

records = []
geometries = []

rows, cols = raster.shape

for row in range(0, rows, BLOCK_SIZE):
    for col in range(0, cols, BLOCK_SIZE):

        block = raster[
            row:min(row + BLOCK_SIZE, rows),
            col:min(col + BLOCK_SIZE, cols)
        ]

        valid = np.ones(block.shape, dtype=bool)

        if nodata is not None:
            valid &= block != nodata

        valid &= block != 0

        total = int(valid.sum())

        if total == 0:
            continue

        built_count = int(np.sum((block == BUILT_UP) & valid))
        vegetation_count = int(np.sum((block == VEGETATION) & valid))

        built_prop = built_count / total
        vegetation_prop = vegetation_count / total

        # Pixel coordinates to map coordinates
        x1, y1 = transform * (col, row)
        x2, y2 = transform * (
            min(col + BLOCK_SIZE, cols),
            min(row + BLOCK_SIZE, rows)
        )

        polygon = box(
            min(x1, x2), min(y1, y2),
            max(x1, x2), max(y1, y2)
        )

        records.append({
            "built_prop": built_prop,
            "vegetation_prop": vegetation_prop,
            "valid_pixels": total
        })

        geometries.append(polygon)

grid = gpd.GeoDataFrame(
    records,
    geometry=geometries,
    crs=crs
)

# Retain cells with at least 50% of a full block's pixels.
minimum_pixels = (BLOCK_SIZE * BLOCK_SIZE) * 0.5
grid = grid[grid["valid_pixels"] >= minimum_pixels].copy()
grid.reset_index(drop=True, inplace=True)

print("\nGRID SUMMARY")
print("Grid cells:", len(grid))
print("Mean built-up proportion:", round(grid["built_prop"].mean(), 4))
print("Mean vegetation proportion:", round(grid["vegetation_prop"].mean(), 4))

if len(grid) < 20:
    raise ValueError("Too few valid grid cells for spatial analysis.")

# --------------------------------------------------
# 4. SPATIAL WEIGHTS
# --------------------------------------------------

print("\nBuilding Queen contiguity spatial weights...")

weights = Queen.from_dataframe(grid)
weights.transform = "R"

if len(weights.islands) > 0:
    raise ValueError(
        f"Spatial grid contains isolated cells: {weights.islands}. "
        "Check the raster grid before proceeding."
    )

# --------------------------------------------------
# 5. GLOBAL MORAN'S I
# --------------------------------------------------

print("\nGLOBAL MORAN'S I")

np.random.seed(42)

built_moran = Moran(
    grid["built_prop"].to_numpy(),
    weights,
    permutations=999
)

vegetation_moran = Moran(
    grid["vegetation_prop"].to_numpy(),
    weights,
    permutations=999
)

print(
    f"Built-up: I={built_moran.I:.4f}, "
    f"p-value={built_moran.p_sim:.4f}, "
    f"z-score={built_moran.z_sim:.4f}"
)

print(
    f"Vegetation: I={vegetation_moran.I:.4f}, "
    f"p-value={vegetation_moran.p_sim:.4f}, "
    f"z-score={vegetation_moran.z_sim:.4f}"
)

global_results = pd.DataFrame([
    {
        "variable": "Built-up proportion",
        "morans_I": built_moran.I,
        "z_score": built_moran.z_sim,
        "p_value": built_moran.p_sim
    },
    {
        "variable": "Vegetation proportion",
        "morans_I": vegetation_moran.I,
        "z_score": vegetation_moran.z_sim,
        "p_value": vegetation_moran.p_sim
    }
])

global_results.to_csv(
    f"{OUTPUT_TABLES}/global_morans_i.csv",
    index=False
)

# --------------------------------------------------
# 6. LOCAL MORAN'S I (LISA)
# --------------------------------------------------

print("\nLOCAL MORAN'S I (LISA)")

local = Moran_Local(
    grid["built_prop"].to_numpy(),
    weights,
    permutations=999,
    seed=42
)

grid["local_I"] = local.Is
grid["local_p"] = local.p_sim
grid["cluster_code"] = local.q

# Significant clusters at the 5% level
grid["cluster"] = "Not significant"

significant = grid["local_p"] < 0.05

cluster_names = {
    1: "High-High",
    2: "Low-High",
    3: "Low-Low",
    4: "High-Low"
}

for code, name in cluster_names.items():
    grid.loc[
        significant & (grid["cluster_code"] == code),
        "cluster"
    ] = name

print(grid["cluster"].value_counts().to_string())

# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

grid.to_file(
    f"{OUTPUT_SPATIAL}/yenagoa_lisa_2020.gpkg",
    driver="GPKG"
)

grid.drop(columns="geometry").to_csv(
    f"{OUTPUT_TABLES}/lisa_cluster_results_2020.csv",
    index=False
)

# --------------------------------------------------
# 8. CREATE ONE LISA MAP
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 9))

colors = {
    "High-High": "#d7191c",
    "Low-High": "#fdae61",
    "Low-Low": "#2c7bb6",
    "High-Low": "#abd9e9",
    "Not significant": "#eeeeee"
}

for category, color in colors.items():
    subset = grid[grid["cluster"] == category]

    if len(subset) > 0:
        subset.plot(
            ax=ax,
            color=color,
            edgecolor="none",
            label=category
        )

ax.set_title(
    "Local Moran's I (LISA): Built-up Land Clusters, 2020",
    fontsize=13
)
ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")
ax.legend(title="Spatial cluster", loc="best")
ax.set_aspect("equal")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_MAPS}/13_lisa_builtup_clusters_2020.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nSPATIAL ANALYSIS COMPLETED")
print("Global Moran's I: outputs/tables/global_morans_i.csv")
print("LISA results: outputs/tables/lisa_cluster_results_2020.csv")
print("Spatial grid: data/processed/spatial/yenagoa_lisa_2020.gpkg")
print("LISA map: outputs/maps/13_lisa_builtup_clusters_2020.png")
