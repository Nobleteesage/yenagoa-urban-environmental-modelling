from pathlib import Path
import csv
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# ------------------------------------------------------------
# 1. Project folders and input files
# ------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "raw" / "landcover"
PROCESSED_DIR = ROOT / "data" / "processed" / "landcover"
MAP_DIR = ROOT / "outputs" / "maps"
TABLE_DIR = ROOT / "outputs" / "tables"

for folder in [PROCESSED_DIR, MAP_DIR, TABLE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

FILES = {
    2000: INPUT_DIR / "yenagoa_lulc_2000.tif",
    2010: INPUT_DIR / "yenagoa_lulc_2010.tif",
    2020: INPUT_DIR / "yenagoa_lulc_2020.tif",
}

# ------------------------------------------------------------
# 2. Broad land-cover classes
# ------------------------------------------------------------
# Project class codes:
# 1 = Cropland
# 2 = Vegetation (forest, shrubland, grassland, sparse vegetation)
# 3 = Wetland (swamp, marsh, flooded flat, mangrove, etc.)
# 4 = Built-up / impervious surfaces
# 5 = Bare land
# 6 = Water
# 0 = NoData / unclassified

CLASS_NAMES = {
    1: "Cropland",
    2: "Vegetation",
    3: "Wetland",
    4: "Built-up",
    5: "Bare land",
    6: "Water",
}

CLASS_COLORS = [
    "#f2d16b",  # Cropland
    "#27823b",  # Vegetation
    "#55b6a5",  # Wetland
    "#d94b3d",  # Built-up
    "#c8b49a",  # Bare land
    "#2878b5",  # Water
]

# Original GLC_FCS30D codes grouped into project classes.
RECLASS_GROUPS = {
    1: [10, 11, 12, 20],
    2: [
        51, 52, 61, 62, 71, 72, 81, 82, 91, 92,
        120, 121, 122, 130, 140, 150, 152, 153
    ],
    3: [181, 182, 183, 184, 185, 186, 187],
    4: [190],
    5: [200, 201, 202],
    6: [210],
}

def reclassify(array):
    """Convert original GLC_FCS30D codes into six project classes."""
    result = np.zeros(array.shape, dtype=np.uint8)
    for new_code, old_codes in RECLASS_GROUPS.items():
        result[np.isin(array, old_codes)] = new_code
    return result

# ------------------------------------------------------------
# 3. Read images and use the 2020 raster as the reference grid
# ------------------------------------------------------------
for year, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {year} raster: {path}\n"
            "Check that all three downloaded GeoTIFFs are in "
            "data/raw/landcover/ and have the expected filenames."
        )

with rasterio.open(FILES[2020]) as ref:
    reference_profile = ref.profile.copy()
    reference_transform = ref.transform
    reference_crs = ref.crs
    height = ref.height
    width = ref.width
    pixel_area_km2 = abs(
        ref.transform.a * ref.transform.e -
        ref.transform.b * ref.transform.d
    ) / 1_000_000

if reference_crs is None:
    raise ValueError("The 2020 raster has no CRS information.")

print("REFERENCE GRID")
print("------------------------------")
print("CRS:", reference_crs)
print("Dimensions:", width, "columns x", height, "rows")
print("Pixel area (km2):", pixel_area_km2)

classified = {}

for year, path in FILES.items():
    with rasterio.open(path) as src:
        source = src.read(1)
        source_nodata = src.nodata

        # Use nearest-neighbour resampling to preserve category codes.
        aligned = np.zeros((height, width), dtype=source.dtype)

        reproject(
            source=source,
            destination=aligned,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=source_nodata,
            dst_transform=reference_transform,
            dst_crs=reference_crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )

        # Remove fill values and any unrecognised category codes.
        result = reclassify(aligned)

        # Save the classified raster.
        output_path = PROCESSED_DIR / f"yenagoa_lulc_reclass_{year}.tif"
        profile = reference_profile.copy()
        profile.update(
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="uint8",
            nodata=0,
            compress="lzw",
        )

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(result, 1)

        classified[year] = result

        valid_pixels = int(np.count_nonzero(result))
        print(f"{year}: {valid_pixels:,} classified pixels")
        print(f"Saved: {output_path}")

# ------------------------------------------------------------
# 4. Calculate area statistics for each year
# ------------------------------------------------------------
area_rows = []

for year, array in classified.items():
    total_valid_area = np.count_nonzero(array) * pixel_area_km2

    for code, name in CLASS_NAMES.items():
        count = int(np.count_nonzero(array == code))
        area_km2 = count * pixel_area_km2
        percentage = (
            (area_km2 / total_valid_area) * 100
            if total_valid_area > 0 else 0
        )

        area_rows.append({
            "year": year,
            "class_code": code,
            "land_cover_class": name,
            "pixel_count": count,
            "area_km2": area_km2,
            "percentage": percentage,
        })

with open(TABLE_DIR / "landcover_area_statistics.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=area_rows[0].keys())
    writer.writeheader()
    writer.writerows(area_rows)

# ------------------------------------------------------------
# 5. Calculate transition matrices
# ------------------------------------------------------------
for start_year, end_year in [(2000, 2010), (2010, 2020), (2000, 2020)]:
    old = classified[start_year]
    new = classified[end_year]

    valid = (old > 0) & (new > 0)
    matrix = np.zeros((6, 6), dtype=np.int64)

    for old_code in range(1, 7):
        for new_code in range(1, 7):
            matrix[old_code - 1, new_code - 1] = np.count_nonzero(
                valid & (old == old_code) & (new == new_code)
            )

    csv_path = TABLE_DIR / f"transition_matrix_{start_year}_{end_year}.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["From / To"] + list(CLASS_NAMES.values()))

        for i, class_name in enumerate(CLASS_NAMES.values()):
            areas = matrix[i, :] * pixel_area_km2
            writer.writerow([class_name] + [round(x, 4) for x in areas])

    print(f"Saved transition matrix: {csv_path}")

# ------------------------------------------------------------
# 6. Create land-cover maps
# ------------------------------------------------------------
cmap = ListedColormap(CLASS_COLORS)
norm = BoundaryNorm(np.arange(0.5, 7.5, 1), cmap.N)

for year, array in classified.items():
    fig, ax = plt.subplots(figsize=(9, 8))

    display_array = np.ma.masked_where(array == 0, array)
    ax.imshow(display_array, cmap=cmap, norm=norm, interpolation="nearest")

    ax.set_title(f"Yenagoa Land Cover Classification — {year}")
    ax.set_xlabel("Raster columns")
    ax.set_ylabel("Raster rows")

    handles = [
        plt.Line2D(
            [0], [0],
            marker="s",
            linestyle="",
            markersize=9,
            markerfacecolor=CLASS_COLORS[code - 1],
            markeredgecolor="black",
            label=name,
        )
        for code, name in CLASS_NAMES.items()
    ]

    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()

    output_path = MAP_DIR / f"yenagoa_landcover_{year}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved map: {output_path}")

# ------------------------------------------------------------
# 7. Create a change map for 2000 to 2020
# ------------------------------------------------------------
old = classified[2000]
new = classified[2020]
valid = (old > 0) & (new > 0)

change = np.zeros(old.shape, dtype=np.uint8)
change[valid & (old == new)] = 1
change[valid & (old != new)] = 2

fig, ax = plt.subplots(figsize=(9, 8))
change_cmap = ListedColormap(["#ffffff", "#70a86b", "#d94b3d"])
change_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3)

display_change = np.ma.masked_where(change == 0, change)
ax.imshow(display_change, cmap=change_cmap, norm=change_norm)
ax.set_title("Yenagoa Land-Cover Change — 2000 to 2020")
ax.set_xlabel("Raster columns")
ax.set_ylabel("Raster rows")

handles = [
    plt.Line2D([0], [0], marker="s", linestyle="", color="#70a86b",
               label="No class change"),
    plt.Line2D([0], [0], marker="s", linestyle="", color="#d94b3d",
               label="Class changed"),
]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.tight_layout()
fig.savefig(MAP_DIR / "yenagoa_change_2000_2020.png",
            dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nANALYSIS COMPLETED")
print("------------------------------")
print("Area statistics:", TABLE_DIR / "landcover_area_statistics.csv")
print("Transition matrices:", TABLE_DIR)
print("Classified rasters:", PROCESSED_DIR)
print("Maps:", MAP_DIR)
