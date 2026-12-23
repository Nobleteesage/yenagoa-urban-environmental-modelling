from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

RASTER_DIR = ROOT / "data" / "processed" / "landcover"
TABLE_DIR = ROOT / "outputs" / "tables"
FIGURE_DIR = ROOT / "outputs" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [2000, 2010, 2020]

CLASS_NAMES = {
    1: "Cropland",
    2: "Vegetation",
    3: "Wetland",
    4: "Built-up",
    5: "Bare land",
    6: "Water",
}

# ------------------------------------------------------------
# 1. Read the area statistics
# ------------------------------------------------------------
area_df = pd.read_csv(TABLE_DIR / "landcover_area_statistics.csv")

area_table = area_df.pivot(
    index="land_cover_class",
    columns="year",
    values="area_km2"
).reindex(list(CLASS_NAMES.values()))

# ------------------------------------------------------------
# 2. Calculate net changes between years
# ------------------------------------------------------------
change_rows = []

for class_name in CLASS_NAMES.values():
    a2000 = area_table.loc[class_name, 2000]
    a2010 = area_table.loc[class_name, 2010]
    a2020 = area_table.loc[class_name, 2020]

    change_rows.append({
        "land_cover_class": class_name,
        "area_2000_km2": a2000,
        "area_2010_km2": a2010,
        "area_2020_km2": a2020,
        "change_2000_2010_km2": a2010 - a2000,
        "change_2010_2020_km2": a2020 - a2010,
        "change_2000_2020_km2": a2020 - a2000,
        "percentage_change_2000_2020": (
            ((a2020 - a2000) / a2000) * 100
            if a2000 != 0 else np.nan
        ),
    })

change_df = pd.DataFrame(change_rows)
change_df.to_csv(
    TABLE_DIR / "landcover_net_changes.csv",
    index=False
)

# ------------------------------------------------------------
# 3. Read the classified rasters and calculate transitions
# ------------------------------------------------------------
def read_raster(year):
    path = RASTER_DIR / f"yenagoa_lulc_reclass_{year}.tif"

    with rasterio.open(path) as src:
        array = src.read(1)
        pixel_area_km2 = abs(
            src.transform.a * src.transform.e -
            src.transform.b * src.transform.d
        ) / 1_000_000

        return array, pixel_area_km2, src.profile

transition_summary = []

for start_year, end_year in [
    (2000, 2010),
    (2010, 2020),
    (2000, 2020),
]:
    old, pixel_area, old_profile = read_raster(start_year)
    new, _, new_profile = read_raster(end_year)

    if old.shape != new.shape:
        raise ValueError(
            f"Raster dimensions differ: {start_year} and {end_year}"
        )

    valid = (old > 0) & (new > 0)
    matrix = np.zeros((6, 6), dtype=np.int64)

    for from_code in range(1, 7):
        for to_code in range(1, 7):
            matrix[from_code - 1, to_code - 1] = np.count_nonzero(
                valid & (old == from_code) & (new == to_code)
            )

    # Rows are the original classes; columns are the destination classes.
    matrix_area = matrix * pixel_area

    matrix_df = pd.DataFrame(
        matrix_area,
        index=[CLASS_NAMES[i] for i in range(1, 7)],
        columns=[CLASS_NAMES[i] for i in range(1, 7)]
    )

    matrix_df.index.name = "From / To"
    matrix_df.to_csv(
        TABLE_DIR / f"transition_area_{start_year}_{end_year}.csv"
    )

    # Calculate class gains and losses.
    for code, name in CLASS_NAMES.items():
        losses = matrix_area[code - 1, :].sum() - matrix_area[
            code - 1, code - 1
        ]
        gains = matrix_area[:, code - 1].sum() - matrix_area[
            code - 1, code - 1
        ]

        transition_summary.append({
            "period": f"{start_year}-{end_year}",
            "land_cover_class": name,
            "area_lost_to_other_classes_km2": losses,
            "area_gained_from_other_classes_km2": gains,
            "net_transition_km2": gains - losses,
        })

    # Save a raster showing the destination class for changed pixels.
    # 0 = NoData, 1 = unchanged, 2 = changed.
    change_map = np.zeros(old.shape, dtype=np.uint8)
    change_map[valid & (old == new)] = 1
    change_map[valid & (old != new)] = 2

    output_profile = old_profile.copy()
    output_profile.update(
        dtype="uint8",
        count=1,
        nodata=0,
        compress="lzw"
    )

    change_path = RASTER_DIR / (
        f"change_binary_{start_year}_{end_year}.tif"
    )

    with rasterio.open(change_path, "w", **output_profile) as dst:
        dst.write(change_map, 1)

    print(f"\nTRANSITIONS {start_year}-{end_year}")
    print(matrix_df.round(3).to_string())
    print("Saved:", change_path)

summary_df = pd.DataFrame(transition_summary)
summary_df.to_csv(
    TABLE_DIR / "landcover_gains_losses.csv",
    index=False
)

# ------------------------------------------------------------
# 4. Check raster area and dimensions
# ------------------------------------------------------------
print("\nRASTER QUALITY CHECK")
print("------------------------------")

for year in YEARS:
    array, pixel_area, profile = read_raster(year)
    valid_pixels = np.count_nonzero(array > 0)
    valid_area = valid_pixels * pixel_area

    print(f"\nYear: {year}")
    print("Raster dimensions:", array.shape)
    print("Pixel area (km2):", pixel_area)
    print("Valid pixels:", valid_pixels)
    print("Valid mapped area (km2):", round(valid_area, 4))
    print("Bounds:", profile["transform"])

# ------------------------------------------------------------
# 5. Create a land-cover trend chart
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))

for class_name in CLASS_NAMES.values():
    ax.plot(
        YEARS,
        area_table.loc[class_name, YEARS].values,
        marker="o",
        linewidth=2,
        label=class_name
    )

ax.set_title("Land-Cover Area Trends in Yenagoa Study Window")
ax.set_xlabel("Year")
ax.set_ylabel("Area (km²)")
ax.set_xticks(YEARS)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "landcover_area_trends.png",
    dpi=300
)
plt.close(fig)

# ------------------------------------------------------------
# 6. Create a built-up and vegetation comparison chart
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6))

for class_name in ["Built-up", "Vegetation"]:
    ax.plot(
        YEARS,
        area_table.loc[class_name, YEARS].values,
        marker="o",
        linewidth=2.5,
        label=class_name
    )

ax.set_title("Built-up Land and Vegetation Change")
ax.set_xlabel("Year")
ax.set_ylabel("Area (km²)")
ax.set_xticks(YEARS)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "builtup_vegetation_trend.png",
    dpi=300
)
plt.close(fig)

# ------------------------------------------------------------
# 7. Print the main results
# ------------------------------------------------------------
print("\nNET LAND-COVER CHANGES")
print("------------------------------")
print(change_df.round(3).to_string(index=False))

print("\nGAINS AND LOSSES")
print("------------------------------")
print(summary_df.round(3).to_string(index=False))

print("\nCHANGE ANALYSIS COMPLETED")
print("------------------------------")
print("Tables:", TABLE_DIR)
print("Figures:", FIGURE_DIR)
print("Binary change rasters:", RASTER_DIR)
