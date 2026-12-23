from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report
)

# ------------------------------------------------------------
# 1. Folders and settings
# ------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

RASTER_DIR = ROOT / "data" / "processed" / "landcover"
TABLE_DIR = ROOT / "outputs" / "tables"
MAP_DIR = ROOT / "outputs" / "maps"
FIGURE_DIR = ROOT / "outputs" / "figures"

for folder in [TABLE_DIR, MAP_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

YEARS = [2000, 2010, 2020]
CODES = np.arange(1, 7)

CLASS_NAMES = {
    1: "Cropland",
    2: "Vegetation",
    3: "Wetland",
    4: "Built-up",
    5: "Bare land",
    6: "Water",
}

COLORS = [
    "#f2d16b",
    "#27823b",
    "#55b6a5",
    "#d94b3d",
    "#c8b49a",
    "#2878b5",
]

# Fixed seed makes the stochastic simulation reproducible.
RANDOM_SEED = 42

# ------------------------------------------------------------
# 2. Read the classified land-cover maps
# ------------------------------------------------------------
def read_map(year):
    path = RASTER_DIR / f"yenagoa_lulc_reclass_{year}.tif"

    with rasterio.open(path) as src:
        array = src.read(1)
        profile = src.profile.copy()
        pixel_area = abs(
            src.transform.a * src.transform.e -
            src.transform.b * src.transform.d
        ) / 1_000_000

    return array, profile, pixel_area


maps = {}
profiles = {}

for year in YEARS:
    maps[year], profiles[year], pixel_area = read_map(year)

if not (
    maps[2000].shape == maps[2010].shape == maps[2020].shape
):
    raise ValueError("The three classified rasters have different dimensions.")

for year in YEARS:
    if profiles[year]["crs"] != profiles[2020]["crs"]:
        raise ValueError(f"CRS mismatch in {year} raster.")

print("Raster dimensions:", maps[2020].shape)
print("Pixel area (km2):", pixel_area)

# ------------------------------------------------------------
# 3. Estimate a transition probability matrix
# ------------------------------------------------------------
def estimate_transition_matrix(old_map, new_map):
    valid = (old_map > 0) & (new_map > 0)

    counts = np.zeros((6, 6), dtype=np.int64)

    for old_code in CODES:
        for new_code in CODES:
            counts[old_code - 1, new_code - 1] = np.count_nonzero(
                valid &
                (old_map == old_code) &
                (new_map == new_code)
            )

    row_totals = counts.sum(axis=1)

    probabilities = np.zeros((6, 6), dtype=float)

    for i in range(6):
        if row_totals[i] > 0:
            probabilities[i, :] = counts[i, :] / row_totals[i]
        else:
            # If a class has no observations, retain its own class.
            probabilities[i, i] = 1.0

    return counts, probabilities


counts_0010, probabilities_0010 = estimate_transition_matrix(
    maps[2000], maps[2010]
)

counts_1020, probabilities_1020 = estimate_transition_matrix(
    maps[2010], maps[2020]
)

def save_probability_matrix(probabilities, filename):
    df = pd.DataFrame(
        probabilities,
        index=[CLASS_NAMES[i] for i in CODES],
        columns=[CLASS_NAMES[i] for i in CODES]
    )
    df.index.name = "From / To"
    df.to_csv(TABLE_DIR / filename)

save_probability_matrix(
    probabilities_0010,
    "markov_transition_probabilities_2000_2010.csv"
)

save_probability_matrix(
    probabilities_1020,
    "markov_transition_probabilities_2010_2020.csv"
)

# ------------------------------------------------------------
# 4. Simulate a future map from a starting map
# ------------------------------------------------------------
def simulate_map(start_map, probabilities, seed):
    rng = np.random.default_rng(seed)
    simulated = np.zeros(start_map.shape, dtype=np.uint8)

    for old_code in CODES:
        positions = np.flatnonzero(start_map.ravel() == old_code)

        if positions.size == 0:
            continue

        row = probabilities[old_code - 1, :]
        simulated.ravel()[positions] = rng.choice(
            CODES,
            size=positions.size,
            p=row
        )

    return simulated


# ------------------------------------------------------------
# 5. Historical validation: predict 2020 from 2010
# ------------------------------------------------------------
validation_prediction = simulate_map(
    maps[2010],
    probabilities_0010,
    RANDOM_SEED
)

valid = (maps[2020] > 0) & (maps[2010] > 0)

actual = maps[2020][valid]
predicted = validation_prediction[valid]

cm = confusion_matrix(
    actual,
    predicted,
    labels=CODES
)

overall_accuracy = accuracy_score(actual, predicted)

report = classification_report(
    actual,
    predicted,
    labels=CODES,
    target_names=[CLASS_NAMES[i] for i in CODES],
    output_dict=True,
    zero_division=0
)

pd.DataFrame(
    cm,
    index=[f"Actual_{CLASS_NAMES[i]}" for i in CODES],
    columns=[f"Predicted_{CLASS_NAMES[i]}" for i in CODES]
).to_csv(TABLE_DIR / "validation_confusion_matrix_2020.csv")

pd.DataFrame(report).transpose().to_csv(
    TABLE_DIR / "validation_classification_report_2020.csv"
)

# Save the validation raster.
validation_profile = profiles[2020].copy()
validation_profile.update(
    dtype="uint8",
    count=1,
    nodata=0,
    compress="lzw"
)

with rasterio.open(
    RASTER_DIR / "markov_validation_2020.tif",
    "w",
    **validation_profile
) as dst:
    dst.write(validation_prediction, 1)

# ------------------------------------------------------------
# 6. Project 2030 from the actual 2020 map
# ------------------------------------------------------------
projection_2030 = simulate_map(
    maps[2020],
    probabilities_1020,
    RANDOM_SEED
)

projection_profile = profiles[2020].copy()
projection_profile.update(
    dtype="uint8",
    count=1,
    nodata=0,
    compress="lzw"
)

with rasterio.open(
    RASTER_DIR / "yenagoa_lulc_projection_2030.tif",
    "w",
    **projection_profile
) as dst:
    dst.write(projection_2030, 1)

# ------------------------------------------------------------
# 7. Calculate projected class areas
# ------------------------------------------------------------
area_rows = []

for year, array in [
    (2020, maps[2020]),
    (2030, projection_2030)
]:
    valid_pixels = np.count_nonzero(array > 0)
    total_area = valid_pixels * pixel_area

    for code in CODES:
        count = np.count_nonzero(array == code)
        area = count * pixel_area

        area_rows.append({
            "year": year,
            "class_code": code,
            "land_cover_class": CLASS_NAMES[code],
            "pixel_count": int(count),
            "area_km2": area,
            "percentage": (
                area / total_area * 100 if total_area else 0
            )
        })

area_df = pd.DataFrame(area_rows)
area_df.to_csv(
    TABLE_DIR / "landcover_projection_2030.csv",
    index=False
)

# ------------------------------------------------------------
# 8. Create a 2030 projection map
# ------------------------------------------------------------
cmap = ListedColormap(COLORS)
norm = BoundaryNorm(np.arange(0.5, 7.5, 1), cmap.N)

fig, ax = plt.subplots(figsize=(9, 8))
display = np.ma.masked_where(projection_2030 == 0, projection_2030)

ax.imshow(display, cmap=cmap, norm=norm, interpolation="nearest")
ax.set_title("Markov Land-Cover Projection — Yenagoa, 2030")
ax.set_xlabel("Raster columns")
ax.set_ylabel("Raster rows")

handles = [
    plt.Line2D(
        [0], [0],
        marker="s",
        linestyle="",
        markersize=9,
        markerfacecolor=COLORS[code - 1],
        markeredgecolor="black",
        label=CLASS_NAMES[code]
    )
    for code in CODES
]

ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.tight_layout()
fig.savefig(
    MAP_DIR / "yenagoa_landcover_projection_2030.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# ------------------------------------------------------------
# 9. Create a validation comparison map
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

for ax, array, title in [
    (axes[0], maps[2020], "Actual 2020"),
    (axes[1], validation_prediction, "Simulated 2020")
]:
    display = np.ma.masked_where(array == 0, array)
    ax.imshow(display, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Raster columns")
    ax.set_ylabel("Raster rows")

fig.suptitle("Historical Markov Model Validation")
fig.tight_layout()
fig.savefig(
    MAP_DIR / "markov_validation_actual_vs_predicted_2020.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# ------------------------------------------------------------
# 10. Print results
# ------------------------------------------------------------
print("\nHISTORICAL VALIDATION")
print("------------------------------")
print(f"Overall accuracy: {overall_accuracy:.4f}")
print(f"Overall accuracy (%): {overall_accuracy * 100:.2f}")

print("\nCLASSIFICATION REPORT")
print(pd.DataFrame(report).transpose().round(4).to_string())

print("\n2030 PROJECTED LAND-COVER AREAS")
print(
    area_df.pivot(
        index="land_cover_class",
        columns="year",
        values="area_km2"
    ).round(3).to_string()
)

print("\nPROJECTION COMPLETED")
print("------------------------------")
print("2030 raster:", RASTER_DIR / "yenagoa_lulc_projection_2030.tif")
print("2030 map:", MAP_DIR / "yenagoa_landcover_projection_2030.png")
print("Validation report:", TABLE_DIR / "validation_classification_report_2020.csv")
