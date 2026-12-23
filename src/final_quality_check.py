import os
import numpy as np
import rasterio
import pandas as pd

files = {
    2000: "data/processed/landcover/yenagoa_lulc_reclass_2000.tif",
    2010: "data/processed/landcover/yenagoa_lulc_reclass_2010.tif",
    2020: "data/processed/landcover/yenagoa_lulc_reclass_2020.tif",
    2030: "data/processed/landcover/yenagoa_lulc_projection_2030.tif"
}

classes = {
    1: "Cropland",
    2: "Vegetation",
    3: "Wetland",
    4: "Built-up",
    5: "Bare land",
    6: "Water"
}

results = []

print("\nRASTER QUALITY CONTROL")
print("=" * 60)

for year, path in files.items():

    if not os.path.exists(path):
        print(f"\n{year}: FILE NOT FOUND - {path}")
        continue

    with rasterio.open(path) as src:
        data = src.read(1)

        pixel_area = abs(src.transform.a * src.transform.e) / 1_000_000

        valid = data != 0

        if src.nodata is not None:
            valid &= data != src.nodata

        print(f"\nYEAR: {year}")
        print("Dimensions:", src.width, "x", src.height)
        print("CRS:", src.crs)
        print("Pixel area (km2):", pixel_area)
        print("Raster footprint (km2):",
              round(src.width * src.height * pixel_area, 3))
        print("Valid pixels:", int(valid.sum()))

        for code, name in classes.items():
            count = int(np.sum((data == code) & valid))
            area = count * pixel_area

            results.append({
                "year": year,
                "class": name,
                "pixels": count,
                "area_km2": area
            })

            print(f"{name:12s}: {count:8d} pixels | {area:9.3f} km2")

df = pd.DataFrame(results)

if not df.empty:
    os.makedirs("outputs/tables", exist_ok=True)

    df.to_csv(
        "outputs/tables/final_quality_check.csv",
        index=False
    )

    print("\nQUALITY-CONTROL TABLE SAVED")
    print("outputs/tables/final_quality_check.csv")

    print("\nAREA TOTALS BY YEAR")
    print(df.groupby("year")["area_km2"].sum().round(3))

print("\nQUALITY CHECK COMPLETED")
