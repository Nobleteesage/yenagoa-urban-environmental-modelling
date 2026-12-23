
import geopandas as gpd
from shapely.geometry import box
from pyproj import Transformer
from pathlib import Path

# --------------------------------------------------
# 1. Input and output files
# --------------------------------------------------

boundary_file = Path(
    "data/reference/boundaries/yenagoa_lga.geojson"
)

output_folder = Path("data/reference/boundaries")
output_folder.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Approximate Yenagoa city reference coordinates
# --------------------------------------------------

longitude = 6.2748
latitude = 4.9335

# --------------------------------------------------
# 3. Coordinate transformation
# WGS 84 -> WGS 84 / UTM Zone 32N
# --------------------------------------------------

transformer = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32632",
    always_xy=True
)

center_x, center_y = transformer.transform(
    longitude, latitude
)

# --------------------------------------------------
# 4. Create a 24 km x 24 km square
# --------------------------------------------------

half_size = 12000  # 12 km in each direction

study_polygon = box(
    center_x - half_size,
    center_y - half_size,
    center_x + half_size,
    center_y + half_size
)

study_area = gpd.GeoDataFrame(
    {"name": ["Yenagoa_24km_Study_Window"]},
    geometry=[study_polygon],
    crs="EPSG:32632"
)

# --------------------------------------------------
# 5. Save the study window
# --------------------------------------------------

study_area.to_file(
    output_folder / "yenagoa_24km_study_window.geojson",
    driver="GeoJSON"
)

study_area.to_file(
    output_folder / "yenagoa_24km_study_window.gpkg",
    driver="GPKG"
)

# --------------------------------------------------
# 6. Inspect the LGA boundary
# --------------------------------------------------

lga = gpd.read_file(boundary_file)

if lga.crs is None:
    raise ValueError("The LGA boundary has no CRS defined.")

lga_projected = lga.to_crs("EPSG:32632")

intersection = study_area.geometry.iloc[0].intersection(
    lga_projected.geometry.union_all()
)

print("\nSTUDY AREA CREATED SUCCESSFULLY")
print("--------------------------------")
print("CRS:", study_area.crs)
print("Centre longitude:", longitude)
print("Centre latitude:", latitude)
print("Centre easting:", round(center_x, 2))
print("Centre northing:", round(center_y, 2))
print("Width:", round(study_polygon.bounds[2] - study_polygon.bounds[0]), "metres")
print("Height:", round(study_polygon.bounds[3] - study_polygon.bounds[1]), "metres")
print("Total area:", round(study_area.geometry.area.iloc[0] / 1_000_000, 2), "km²")
print(
    "Intersection with Yenagoa LGA:",
    round(intersection.area / 1_000_000, 2),
    "km²"
)

print("\nSaved files:")
print(output_folder / "yenagoa_24km_study_window.geojson")
print(output_folder / "yenagoa_24km_study_window.gpkg")
