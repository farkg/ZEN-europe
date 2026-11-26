from datetime import datetime
from pathlib import Path
import os
import shutil

from zen_creator import Model
from zen_creator.utils.settings import Settings

# Register ZEN-europe settings and element classes.
import zen_europe.model_creator

from zen_europe.settings.cache import set_active_cache_settings


REPO_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    REPO_ROOT
    / "tests"
    / "configs"
    / "zen_europe_biomass_test_config.yaml"
)

RUN_LABEL = "test_BM_availability"

os.chdir(REPO_ROOT)

settings = Settings.load_from_yaml(CONFIG_PATH)
set_active_cache_settings(settings.cache)

if settings.availability.annual_cap_biomass_import:
    raise ValueError(
        "This test requires annual_cap_biomass_import: false."
    )

if settings.scenario.sensitivity_biomass:
    raise ValueError(
        "This initial test requires sensitivity_biomass: false."
    )

# Initialize the model structure and target spatial representation.
# Do not build every parameter.
model = Model.from_config(CONFIG_PATH, settings=settings)

model.output_folder = (
    REPO_ROOT
    / "data"
    / "created_models"
    / "biomass_parameter_tests"
)

model.name = (
    f"{RUN_LABEL}_{datetime.now():%Y%m%d_%H%M%S_%f}"
)

# Create a fresh output folder for this run.
run_folder = model.output_folder / model.name
run_folder.mkdir(parents=True, exist_ok=False)

shutil.copy2(
    CONFIG_PATH,
    run_folder / "input_config.yaml",
)

biomass = model.carriers["biomass"]

# Breakpoint here to follow the parameter-building call.
biomass._build_attribute("availability_import")

attribute = biomass.availability_import

# Breakpoint here to inspect the completed parameter.
values = attribute.df

if values is None:
    raise AssertionError(
        "availability_import produced no node data."
    )

expected_nodes = set(
    model.spatial_representation.node_ids
)
actual_nodes = set(values.index)

if actual_nodes != expected_nodes:
    raise AssertionError(
        "Parameter rows do not match target nodes. "
        f"Missing: {sorted(expected_nodes - actual_nodes)}; "
        f"unexpected: {sorted(actual_nodes - expected_nodes)}."
    )

# Use the normal carrier subfolder and attribute CSV exporter.
parameter_folder = (
    run_folder / biomass.relative_output_path
)
parameter_folder.mkdir(parents=True, exist_ok=True)

attribute.save_data(
    folder_path=str(parameter_folder),
    element_name=biomass.name,
)

(parameter_folder / "sources.md").write_text(
    attribute.sources_to_str(),
    encoding="utf-8",
)

model.spatial_representation.geometries[
    ["country", "level", "source_version"]
].to_csv(run_folder / "target_regions.csv")

print(
    "Target geometry source:",
    settings.region.geometry_source,
)
print("Target nodes:", len(expected_nodes))
print("Availability [GW]:")
print(values)

print(
    "Total reference-year availability [GW]:",
    values.to_numpy().sum(),
)

print("Yearly variations:")
print(attribute.yearly_variations_df)

print("Exported parameter to:", parameter_folder)


# %% ---------------- Map reference-year availability density ----------------
import matplotlib.pyplot as plt
import pandas as pd
# Use the same value across runs for directly comparable map colours.
# None scales the colour bar to the maximum of the current run.
MAP_VMAX = 0.2

reference_year = settings.time.reference_year

# Attribute data may be a Series or a one-column DataFrame.
if isinstance(values, pd.Series):
    availability = values
else:
    if values.shape[1] != 1:
        raise ValueError(
            "Expected one reference-year availability column."
        )
    availability = values.iloc[:, 0]

# Compute polygon areas in an equal-area projection.
# Mollweide also supports overseas parts of the selected geometries.
map_regions = (
    model.spatial_representation.geometries
    .to_crs("ESRI:54009")
    .copy()
)

map_regions["area_km2"] = (
    map_regions.geometry.area / 1_000_000
)

map_regions["availability_GW"] = availability.reindex(
    map_regions.index
)

# GW -> MW, then divide by polygon area.
map_regions["availability_MW_per_km2"] = (
    map_regions["availability_GW"]
    * 1000
    / map_regions["area_km2"]
)

# Export the quantities used in the map.
map_regions[
    [
        "country",
        "area_km2",
        "availability_GW",
        "availability_MW_per_km2",
    ]
].to_csv(
    run_folder
    / f"availability_density_{reference_year}.csv"
)

fig, ax = plt.subplots(figsize=(10, 8))

map_regions.plot(
    column="availability_MW_per_km2",
    ax=ax,
    cmap="YlGn",
    vmin=0,
    vmax=MAP_VMAX,
    edgecolor="#555555",
    linewidth=0.35,
    legend=True,
    legend_kwds={
        "label": "Biomass availability [MW/km²]",
        "shrink": 0.75,
    },
)

ax.set_title(
    f"Biomass availability density — {reference_year}\n"
    f"{settings.region.geometry_source}"
)
ax.set_aspect("equal")
ax.set_axis_off()

fig.tight_layout()

map_path = (
    run_folder
    / f"availability_density_{reference_year}.png"
)

fig.savefig(
    map_path,
    dpi=250,
    bbox_inches="tight",
)

plt.show()

print("Availability density map:", map_path)