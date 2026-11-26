"""Build, export and validate only biomass availability_import.

Put this file in tests/manual. Edit CONFIG_PATH and RUN_LABEL below.
No Model.build(), Model.write() or Element.write() is called.
"""
from datetime import datetime
from pathlib import Path
import os
import shutil

import numpy as np
import pandas as pd
from zen_creator import Model
from zen_creator.utils.settings import Settings

import zen_europe.model_creator  # Register ZEN-europe settings/elements.
from zen_europe.settings.cache import set_active_cache_settings
from zen_europe.datasets.datasets.carrier.enspreso_biomass import EnspresoBiomassAvailability
from zen_europe.utils.constants import Constants


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "tests/configs/zen_europe_biomass_test_config.yaml"
RUN_LABEL = "UK_NUTS0_2016_complete"


def reference_series(frame):
    if isinstance(frame, pd.Series):
        return frame
    if frame is None or frame.shape[1] != 1:
        raise AssertionError("Expected one reference-year availability column.")
    return frame.iloc[:, 0]


def validate_tables(annual, expected, coverage, rtol=1e-6, atol=1e-10):
    """Validate totals only; tolerances do not modify allocated values."""
    if not np.isfinite(annual.to_numpy()).all():
        raise AssertionError("Modeled availability contains nonfinite values.")
    if (annual.to_numpy() < -atol).any():
        raise AssertionError("Modeled availability contains negative values.")
    for country in annual.index:
        actual = annual.loc[country].to_numpy()
        national = expected.loc[country].to_numpy()
        if coverage.get(country) is True:
            np.testing.assert_allclose(
                actual, national, rtol=rtol, atol=atol,
                err_msg=f"{country}: complete-country totals differ from usable national amounts.",
            )
        elif (actual > national + atol + rtol * np.abs(national)).any():
            raise AssertionError(f"{country}: partial-country total exceeds usable national amount.")


def main():
    os.chdir(REPO_ROOT)
    settings = Settings.load_from_yaml(CONFIG_PATH)
    set_active_cache_settings(settings.cache)
    if settings.availability.annual_cap_biomass_import:
        raise ValueError("Set annual_cap_biomass_import: false for this proof-of-concept script.")
    if settings.scenario.sensitivity_biomass:
        raise ValueError("Set sensitivity_biomass: false for the first integration tests.")

    model = Model.from_config(CONFIG_PATH, settings=settings)
    model.output_folder = REPO_ROOT / "data/created_models/biomass_parameter_tests"
    model.name = f"{RUN_LABEL}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_folder = model.output_folder / model.name
    run_folder.mkdir(parents=True, exist_ok=False)
    shutil.copy2(CONFIG_PATH, run_folder / "input_config.yaml")

    biomass = model.carriers["biomass"]
    # BREAKPOINT A: next line enters the updated setter.
    biomass._build_attribute("availability_import")
    attribute = biomass.availability_import
    # BREAKPOINT B: inspect attribute.df, yearly_variations_df, sources_to_str().
    reference = reference_series(attribute.df)
    variation = attribute.yearly_variations_df
    if variation is None:
        raise AssertionError("No yearly variations were produced.")
    if set(reference.index) != set(model.spatial_representation.node_ids):
        raise AssertionError("Availability rows do not match the target nodes.")
    if set(variation.index) != set(reference.index):
        raise AssertionError("Yearly-variation rows do not match reference-year rows.")
    if attribute.unit != "GW":
        raise AssertionError(f"Expected GW, got {attribute.unit!r}.")
    annual_power = variation.mul(reference, axis=0)
    if not np.isfinite(annual_power.to_numpy()).all() or (annual_power.to_numpy() < -1e-10).any():
        raise AssertionError("Node availability must be finite and nonnegative.")

    factors = {code: share for code, share in biomass._biomass_usable_shares.items() if share > 0}
    reader = EnspresoBiomassAvailability(biomass.source_path)
    national = reader.get_national_potentials(list(factors), scenario="ENS_Med")
    if factors:
        multipliers = national.index.get_level_values("commodity").map(factors)
        national = national * multipliers.to_numpy()
        expected = national.groupby(level=["country", "year"]).sum().unstack("year")
        years = range(int(expected.columns.min()), int(expected.columns.max()) + 1)
        expected = expected.reindex(columns=years).interpolate(axis=1)
        expected = expected / Constants.GJ_PER_MWH * 1000 / Constants.HOURS_PER_YEAR
    else:
        expected = pd.DataFrame(0.0, index=model.spatial_representation.geometries["country"].unique(), columns=annual_power.columns)

    target = model.spatial_representation.geometries
    countries = target["country"].reindex(annual_power.index)
    actual = annual_power.groupby(countries).sum()
    expected = expected.reindex(index=actual.index, columns=annual_power.columns)
    if expected.isna().any().any():
        raise AssertionError("Missing expected national values for modeled countries/years.")
    validate_tables(actual, expected, model.spatial_representation.country_coverage)

    # Save with the normal parameter CSV exporter, without a full model write.
    parameter_folder = run_folder / biomass.relative_output_path
    parameter_folder.mkdir(parents=True, exist_ok=True)
    attribute.save_data(folder_path=str(parameter_folder), element_name=biomass.name)
    (parameter_folder / "sources.md").write_text(attribute.sources_to_str(), encoding="utf-8")

    # Independently read the exported files back and reconstruct absolute years.
    disk_reference = pd.read_csv(parameter_folder / "availability_import.csv", index_col=0).iloc[:, 0]
    disk_variation = pd.read_csv(parameter_folder / "availability_import_yearly_variation.csv", index_col=0)
    disk_variation.columns = disk_variation.columns.astype(int)
    if set(disk_reference.index) != set(reference.index) or set(disk_variation.index) != set(reference.index):
        raise AssertionError("CSV export changed the node set.")
    disk_power = disk_variation.mul(disk_reference, axis=0)
    np.testing.assert_allclose(
        disk_power.loc[annual_power.index, annual_power.columns].to_numpy(),
        annual_power.to_numpy(), rtol=1e-9, atol=1e-12,
        err_msg="CSV reconstruction differs from the modeled attribute.",
    )

    actual.T.rename_axis("year").to_csv(run_folder / "modeled_country_availability_GW.csv")
    expected.T.rename_axis("year").to_csv(run_folder / "usable_national_availability_GW.csv")
    actual.div(expected).T.rename_axis("year").to_csv(run_folder / "retained_national_share.csv")
    annual_power.T.rename_axis("year").to_csv(run_folder / "modeled_node_availability_GW.csv")
    columns = [name for name in ["country", "level", "source_version"] if name in target]
    target[columns].to_csv(run_folder / "target_regions.csv")
    print("Validation PASSED.")
    print("Coverage:", model.spatial_representation.country_coverage)
    print("Nodes:", len(reference))
    print("Reference-year country availability [GW]:")
    print(actual.iloc[:, 0])
    print("Exported parameter:", parameter_folder)
    print("Validation files:", run_folder)


if __name__ == "__main__":
    main()
