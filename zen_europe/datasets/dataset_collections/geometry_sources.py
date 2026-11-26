from pathlib import Path
import geopandas as gpd
from dataclasses import dataclass
from zen_creator import MetaData


SUPPORTED_COUNTRIES = [
    "AT", "BE", "BG", "CH", "CZ", "DE", "DK", "EE",
    "EL", "ES", "FI", "FR", "HR", "HU", "IE", "IT",
    "LT", "LU", "LV", "NL", "NO", "PL", "PT", "RO",
    "SE", "SI", "SK", "UK",
]

@dataclass
class GeometrySource:
    regions: gpd.GeoDataFrame
    name: str
    metadata: MetaData | dict[str, MetaData]


def NUTS_2024(source_path: Path) -> GeometrySource:
    """All available NUTS levels within the supported country scope."""
    from zen_europe.datasets.datasets.energy_system.nuts_2024 import NUTS2024

    reader = NUTS2024(source_path=source_path)

    regions = reader.data.loc[
        reader.data["CNTR_CODE"].isin(SUPPORTED_COUNTRIES),
        ["NUTS_ID", "CNTR_CODE", "LEVL_CODE", "geometry"]].copy()
    
    regions = regions.rename(columns={"NUTS_ID": "node_id", "CNTR_CODE": "country", "LEVL_CODE": "level"})
    
    return GeometrySource(regions=regions,name="NUTS_2024",metadata=reader.metadata)

def NUTS0_2024(source_path: Path) -> GeometrySource:
    source = NUTS_2024(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 0].copy(),
        name="NUTS0_2024",
        metadata=source.metadata,
    )

def NUTS1_2024(source_path: Path) -> GeometrySource:
    source = NUTS_2024(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 1].copy(),
        name="NUTS1_2024",
        metadata=source.metadata,
    )

def NUTS2_2024(source_path: Path) -> GeometrySource:
    source = NUTS_2024(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 2].copy(),
        name="NUTS2_2024",
        metadata=source.metadata,
    )

def NUTS3_2024(source_path: Path) -> GeometrySource:
    source = NUTS_2024(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 3].copy(),
        name="NUTS3_2024",
        metadata=source.metadata,
    )

def NUTS_2021(source_path: Path) -> GeometrySource:
    """All available NUTS levels within the supported country scope."""
    from zen_europe.datasets.datasets.energy_system.nuts_2021 import NUTS2021

    reader = NUTS2021(source_path=source_path)

    regions = reader.data.loc[
        reader.data["CNTR_CODE"].isin(SUPPORTED_COUNTRIES),
        ["NUTS_ID", "CNTR_CODE", "LEVL_CODE", "geometry"]].copy()
    
    regions = regions.rename(columns={"NUTS_ID": "node_id", "CNTR_CODE": "country", "LEVL_CODE": "level"})
    
    return GeometrySource(regions=regions,name="NUTS_2021",metadata=reader.metadata)

def NUTS0_2021(source_path: Path) -> GeometrySource:
    source = NUTS_2021(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 0].copy(),
        name="NUTS0_2021",
        metadata=source.metadata,
    )

def NUTS1_2021(source_path: Path) -> GeometrySource:
    source = NUTS_2021(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 1].copy(),
        name="NUTS1_2021",
        metadata=source.metadata,
    )

def NUTS2_2021(source_path: Path) -> GeometrySource:
    source = NUTS_2021(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 2].copy(),
        name="NUTS2_2021",
        metadata=source.metadata,
    )

def NUTS3_2021(source_path: Path) -> GeometrySource:
    source = NUTS_2021(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 3].copy(),
        name="NUTS3_2021",
        metadata=source.metadata,
    )

def NUTS_2016(source_path: Path) -> GeometrySource:
    """All available NUTS levels within the supported country scope."""
    from zen_europe.datasets.datasets.energy_system.nuts_2016 import NUTS2016

    reader = NUTS2016(source_path=source_path)

    regions = reader.data.loc[
        reader.data["CNTR_CODE"].isin(SUPPORTED_COUNTRIES),
        ["NUTS_ID", "CNTR_CODE", "LEVL_CODE", "geometry"]].copy()
    
    regions = regions.rename(columns={"NUTS_ID": "node_id", "CNTR_CODE": "country", "LEVL_CODE": "level"})
    
    return GeometrySource(regions=regions,name="NUTS_2016",metadata=reader.metadata)

def NUTS0_2016(source_path: Path) -> GeometrySource:
    source = NUTS_2016(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 0].copy(),
        name="NUTS0_2016",
        metadata=source.metadata,
    )

def NUTS1_2016(source_path: Path) -> GeometrySource:
    source = NUTS_2016(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 1].copy(),
        name="NUTS1_2016",
        metadata=source.metadata,
    )

def NUTS2_2016(source_path: Path) -> GeometrySource:
    source = NUTS_2016(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 2].copy(),
        name="NUTS2_2016",
        metadata=source.metadata,
    )

def NUTS3_2016(source_path: Path) -> GeometrySource:
    source = NUTS_2016(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 3].copy(),
        name="NUTS3_2016",
        metadata=source.metadata,
    )

def NUTS_2013(source_path: Path) -> GeometrySource:
    """All available NUTS levels within the supported country scope."""
    from zen_europe.datasets.datasets.energy_system.nuts_2013 import NUTS2013

    reader = NUTS2013(source_path=source_path)

    regions = reader.data.loc[
        reader.data["CNTR_CODE"].isin(SUPPORTED_COUNTRIES),
        ["NUTS_ID", "CNTR_CODE", "LEVL_CODE", "geometry"]].copy()
    
    regions = regions.rename(columns={"NUTS_ID": "node_id", "CNTR_CODE": "country", "LEVL_CODE": "level"})
    
    return GeometrySource(regions=regions,name="NUTS_2013",metadata=reader.metadata)

def NUTS0_2013(source_path: Path) -> GeometrySource:
    source = NUTS_2013(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 0].copy(),
        name="NUTS0_2013",
        metadata=source.metadata,
    )

def NUTS1_2013(source_path: Path) -> GeometrySource:
    source = NUTS_2013(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 1].copy(),
        name="NUTS1_2013",
        metadata=source.metadata,
    )

def NUTS2_2013(source_path: Path) -> GeometrySource:
    source = NUTS_2013(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 2].copy(),
        name="NUTS2_2013",
        metadata=source.metadata,
    )

def NUTS3_2013(source_path: Path) -> GeometrySource:
    source = NUTS_2013(source_path)
    return GeometrySource(
        regions=source.regions.loc[source.regions["level"] == 3].copy(),
        name="NUTS3_2013",
        metadata=source.metadata,
    )

def NUTS(source_path: Path) -> GeometrySource:
    """Use the newest prepared dataset available for each country."""
    import pandas as pd

    # The order determines which dataset is tried first.
    versions = [
        NUTS_2024,
        NUTS_2021,
        NUTS_2016,
        NUTS_2013,
    ]

    missing_countries = set(SUPPORTED_COUNTRIES)
    selected_parts = []
    metadata = {}
    crs = None

    for get_version in versions:
        # Stop reading older datasets once every country has been found.
        if not missing_countries:
            break

        source = get_version(source_path)

        # Combining geometries requires a known, consistent CRS.
        if source.regions.crs is None:
            raise ValueError(f"{source.name} has no declared CRS.")
        if crs is None:
            crs = source.regions.crs
        elif source.regions.crs != crs:
            raise ValueError(f"{source.name} uses a different CRS: {source.regions.crs}.")

        # Only select countries not already found in a newer dataset.
        found_countries = missing_countries.intersection(source.regions["country"])

        if found_countries:
            selected = source.regions.loc[source.regions["country"].isin(found_countries)].copy()

            # Record the dataset used for every selected geometry.
            selected["source_version"] = source.name

            selected_parts.append(selected)
            metadata[source.name] = source.metadata
            missing_countries.difference_update(found_countries)

    if missing_countries:
        raise ValueError(f"No geometry source found for: {sorted(missing_countries)}")

    regions = gpd.GeoDataFrame(pd.concat(selected_parts, ignore_index=True), crs=crs)

    return GeometrySource(
        regions=regions,
        name="NUTS",
        metadata=metadata,
    )

def select_latest_level(source_path: Path, requested_level: int) -> GeometrySource:
    """Select a level for each country, with coarser fallback."""
    import pandas as pd
    import warnings

    if requested_level not in (0, 1, 2, 3):
        raise ValueError("requested_level must be 0, 1, 2 or 3.")

    source = NUTS(source_path)
    selected_parts = []

    for country in SUPPORTED_COUNTRIES:
        country_regions = source.regions.loc[source.regions["country"] == country]

        # For NUTS2, try levels 2, 1 and then 0.
        for level in range(requested_level, -1, -1):
            selected = country_regions.loc[country_regions["level"] == level]

            if not selected.empty:
                if level != requested_level:
                    warnings.warn(
                        f"{country}: NUTS{requested_level} is unavailable; "
                        f"using NUTS{level} from "
                        f"{selected['source_version'].iloc[0]}.",
                        UserWarning,
                        stacklevel=2,
                    )

                selected_parts.append(selected.copy())
                break

        else:
            raise ValueError(f"{country} has no available level at or below NUTS{requested_level}.")

    regions = gpd.GeoDataFrame(pd.concat(selected_parts, ignore_index=True), crs=source.regions.crs)

    return GeometrySource(
        regions=regions,
        name=f"NUTS{requested_level}",
        metadata=source.metadata,
    )

def NUTS0(source_path: Path) -> GeometrySource:
    return select_latest_level(source_path, 0)


def NUTS1(source_path: Path) -> GeometrySource:
    return select_latest_level(source_path, 1)


def NUTS2(source_path: Path) -> GeometrySource:
    return select_latest_level(source_path, 2)


def NUTS3(source_path: Path) -> GeometrySource:
    return select_latest_level(source_path, 3)

def custom(source_path: Path) -> GeometrySource:
    """Load user polygons using the common internal geometry schema."""
    from zen_europe.datasets.datasets.energy_system.custom_geometry import (CustomGeometry)

    reader = CustomGeometry(source_path=source_path)

    regions = reader.data[["NUTS_ID", "CNTR_CODE", "LEVL_CODE", "geometry"]].copy()
    regions = regions.rename(columns={"NUTS_ID": "node_id", "CNTR_CODE": "country", "LEVL_CODE": "level"})
    regions["source_version"] = "custom"

    return GeometrySource(
        regions=regions,
        name="custom",
        metadata=reader.metadata,
    )

GEOMETRY_SOURCES = {
    "NUTS_2024": NUTS_2024,
    "NUTS0_2024": NUTS0_2024,
    "NUTS1_2024": NUTS1_2024,
    "NUTS2_2024": NUTS2_2024,
    "NUTS3_2024": NUTS3_2024,
    "NUTS_2021": NUTS_2021,
    "NUTS0_2021": NUTS0_2021,
    "NUTS1_2021": NUTS1_2021,
    "NUTS2_2021": NUTS2_2021,
    "NUTS3_2021": NUTS3_2021,
    "NUTS_2016": NUTS_2016,
    "NUTS0_2016": NUTS0_2016,
    "NUTS1_2016": NUTS1_2016,
    "NUTS2_2016": NUTS2_2016,
    "NUTS3_2016": NUTS3_2016,
    "NUTS_2013": NUTS_2013,
    "NUTS0_2013": NUTS0_2013,
    "NUTS1_2013": NUTS1_2013,
    "NUTS2_2013": NUTS2_2013,
    "NUTS3_2013": NUTS3_2013,
    "NUTS": NUTS,
    "NUTS0": NUTS0,
    "NUTS1": NUTS1,
    "NUTS2": NUTS2,
    "NUTS3": NUTS3,
    "custom": custom,
}


def get_geometry_source(geometry_source: str, source_path: Path) -> GeometrySource:
    if geometry_source not in GEOMETRY_SOURCES:
        raise ValueError(
            f"Unknown geometry source: {geometry_source!r}. "
            f"Available options: {list(GEOMETRY_SOURCES)}"
        )

    source_function = GEOMETRY_SOURCES[geometry_source]
    return source_function(source_path)