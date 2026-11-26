from pathlib import Path

import pandas as pd

from zen_creator.datasets.datasets.dataset import Dataset
from zen_creator.datasets.datasets.metadata import MetaData


class _OSMPowerGridTable(Dataset[pd.DataFrame]):
    """Common file handling for the published OSM grid tables."""

    name = "_osm_power_grid_table"
    FILE = ""
    INDEX_COLUMN = ""

    def __init__(self, source_path: Path | str | None = None):
        super().__init__(source_path=source_path)
    
    def _set_path(self) -> Path:
        if self.source_path is None:
            raise ValueError("source_path must be set.")
    
        return (
            self.source_path
            / "03-technology"
            / "power_line"
            / "OSM_power_grid"
        )

    def _set_metadata(self) -> MetaData:
        return MetaData(
            name=self.name,
            title=(
                "Prebuilt Electricity Network for PyPSA-Eur "
                f"based on OpenStreetMap Data: {self.FILE}"
            ),
            author=[
                "Bobby Xiong",
                "Davide Fioriti",
                "Fabian Neumann",
                "Iegor Riepin",
                "Tom Brown",
            ],
            publication="Zenodo",
            publication_year=2026,
            url="https://doi.org/10.5281/zenodo.23896564",
            note=(
                "Version 0.8. Based on OpenStreetMap data; "
                "credit OpenStreetMap contributors. "
                "The processed dataset is distributed under ODbL 1.0. "
                "Associated methodology: Xiong et al. (2025), "
                "Modelling the high-voltage grid using open data "
                "for Europe and beyond, Scientific Data 12, 277, "
                "doi:10.1038/s41597-025-04550-7."
            ),
        )

    def _set_data(self) -> pd.DataFrame:
        return pd.read_csv(
            self.path / self.FILE,
            quotechar="'",
            index_col=self.INDEX_COLUMN,
        )


class OSMPowerBuses(_OSMPowerGridTable):
    """Bus coordinates, countries and original electrical attributes."""

    name = "osm_power_buses"
    FILE = "buses.csv"
    INDEX_COLUMN = "bus_id"


class OSMPowerLines(_OSMPowerGridTable):
    """AC connections with apparent-power ratings."""

    name = "osm_power_lines"
    FILE = "lines.csv"
    INDEX_COLUMN = "line_id"


class OSMPowerLinks(_OSMPowerGridTable):
    """DC connections with active-power ratings."""

    name = "osm_power_links"
    FILE = "links.csv"
    INDEX_COLUMN = "link_id"