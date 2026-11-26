"""GHSL 2020 population counts on pinned GISCO NUTS3 regions."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from zen_creator import Dataset, MetaData


class GHSLPopulation(Dataset[pd.DataFrame]):
    name = "ghsl_population"
    FILE = "ghs_pop_2020_nuts3_100m.csv"

    def _set_metadata(self) -> MetaData:
        return MetaData(
            name=self.name,
            title="GHS-POP R2023A: GHS population grid multitemporal (1975–2030)",
            author=["European Commission, Joint Research Centre"],
            publication="Global Human Settlement Layer",
            publication_year=2023,
            url="https://human-settlement.emergency.copernicus.eu/ghs_pop2023.php",
            doi="10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE",
            note=(
                "2020 population counts in persons, from "
                "GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0. "
                "Aggregated to NUTS3 by raster–polygon overlap: each cell count "
                "was multiplied by the fraction of its area inside the polygon, "
                "then summed. NoData excluded. NUTS 2024 except UK NUTS 2021."
            ),
        )

    def _set_path(self) -> Path:
        if self.source_path is None:
            raise ValueError("source_path is required for GHSLPopulation.")
        return self.source_path / "01-energy_system" / "GHSL_population" / self.FILE

    def _set_data(self) -> pd.DataFrame:
        return pd.read_csv(self.path, index_col="node_id")

    def load_source_regions(self, country: str):
        """Return one country's GHSL rows with pinned polygons and geometry citation."""
        from zen_europe.utils.spatial_representation import load_pinned_source_regions

        values = self.data.loc[self.data["country"].eq(country)]
        if values.empty:
            raise ValueError(f"GHSL has no population counts for {country}.")
        source = values["geometry_source"].iloc[0]
        regions, metadata = load_pinned_source_regions(
            source, self.source_path, values.index.tolist()
        )
        return regions.join(values[["population"]]), {source: metadata}