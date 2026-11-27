
from pathlib import Path
import geopandas as gpd
from zen_creator import Dataset, MetaData


class CustomGeometry(Dataset[gpd.GeoDataFrame]):
    name = "custom_geometry"

    def _set_metadata(self) -> MetaData:
        # Replace these placeholders with the actual geometry source citation.
        return MetaData(
            name=self.name,
            title="User-supplied regional geometries",
            author=["User"],
            publication="Custom geometry dataset",
            publication_year=2026,
            url="https://github.com/ZEN-universe/ZEN-europe",
            note=(
                "Template for user-supplied polygons. The URL documents the "
                "input format, not the provenance of a geometry dataset. "
                "Before using custom geometries, replace this metadata with "
                "the actual geometry sources and their URL or DOI."
            ),
        )

    def _set_path(self) -> Path:
        if self.source_path is None:
            raise ValueError("A source_path is required.")
        return self.source_path / "01-energy_system" / "custom_geometry" / "CUSTOM.gpkg"

    def _set_data(self) -> gpd.GeoDataFrame:
        return gpd.read_file(self.path)
