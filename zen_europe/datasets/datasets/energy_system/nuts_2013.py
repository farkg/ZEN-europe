
from pathlib import Path
import geopandas as gpd
from zen_creator import Dataset, MetaData


class NUTS2013(Dataset[gpd.GeoDataFrame]):
    name = "nuts_2013"
    
    def _set_metadata(self) -> MetaData:
        return MetaData(
            name=self.name,
            title="Territorial units for statistics (NUTS), 2013",
            author=["Eurostat"],
            publication="GISCO geographical database",
            publication_year=2013,
            url="https://ec.europa.eu/eurostat/web/gisco/geodata/statistical-units/territorial-units-statistics",
            note=(
                "2013 denotes the NUTS version, not a verified publication year. "
                "Region polygons at 1:1 million scale, EPSG:4326."
            ),
        )

    def _set_path(self) -> Path:
        if self.source_path is None:
            raise ValueError("A source_path is required.")
        return (self.source_path / "01-energy_system" / "NUTS2013" / "NUTS_RG_01M_2013_4326.gpkg")

    def _set_data(self) -> gpd.GeoDataFrame:
        return gpd.read_file(self.path)