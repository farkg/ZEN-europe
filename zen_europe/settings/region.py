from typing import ClassVar

from pydantic import Field
from zen_creator.utils.settings import SettingsCategory


class RegionSettings(SettingsCategory):
    """Spatial scope of the model."""

    name: ClassVar[str] = "region"
    controls: ClassVar[dict[str, str]] = {}

    geometry_source: str = "NUTS0"
    
    selected_countries: list[str] = Field(default_factory=list)

    NUTS0_countries: list[str] = Field(default_factory=list)
    NUTS1_countries: list[str] = Field(default_factory=list)
    NUTS2_countries: list[str] = Field(default_factory=list)
    NUTS3_countries: list[str] = Field(default_factory=list)
    
    include_nodes: list[str] | None = None
    exclude_nodes: list[str] = Field(default_factory=list)
    check_nuts_gaps: bool = True
    resolve_nuts_overlaps: bool = True
    
    node_coordinate_method: str = "centroid"
    
    add_edges: list[tuple[str, str]] = Field(default_factory=list)
    remove_edges: list[tuple[str, str]] = Field(default_factory=list)