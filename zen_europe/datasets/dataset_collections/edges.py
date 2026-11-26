from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, cast

import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path
    from zen_creator import Dataset, Element, EnergySystem, TransportTechnology

from zen_creator import Attribute, DatasetCollection, AssumptionInformation
from zen_creator.utils.attribute import SourceInformation

from zen_europe.datasets.datasets.energy_system.nuts_shp import NUTSshp
from zen_europe.datasets.datasets.energy_system.tyndp_edges import TYNDP_2020_edges
from zen_europe.datasets.dataset_collections.power_grid import PowerGrid

from zen_europe.utils.spatial_representation import (
    add_country_connections,
    apply_edge_adjustments,
    check_edge_network,
    edge_table,
    get_adjacent_edges,
    get_infrastructure_edges,
)


class Edges(DatasetCollection):
    """For creating edges in ZEN-garden."""

    name = "edges"

    def __init__(self, source_path: Path | str | None):
        super().__init__(source_path=source_path)

    def _get_data(self) -> Dict[str, Dataset[Any]]:
        """Load all available data sources."""

        if self.source_path is None:
            raise ValueError("source_path must be set to load the dataset collection.")

        return {
            "nuts_shp": NUTSshp(self.source_path),
            "tyndp_2020_edges": TYNDP_2020_edges(self.source_path),
            "power_grid": PowerGrid(self.source_path),
        }

    def get_set_edges(self, element: EnergySystem) -> Attribute:
        """
        Creates edges.

        Nuts_edges uses adjacency of different NUTS regions to set edges.
        TYNDP_edges uses existing data from TYNDP to set edges.
        This function takes the union of both edge types.
        """

        nuts_dataset = cast(NUTSshp, self.data["nuts_shp"])
        tyndp_dataset = cast(TYNDP_2020_edges, self.data["tyndp_2020_edges"])

        nuts_edges = nuts_dataset.get_set_edges(element).df
        tyndp_edges = tyndp_dataset.get_set_edges(element).df

        set_edges = pd.concat([nuts_edges, tyndp_edges]).drop_duplicates().sort_index()

        # Create edges
        attr = element.set_edges
        return attr.set_data(
            default_value=None,
            df=set_edges,
            source=SourceInformation(
                description=(
                    "Edges are constructed in two steps: first, NUTS0 "
                    "countries that share a border are assumed to be "
                    "connected by an edge [NUTSshp]; "
                    "second, transmission edges from "
                    "TYNDP are added to this adjacency-based network."
                    "[tyndp_2020_edges]"
                ),
                metadata=self.metadata,
            ),
        )

    def get_edges_offshore(self, element: Element, set_nodes: list[str]) -> pd.Index:
        """
        Gets the edges of the energy system that cross the sea.

        Edges are created both between countries that share a border and
        between countries that are connected by transmission infrastructure, so
        the edges that are not an adjacency edge of set_nodes are the ones that
        do not connect two adjacent countries.
        """
        set_edges = element.model.energy_system.set_edges.df
        if set_edges is None:
            raise ValueError("The offshore edges cannot be determined, because the energy system of the model defines no edges.")
        if hasattr(element.model, "spatial_representation"):
            edges_adjacent = get_adjacent_edges(element.model.spatial_representation)
        else:
            nuts_dataset = cast(NUTSshp, self.data["nuts_shp"])
            edges_adjacent = nuts_dataset.get_set_edges_adjacent(set_nodes)
        edges_offshore = set_edges.index.difference(edges_adjacent.index)
        edges_offshore.name = "edge"
        return edges_offshore

    def get_capacity_limit_offshore(self, element: TransportTechnology) -> Attribute:
        """
        Gets the capacity limit of a transport technology that cannot be built
        offshore.

        The capacity limit is 0 on the edges that cross the sea, while the
        default value of the attribute applies on all other edges.
        """
        edges_offshore = self.get_edges_offshore(
            element, element.model.config.system.set_nodes
        )
        attr = element.capacity_limit
        if edges_offshore.empty:
            return attr
        capacity_limit = pd.Series(
            data=0.0, index=edges_offshore, name="capacity_limit"
        )
        return attr.set_data(
            df=capacity_limit,
            source=SourceInformation(
                description=(
                    f"{element.name} cannot be built on the edges that do not "
                    f"connect two adjacent countries, so its capacity limit is "
                    f"0 on those {len(edges_offshore)} edges."
                ),
                metadata=self.metadata,
            ),
        )
    
    def get_tyndp_country_pairs(self) -> list[tuple[str, str]]:
        """Return unique country pairs from the retained TYNDP lines."""
        dataset = cast(TYNDP_2020_edges, self.data["tyndp_2020_edges"])
        nodes = dataset.data["nodes"]
        lines = dataset.data["edges"]
        lines = lines.loc[~lines["line_id"].str.contains("Exp", na=False)]
    
        country_of = nodes.set_index("node_id")["country"]
        if not country_of.index.is_unique:
            countries_per_node = country_of.groupby(level=0).nunique()
            if (countries_per_node > 1).any():
                raise ValueError("A TYNDP node ID belongs to multiple countries.")
            country_of = country_of.loc[~country_of.index.duplicated()]
    
        country_a = lines["node_a"].map(country_of).replace({"GR": "EL", "GB": "UK"})
        country_b = lines["node_b"].map(country_of).replace({"GR": "EL", "GB": "UK"})
        if country_a.isna().any() or country_b.isna().any():
            raise ValueError("TYNDP lines contain endpoints without a country mapping.")
    
        return sorted({tuple(sorted((a, b))) for a, b in zip(country_a, country_b) if a != b})
    
    def get_set_edges_spatial(self, element: EnergySystem) -> Attribute:
        representation = element.model.spatial_representation
        settings = element.settings.region
        
        # Infrastructure collections participating in the shared topology.
        infrastructure_sources = {"power_grid": self.data["power_grid"]}
        
        # 1. Adjacency and resolved infrastructure.
        adjacent = get_adjacent_edges(representation)
        infrastructure, infrastructure_reports = get_infrastructure_edges(representation,infrastructure_sources)
        edges = edge_table([*adjacent.itertuples(index=False, name=None), *infrastructure.itertuples(index=False, name=None)])
        
        # 2. Collect all country-level backup requests with their provenance.
        requests_by_source = {
            "tyndp_2020_edges": self.get_tyndp_country_pairs(),
            "legacy_country_connections": [("NO", "FR"), ("NO", "BE"), ("SE", "LT")]
            }
        
        for source in infrastructure_sources.values():
            for name, pairs in source.get_planning_country_pairs().items():
                requests_by_source.setdefault(name, []).extend(pairs)
        
        pair_sources = {}
        
        for source_name, pairs in requests_by_source.items():
            for country_a, country_b in pairs:
                if country_a == country_b:
                    continue
        
                pair = tuple(sorted((country_a, country_b)))
                pair_sources.setdefault(pair, set()).add(source_name)
        
        # One backup stage; existing country connections are not duplicated.
        edges, country_additions = add_country_connections(edges,list(pair_sources),representation,pair_sources=pair_sources)
        
        # 3. User edits remain last.
        edges = apply_edge_adjustments(edges, representation, settings)
        check_edge_network(edges, representation)
        
        dataset = cast(TYNDP_2020_edges,self.data["tyndp_2020_edges"])
        metadata = dict(representation.metadata)
        metadata[dataset.name] = dataset.metadata
        
        for name, source in infrastructure_sources.items():
            metadata[name] = source.metadata
        
        description = (
            "Touching target polygons are connected in both directions. "
            "Connections from the infrastructure sources are combined with "
            "the adjacency network, removing duplicate ordered region pairs. "
            "Missing country connections requested by the country-level "
            "sources use the closest retained target polygons by distance "
            "in EPSG:3035. User-specified directed additions and removals "
            "are applied last."
        )
        
        for name, report in infrastructure_reports.items():
            description += (f"\nInfrastructure source {name}: " + report["description"])
        
        description += ("\nCountry-connection sources checked: " + ", ".join(requests_by_source) + ".")
        
        if not country_additions:
            description += "\nNo country-level backup connections were needed."
        
        attr = element.set_edges
        
        attr.set_data(
            default_value=None,
            df=edges,
            source=SourceInformation(description=description,metadata=metadata),
        )
        
        for name, report in infrastructure_reports.items():
            for assumption in report["assumptions"]:
                attr.add_source(AssumptionInformation(description=f"{name}: {assumption}"))
        
        if country_additions:
            attr.add_source(
                AssumptionInformation(
                    description=("Country-level backup connections added before user edits:\n" + "\n".join(country_additions)),
                )
            )
        
        if settings.add_edges or settings.remove_edges:
            attr.add_source(
                AssumptionInformation(
                    description=(
                        f"Directed additions: {settings.add_edges}. Directed removals, applied last: {settings.remove_edges}."
                    ),
                )
            )
        
        return attr
