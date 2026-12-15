"""Generate a source-specific catalogue of disconnected regions.

For each registered geometry hierarchy, construct the full-scope network
at its finest available resolution using the shared topology builder.
Identify the component containing every supported country, then apply
conservative component retention across coarser regional boundaries.

The catalogue contains excluded fine regions and parents whose entire
finest-level coverage remains excluded. Connectivity refers to model
topology, independently of carrier-specific transmission capacities.

Generation overwrites the output catalogue.
"""

from pathlib import Path
import json
import re
import sys
from types import SimpleNamespace

import pandas as pd

# Relative to the repository root. None discovers all canonical sources.
SOURCE_PATH = "data/raw_data"
OUTPUT_PATH = "data/raw_data/01-energy_system/connectivity/disconnected_regions.json"
SOURCES = None  # Alternatively: ["NUTS_2024"] for a single-source run.


def repository_root():
    """Locate the repository containing this module."""
    return next(
        path for path in Path(__file__).resolve().parents
        if (path / "zen_europe").is_dir()
    )


class _EdgeTable:
    """Receive the existing edge collection's Attribute output in memory."""

    def set_data(self, *, df, **kwargs):
        self.df = df
        return self

    def add_source(self, source):
        return self


def retained_components(components, descendants, country_nodes, main_index):
    """Retain whole components reachable through connected coarser regions."""
    retained = {main_index}
    while True:
        connected = set().union(*(components[i] for i in retained))
        additions = set()
        for parent, children in descendants.items():
            if parent in country_nodes or not children.intersection(connected):
                continue
            for i, component in enumerate(components):
                if i in retained:
                    continue
                # Some component nodes are represented by this connected
                # parent; others remain outside it and can reach it.
                if children.intersection(component) and component - children:
                    additions.add(i)
        if not additions:
            return retained
        retained.update(additions)


def canonical_sources(source_path):
    """Discover full hierarchies, excluding latest and fixed-level aliases."""
    from zen_europe.datasets.dataset_collections.geometry_sources import (
        GEOMETRY_SOURCES,
    )

    names = []
    for name in GEOMETRY_SOURCES:
        if name == "NUTS" or re.fullmatch(r"NUTS[0-3](?:_\d{4})?", name):
            continue
        if name == "custom" and not (
            source_path / "01-energy_system" / "custom_geometry" / "CUSTOM.gpkg"
        ).exists():
            continue
        names.append(name)
    return sorted(names)


def source_hierarchy(name, source_path, latest):
    """Use the requested vintage; fill absent countries with default geometry."""
    import geopandas as gpd
    from zen_europe.datasets.dataset_collections.geometry_sources import (
        GeometrySource, SUPPORTED_COUNTRIES, get_geometry_source,
    )

    source = get_geometry_source(name, source_path)
    regions = source.regions.copy()
    regions = regions.loc[regions["country"].isin(SUPPORTED_COUNTRIES)].copy()
    regions["source_version"] = name
    metadata = (
        dict(source.metadata) if isinstance(source.metadata, dict)
        else {name: source.metadata}
    )
    missing = set(SUPPORTED_COUNTRIES) - set(regions["country"])
    if missing:
        supplement = latest.regions.loc[
            latest.regions["country"].isin(missing)
        ].to_crs(regions.crs)
        regions = gpd.GeoDataFrame(
            pd.concat([regions, supplement], ignore_index=True),
            geometry="geometry", crs=regions.crs,
        )
        metadata.update(latest.metadata)
        print("  Default-vintage context for absent countries: "
              + ", ".join(sorted(missing)), flush=True)
    return GeometrySource(regions=regions, name=name, metadata=metadata)


def analyse_source(name, hierarchy, edge_collection, settings):
    """Identify excluded regions at all hierarchy levels and group related IDs."""
    import networkx as nx
    from zen_europe.datasets.dataset_collections.geometry_sources import (
        GeometrySource, SUPPORTED_COUNTRIES,
    )
    from zen_europe.utils.spatial_reaggregation import hierarchy_mapping
    from zen_europe.utils.spatial_representation import (
        SpatialRepresentation, repair_node_geometries,
    )

    regions = hierarchy.regions.set_index("node_id", verify_integrity=True)
    ids = set(regions.index)
    parents = {
        node[:length]
        for node in ids
        for length in range(1, len(node))
        if node[:length] in ids
        and regions.at[node[:length], "country"] == regions.at[node, "country"]
    }
    leaves = regions.loc[sorted(ids - parents)].copy()
    mapping = hierarchy_mapping(leaves.index, regions.index)
    mapping = mapping.loc[
        mapping["source_id"].map(leaves["country"]).eq(
            mapping["target_id"].map(regions["country"])
        )
    ]
    descendants = mapping.groupby("target_id")["source_id"].agg(set).to_dict()

    repaired = repair_node_geometries(GeometrySource(
        regions=leaves.reset_index(), name=name, metadata=hierarchy.metadata,
    ))
    representation = SpatialRepresentation(
        geometries=repaired.regions.set_index("node_id"),
        geometry_source=name,
        metadata=hierarchy.metadata,
        country_coverage={country: True for country in SUPPORTED_COUNTRIES},
    )

    # The collection needs only these inputs and an Attribute-like receiver.
    # Its normal source selection, mapping, fallbacks and checks are reused.
    element = SimpleNamespace(
        model=SimpleNamespace(spatial_representation=representation),
        settings=settings,
        set_edges=_EdgeTable(),
    )
    edges = edge_collection.get_set_edges_spatial(element).df
    graph = nx.Graph()
    graph.add_nodes_from(leaves.index)
    graph.add_edges_from(edges[["node_from", "node_to"]].itertuples(
        index=False, name=None,
    ))
    components = sorted(
        (set(part) for part in nx.connected_components(graph)),
        key=lambda part: min(part),
    )
    countries = set(SUPPORTED_COUNTRIES)
    main_index = next(
        i for i, part in enumerate(components)
        if set(leaves.loc[sorted(part), "country"]) == countries
    )
    country_nodes = set(regions.index[regions["level"].eq(0)])
    retained = retained_components(
        components, descendants, country_nodes, main_index,
    )
    excluded_indices = set(range(len(components))) - retained
    excluded_leaves = set().union(*(components[i] for i in excluded_indices))
    eligible = {
        node for node, children in descendants.items()
        if node not in country_nodes
        and regions.at[node, "source_version"] == name
        and children <= excluded_leaves
    }

    # A parent containing more than one excluded component groups them
    # together. Groups can contain nested IDs: only represented IDs will
    # later be filtered, without removing a connected enclosing parent.
    groups = nx.Graph()
    groups.add_nodes_from(excluded_indices)
    component_of = {
        leaf: i for i in excluded_indices for leaf in components[i]
    }
    for node in eligible:
        indices = sorted({component_of[leaf] for leaf in descendants[node]})
        groups.add_edges_from(zip(indices, indices[1:]))
    excluded_components = []
    for indices in nx.connected_components(groups):
        members = set().union(*(components[i] for i in indices))
        listed = sorted(node for node in eligible if descendants[node] <= members)
        if listed:
            excluded_components.append(listed)
    excluded_components.sort(key=lambda group: group[0])

    rescued = len(retained) - 1
    print(
        f"  {len(leaves)} finest nodes; {len(components)} components; "
        f"{rescued} disconnected components retained by hierarchy.",
        flush=True,
    )
    for group in excluded_components:
        print("  Exclude: " + ", ".join(group), flush=True)
    if not excluded_components:
        print("  No exclusions.", flush=True)
    return {"excluded_components": excluded_components}


def generate_catalogue(source_path, output_path, sources=None):
    """Generate all requested entries, then overwrite the completed catalogue."""
    import zen_europe.model_creator  # Register normal settings and collections.
    from zen_creator.utils.settings import Settings
    from zen_europe.datasets.dataset_collections.edges import Edges
    from zen_europe.datasets.dataset_collections.geometry_sources import (
        get_geometry_source,
    )
    from zen_europe.settings.cache import set_active_cache_settings

    source_path, output_path = Path(source_path), Path(output_path)
    settings = Settings()
    settings.region.add_edges = []
    settings.region.remove_edges = []
    set_active_cache_settings(settings.cache)
    edge_collection = Edges(source_path=source_path)
    latest = get_geometry_source("NUTS", source_path)
    names = canonical_sources(source_path) if sources is None else list(sources)
    catalogue = {}
    for name in names:
        print(f"Analysing {name}...", flush=True)
        hierarchy = source_hierarchy(name, source_path, latest)
        catalogue[name] = analyse_source(
            name, hierarchy, edge_collection, settings,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(catalogue, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Catalogue written: {output_path}", flush=True)
    return catalogue


def main():
    root = repository_root()
    sys.path.insert(0, str(root))
    return generate_catalogue(root / SOURCE_PATH, root / OUTPUT_PATH, SOURCES)


if __name__ == "__main__":
    catalogue = main()
