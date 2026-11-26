from dataclasses import dataclass, field
import warnings
from pathlib import Path
import pandas as pd
import geopandas as gpd
from zen_creator import MetaData, SourceInformation
from zen_europe.datasets.dataset_collections.geometry_sources import (
    GeometrySource, get_geometry_source, SUPPORTED_COUNTRIES
)
from shapely.validation import make_valid

@dataclass
class SpatialRepresentation:
    geometries: gpd.GeoDataFrame
    geometry_source: str
    metadata: MetaData | dict[str, MetaData]
    country_coverage: dict[str, bool | None] = field(default_factory=dict)
    country_gaps: gpd.GeoDataFrame = field(default_factory=lambda: gpd.GeoDataFrame(geometry=[],index=pd.Index([], name="country")))

    @property
    def node_ids(self) -> list[str]:
        return self.geometries.index.tolist()


def prepare_country_geometries(source: GeometrySource, settings, source_path: Path) -> GeometrySource:
    """Apply country scope and fixed-level country overwrites."""

    selected_countries = set(settings.selected_countries)
    overwrites = {}

    # Collect the requested country overwrites.
    for level in range(4):
        for country in getattr(settings, f"NUTS{level}_countries"):
            if country in overwrites:
                raise ValueError(f"{country} is listed more than once in country overwrites.")

            if selected_countries and country not in selected_countries:
                raise ValueError(f"Overwrite country {country} is outside selected_countries.")

            overwrites[country] = level

    # Work on a copy of the base geometries.
    regions = source.regions.copy()

    # Version-specific options may not yet have this column.
    if "source_version" not in regions.columns:
        regions["source_version"] = source.name

    # Normalize single-source and combined citations into a dictionary.
    if isinstance(source.metadata, dict):
        metadata = dict(source.metadata)
    else:
        metadata = {source.name: source.metadata}

    # Restrict the base to the requested country scope.
    if selected_countries:
        regions = regions.loc[regions["country"].isin(selected_countries)].copy()

    # Remove every base candidate of an overwritten country.
    regions = regions.loc[~regions["country"].isin(overwrites)].copy()

    parts = [regions]

    # Load each requested replacement level once.
    for level in sorted(set(overwrites.values())):
        countries = {
            country for country, requested_level in overwrites.items()
            if requested_level == level
        }

        replacement = get_geometry_source(f"NUTS{level}", source_path)

        replacement_regions = replacement.regions.loc[replacement.regions["country"].isin(countries)].copy()

        missing = countries - set(replacement_regions["country"])

        if missing:
            raise ValueError(f"No replacement geometries for: {sorted(missing)}")

        if replacement_regions.crs != source.regions.crs:
            raise ValueError("Base and replacement geometries must use the same CRS.")

        parts.append(replacement_regions)
        metadata.update(replacement.metadata)
        
    available_countries = {country for part in parts for country in part["country"]}
    
    missing = selected_countries - available_countries
    
    if missing:
        raise ValueError(f"Selected countries have no geometries: {sorted(missing)}")
    
    if not selected_countries and source.name.startswith("NUTS"):
        missing_supported = (set(SUPPORTED_COUNTRIES) - available_countries)
    
        if missing_supported:
            warnings.warn(
                f"{source.name}: missing supported countries: {sorted(missing_supported)}. "
                "They will not be included. Use NUTS/NUTS0 or add country overwrites to include them.",
                UserWarning,
                stacklevel=2,
            )

    # Combine the remaining base and the replacements.
    nonempty_parts = [part for part in parts if not part.empty]

    if not nonempty_parts:
        raise ValueError("Country selection contains no geometries.")

    regions = gpd.GeoDataFrame(pd.concat(nonempty_parts, ignore_index=True), crs=source.regions.crs)

    # Remove citations whose geometries were filtered out or overwritten.
    metadata = {
        version: metadata[version]
        for version in regions["source_version"].unique()
    }

    return GeometrySource(
        regions=regions,
        name="country_selection",
        metadata=metadata,
    )


def select_included_nodes(source: GeometrySource, settings) -> GeometrySource:
    """Apply node choices independently for each mentioned country."""

    regions = source.regions.copy()

    if regions["node_id"].duplicated().any():
        raise ValueError("The candidate geometries contain duplicate node IDs.")

    # No explicit choices: retain the current candidates.
    if not settings.include_nodes:
        return source

    requested = set(settings.include_nodes)

    unknown = requested - set(regions["node_id"])
    if unknown:
        raise ValueError(f"Included IDs are absent from the current country candidates: {sorted(unknown)}")

    # Identify countries for which the user made explicit node choices.
    mentioned_countries = set(regions.loc[regions["node_id"].isin(requested),"country"])

    overwritten_countries = {country for level in range(4) for country in getattr(settings, f"NUTS{level}_countries")}

    # Explicit inclusion must not change a country overwrite.
    for country in sorted(mentioned_countries & overwritten_countries):
        fixed_nodes = set(regions.loc[regions["country"] == country,"node_id"])

        listed_nodes = requested & fixed_nodes

        if listed_nodes != fixed_nodes:
            raise ValueError(f"include_nodes must omit overwritten country {country} or list its complete replacement set. Missing IDs: {sorted(fixed_nodes - listed_nodes)}")

    # Keep unmentioned countries, plus explicitly requested nodes.
    keep = (~regions["country"].isin(mentioned_countries) | regions["node_id"].isin(requested))

    regions = regions.loc[keep].copy()

    # Country preparation already normalized metadata to a dictionary.
    metadata = {version: source.metadata[version] for version in regions["source_version"].unique()}

    return GeometrySource(
        regions=regions,
        name="node_inclusion",
        metadata=metadata,
    )


def apply_node_exclusions(source: GeometrySource, reference: GeometrySource, settings) -> GeometrySource:
    """Remove nodes after inclusion."""

    excluded = set(settings.exclude_nodes)

    unknown = excluded - set(reference.regions["node_id"])

    if unknown:
        raise ValueError(f"Unknown exclude_nodes in the country candidates: {sorted(unknown)}")

    regions = source.regions.loc[~source.regions["node_id"].isin(excluded)].copy()

    if regions.empty:
        raise ValueError("Node selection is empty after exclusions.")

    return GeometrySource(
        regions=regions,
        name=source.name,
        metadata=source.metadata,
    )


def resolve_node_overlaps(source: GeometrySource, settings) -> GeometrySource:
    """Keep coarser surviving nodes and report removed explicit choices."""

    if not settings.resolve_nuts_overlaps:
        return source

    removed_by = {}

    for country, country_regions in source.regions.groupby("country", sort=False):
        nodes = set(country_regions["node_id"])

        for node in sorted(nodes):
            # Search from the shortest prefix: the coarsest parent.
            for length in range(1, len(node)):
                parent = node[:length]

                if parent in nodes:
                    removed_by[node] = parent
                    break

    removed_explicit = sorted(set(settings.include_nodes or []) & set(removed_by))

    if removed_explicit:
        details = "; ".join(
            f"{node} (represented by {removed_by[node]})"
            for node in removed_explicit
        )

        warnings.warn(
            "Overlap resolution removed these include_nodes: "
            + details,
            UserWarning,
            stacklevel=2,
        )

    regions = source.regions.loc[~source.regions["node_id"].isin(removed_by)].copy()

    return GeometrySource(
        regions=regions,
        name=source.name,
        metadata=source.metadata,
    )


def check_spatial_gaps(reference,included,final,settings) -> tuple[dict[str, bool | None],dict[str, list[str]]]:
    """Assess hierarchy coverage and return missing reference leaves."""
    coverage = {country: None for country in reference["country"].unique()}

    # Coverage remains unknown when hierarchy checking is disabled.
    # Warn only where applied selections can affect coverage.
    if not settings.check_nuts_gaps:
        certain_gaps = []
        potential_gaps = []

        for country, country_regions in reference.groupby("country",sort=True):
            reference_ids = set(country_regions["node_id"])
            included_ids = set(included.loc[included["country"] == country,"node_id"])
            applied_exclusions = included_ids.intersection(settings.exclude_nodes)
            selection_changed = (included_ids != reference_ids)

            single_level_nuts = (
                country_regions["level"].nunique() == 1
                and country_regions["source_version"].nunique() == 1
                and country_regions["source_version"].astype(str).str.startswith("NUTS").all()
                )

            if applied_exclusions and single_level_nuts:
                certain_gaps.append(country)

            elif applied_exclusions or selection_changed:
                potential_gaps.append(country)

        if certain_gaps or potential_gaps:
            details = []

            if certain_gaps:
                details.append("Applied exclusions remove coverage from single-level NUTS sources in: " + ", ".join(certain_gaps) + ".")

            if potential_gaps:
                details.append("Node selection or applied exclusions may leave gaps in: " + ", ".join(potential_gaps) + ".")

            warnings.warn(
                "Country gap checking is disabled. "
                + " ".join(details)
                + " Gap geometries will not be identified. "
                "If coverage is incomplete, spatial aggregation "
                "cannot be assumed correct; some aggregation "
                "methods may assign data from omitted areas to "
                "retained regions. Enable gap checking when the "
                "source follows the required hierarchy.",
                UserWarning,
                stacklevel=2,
            )

        return coverage, {}

    inclusion_gaps = {}
    exclusion_gaps = {}
    gap_leaves = {}

    reference_nodes = {}
    reference_leaves = {}

    for country, country_regions in reference.groupby("country",sort=False):
        reference_ids = set(country_regions["node_id"])
        included_ids = set(included.loc[included["country"] == country,"node_id"])
        final_ids = set(final.loc[final["country"] == country,"node_id"])

        # Only prefixes that actually exist in the reference are parents.
        parents = {node[:length] for node in reference_ids for length in range(1, len(node)) if node[:length] in reference_ids}
        leaves = reference_ids - parents

        reference_nodes[country] = reference_ids
        reference_leaves[country] = leaves

        for leaf in sorted(leaves):
            ancestors = {leaf[:length] for length in range(1, len(leaf) + 1) if leaf[:length] in reference_ids}

            if not ancestors.intersection(included_ids):
                inclusion_gaps.setdefault(country, []).append(leaf)

            elif not ancestors.intersection(final_ids):
                exclusion_gaps.setdefault(country, []).append(leaf)

        missing = sorted(set(inclusion_gaps.get(country, [])) | set(exclusion_gaps.get(country, [])))

        coverage[country] = not missing

        if missing:
            gap_leaves[country] = missing

    def describe(gaps):
        descriptions = []

        for country, missing_leaves in gaps.items():
            reference_ids = reference_nodes[country]
            leaves = reference_leaves[country]

            remaining = set(missing_leaves)
            compact_nodes = []

            for node in sorted(reference_ids,key=lambda node: (len(node), node)):
                branch_leaves = {leaf for leaf in leaves if leaf.startswith(node)}

                if (branch_leaves and branch_leaves.issubset(remaining)):
                    compact_nodes.append(node)
                    remaining.difference_update(branch_leaves)

            descriptions.append(f"{country}: {', '.join(compact_nodes)}")

        return "; ".join(descriptions)

    # enabled-check feedback.
    if exclusion_gaps:
        warnings.warn("Explicit exclusions leave gaps. " + describe(exclusion_gaps),UserWarning,stacklevel=2)

    if inclusion_gaps:
        message = ("include_nodes leaves gaps. " + describe(inclusion_gaps))

        if settings.selected_countries:
            raise ValueError(message)

        warnings.warn(message, UserWarning, stacklevel=2)

    return coverage, gap_leaves

def repair_node_geometries(source: GeometrySource) -> GeometrySource:
    """Validate selected node polygons and repair invalid geometries."""

    regions = source.regions.copy()
    
    if regions.crs is None:
        raise ValueError("Node geometries must have a declared CRS.")

    # Missing, empty or non-polygon geometries cannot define target regions.
    usable = (regions.geometry.notna() & ~regions.geometry.is_empty & regions.geometry.geom_type.isin(["Polygon", "MultiPolygon"]))

    if not usable.all():
        raise ValueError(f"Missing, empty or non-polygon node geometries: {regions.loc[~usable, 'node_id'].tolist()}")

    # Record repairs separately from the original source citation.
    regions["geometry_processing"] = "none"

    invalid = ~regions.geometry.is_valid

    if invalid.any():
        repaired_ids = regions.loc[invalid, "node_id"].tolist()

        regions.loc[invalid, "geometry"] = (regions.loc[invalid, "geometry"].apply(make_valid))

        # A repair must still produce a usable, valid polygon geometry.
        repaired = regions.loc[invalid, "geometry"]

        successful = (
            repaired.notna()
            & ~repaired.is_empty
            & repaired.is_valid
            & repaired.geom_type.isin(["Polygon", "MultiPolygon"])
        )

        if not successful.all():
            failed_ids = regions.loc[successful.index[~successful], "node_id"].tolist()

            raise ValueError(f"Geometry repair did not produce valid, non-empty Polygon or MultiPolygon geometries for: {failed_ids}")

        regions.loc[invalid, "geometry_processing"] = "make_valid"

        warnings.warn(
            f"Invalid node geometries repaired with make_valid: {repaired_ids}",
            UserWarning,
            stacklevel=2,
        )

    return GeometrySource(
        regions=regions,
        name=source.name,
        metadata=source.metadata,
    )


def build_country_gaps(reference: GeometrySource, gap_leaves: dict[str, list[str]]) -> gpd.GeoDataFrame:
    """Merge detected missing leaves into one gap geometry per country."""
    if not gap_leaves:
        return gpd.GeoDataFrame(geometry=[], index=pd.Index([], name="country"), crs=reference.regions.crs)

    missing_ids = {node_id for country_nodes in gap_leaves.values() for node_id in country_nodes}
    missing_regions = reference.regions.loc[reference.regions["node_id"].isin(missing_ids)].copy()

    # These polygons were not selected as final nodes, so validate/repair them before using them as spatial mapping regions.
    gap_source = repair_node_geometries(GeometrySource(regions=missing_regions, name="country_gaps", metadata=reference.metadata))

    return (gap_source.regions[["country", "geometry"]].dissolve(by="country"))


def resolve_spatial_representation(settings, source_path: Path) -> SpatialRepresentation:
    """Interpret spatial settings and return the final target geometries."""

    base = get_geometry_source(settings.geometry_source, source_path)
    missing_country = (base.regions["country"].isna() | base.regions["country"].eq(""))
    if missing_country.any():
        raise ValueError(f"Every source node needs a country: {base.regions.loc[missing_country, 'node_id'].tolist()}")

    countries = prepare_country_geometries(base, settings, source_path)

    included = select_included_nodes(countries, settings)

    excluded = apply_node_exclusions(included, countries, settings)

    final = resolve_node_overlaps(excluded, settings)

    if final.regions.empty:
        raise ValueError("The final spatial representation contains no nodes.")

    country_coverage, gap_leaves = check_spatial_gaps(countries.regions, included.regions, final.regions, settings)
    
    final = repair_node_geometries(final)
    
    country_gaps = build_country_gaps(countries, gap_leaves)

    metadata = {version: countries.metadata[version] for version in final.regions["source_version"].unique()}

    return SpatialRepresentation(
        geometries=final.regions.set_index("node_id").copy(),
        geometry_source=settings.geometry_source,
        metadata=metadata,
        country_coverage=country_coverage,
        country_gaps=country_gaps,
    )


def get_node_coordinates(representation: SpatialRepresentation, method: str) -> tuple[pd.DataFrame, SourceInformation]:
    """Calculate node coordinates and describe their sources and method."""

    descriptions = {
        "centroid": (
            "For each selected node, the centroid of its largest polygon "
            "component is used as the node location. The largest component "
            "is selected by area and its centroid is calculated in "
            "ETRS89-LAEA Europe (EPSG:3035). The resulting points are "
            "transformed to WGS84 (EPSG:4326) and provided as longitude "
            "and latitude. Centroids may lie outside their regions."
        ),
        "representative_point": (
            "For each selected node, an interior point of its largest "
            "polygon component is used as the node location. The largest "
            "component is selected by area and its point is calculated "
            "using representative_point() in ETRS89-LAEA Europe "
            "(EPSG:3035). The resulting points are transformed to "
            "WGS84 (EPSG:4326) and provided as longitude and latitude."
        ),
    }

    regions = representation.geometries

    # Calculate using a projected working copy.
    working = regions.geometry.to_crs(epsg=3035).copy()

    # Use the largest polygon component.
    for node_id, geometry in working.items():
        if geometry.geom_type == "MultiPolygon":
            working.loc[node_id] = max(geometry.geoms, key=lambda polygon: polygon.area)

    # Apply the selected point method.
    if method == "centroid":
        points = working.centroid
    
    elif method == "representative_point":
        points = working.representative_point()
    
    else:
        raise ValueError(
            f"Unknown node_coordinate_method {method!r}. "
            f"Choose from {list(descriptions)}."
        )
    
    points = points.to_crs(epsg=4326)
    
    if method == "centroid":
        inside = points.within(regions.geometry.to_crs(epsg=4326))
    
        if not inside.all():
            warnings.warn(
                "Centroid points are outside or on the boundary of their target polygons: "
                f"{regions.index[~inside].tolist()}. "
                "Use node_coordinate_method='representative_point' if interior points are required.",
                UserWarning,
                stacklevel=2,
            )
    
    # Construct the coordinate table.
    coordinates = pd.DataFrame({"lon": points.x, "lat": points.y})
    coordinates.index = coordinates.index.rename("node")

    # Document the resulting nodes and their geometry sources.
    lines = ["Geometry sources and selected nodes:"]

    for version, group in regions.groupby("source_version", sort=True):
        lines.append(f"{version}: {', '.join(sorted(group.index))}")
        
    repaired_nodes = regions.index[regions["geometry_processing"] == "make_valid"].tolist()
    
    if repaired_nodes:
        lines.append("Geometry repair: shapely.make_valid applied to " + ", ".join(sorted(repaired_nodes)) + ".")

    lines.append("\n" + descriptions[method])

    source = SourceInformation(description="\n".join(lines), metadata=representation.metadata)

    return coordinates, source


def edge_table(pairs) -> pd.DataFrame:
    """Build the existing edge table from ordered endpoint pairs."""
    edges = pd.DataFrame(list(pairs), columns=["node_from", "node_to"])
    edges = edges.drop_duplicates().sort_values(["node_from", "node_to"])
    edges.index = pd.Index([f"{a}-{b}" for a, b in edges.itertuples(index=False, name=None)], name="edge")
    if edges.index.has_duplicates:
        raise ValueError("Node IDs produce ambiguous edge names when joined with '-'.")
    return edges


def get_adjacent_edges(representation: SpatialRepresentation) -> pd.DataFrame:
    """Connect touching target polygons in both directions."""
    regions = representation.geometries
    pairs = []

    for node_from, geometry in regions.geometry.items():
        neighbours = regions.index[regions.geometry.touches(geometry)]
        pairs.extend((node_from, node_to) for node_to in neighbours if node_to != node_from)

    return edge_table(pairs)


def get_infrastructure_edges(representation: SpatialRepresentation, sources) -> tuple[pd.DataFrame, dict]:
    """Combine region connections from infrastructure sources.

    sources maps source names to collections.

    Each collection supplies:
        get_region_pairs(representation) -> (pairs, report)

    pairs contains node_from and node_to.
    report contains description and assumptions.

    Sources perform their own data interpretation and mapping using
    shared spatial helpers. This function combines their topology
    without adding or reversing connections itself.
    """
    pairs = []
    reports = {}

    for name, source in sources.items():
        source_edges, report = source.get_region_pairs(representation)
        pairs.extend(source_edges[["node_from", "node_to"]].itertuples(index=False, name=None))
        reports[name] = report
    return edge_table(pairs), reports

def add_country_connections(edges: pd.DataFrame, country_pairs, representation: SpatialRepresentation, *, pair_sources=None) -> tuple[pd.DataFrame, list[str]]:
    """Fill missing country connections using the nearest target polygons."""
    regions = representation.geometries
    projected = regions.to_crs(epsg=3035)
    country_of = regions["country"]
    represented = set(country_of)
    pairs = set(edges.itertuples(index=False, name=None))
    connected = {
        tuple(sorted((country_of.loc[a], country_of.loc[b])))
        for a, b in pairs
        if country_of.loc[a] != country_of.loc[b]
    }
    requested = sorted({tuple(sorted(pair)) for pair in country_pairs})
    additions = []

    for country_a, country_b in requested:
        country_pair = (country_a, country_b)
        if country_a == country_b:
            continue
        if country_a not in represented or country_b not in represented:
            continue
        if country_pair in connected:
            continue

        nodes_a = sorted(regions.index[country_of == country_a])
        nodes_b = sorted(regions.index[country_of == country_b])
        best = None

        for node_a in nodes_a:
            distances = projected.loc[nodes_b].geometry.distance(projected.loc[node_a, "geometry"])
            for node_b, distance in distances.items():
                candidate = (float(distance), node_a, node_b)
                if best is None or candidate < best:
                    best = candidate

        distance, node_a, node_b = best
        pairs.update([(node_a, node_b), (node_b, node_a)])
        connected.add(country_pair)
        additions.append(
            f"{country_a}-{country_b}: {node_a}-{node_b} "
            f"(minimum polygon distance {distance / 1000:.2f} km)"
        )
        if pair_sources:
            additions[-1] += (" [sources: " + ", ".join(sorted(pair_sources[country_pair])) + "]")

    return edge_table(pairs), additions


def apply_edge_adjustments(edges: pd.DataFrame, representation: SpatialRepresentation, settings) -> pd.DataFrame:
    """Apply directed additions followed by directed removals."""
    nodes = set(representation.node_ids)
    pairs = set(edges.itertuples(index=False, name=None))

    for action, requests in (("add", settings.add_edges), ("remove", settings.remove_edges)):
        for node_from, node_to in requests:
            unknown = {node_from, node_to} - nodes
            if unknown:
                raise ValueError(f"Unknown endpoints in {action}_edges: {sorted(unknown)}")
            if node_from == node_to:
                raise ValueError(f"Self-connection in {action}_edges: {node_from}")

            pair = (node_from, node_to)
            if action == "add":
                pairs.add(pair)
            else:
                if pair not in pairs:
                    warnings.warn(
                        f"remove_edges: {node_from}-{node_to} was not present.",
                        UserWarning,
                        stacklevel=2,
                    )
                pairs.discard(pair)

    return edge_table(pairs)


def check_edge_network(edges: pd.DataFrame, representation: SpatialRepresentation) -> None:
    """Validate the edge table and report connectivity issues."""
    nodes = set(representation.node_ids)

    pairs = set(edges.itertuples(index=False, name=None))
    one_way = sorted((a, b) for a, b in pairs if (b, a) not in pairs)
    if one_way:
        warnings.warn(
            f"One-way edges with no reverse connection: {one_way}",
            UserWarning,
            stacklevel=2,
        )

    # A one-node model legitimately has no edges.
    if len(nodes) <= 1:
        return

    neighbours = {node: set() for node in nodes}
    for a, b in pairs:
        neighbours[a].add(b)
        neighbours[b].add(a)

    isolated = sorted(node for node in nodes if not neighbours[node])
    if isolated:
        warnings.warn(
            f"Isolated nodes with no edges: {isolated}",
            UserWarning,
            stacklevel=2,
        )

    remaining = set(nodes)
    components = []
    while remaining:
        pending = [min(remaining)]
        component = set()

        while pending:
            node = pending.pop()
            if node in component:
                continue
            component.add(node)
            pending.extend(neighbours[node] - component)

        remaining.difference_update(component)
        components.append(sorted(component))

    if len(components) > 1:
        warnings.warn(
            f"The network has {len(components)} disconnected components: "
            f"{components}",
            UserWarning,
            stacklevel=2,
        )
        
def load_pinned_source_regions(source_name: str, source_path: Path, node_ids: list[str]) -> tuple[gpd.GeoDataFrame, object]:
    """Load and repair source polygons without applying target settings."""
    source = get_geometry_source(source_name, source_path)
    regions = source.regions
    ids = regions["node_id"]
    missing = set(node_ids) - set(ids)
    if missing:
        raise ValueError(f"{source_name} has no polygons for {sorted(missing)}.")

    # Work on a new wrapper and frame: dataset readers can be cached.
    selected = GeometrySource(
        name=source.name,
        regions=regions.loc[ids.isin(node_ids)].copy(),
        metadata=source.metadata,
    )
    if selected.regions["node_id"].duplicated().any():
        raise ValueError(f"Duplicate source polygon IDs in {source_name}.")
    repaired = repair_node_geometries(selected)
    return repaired.regions.set_index("node_id").loc[node_ids], repaired.metadata


def same_nuts_classification(first: str, second: str) -> bool:
    """Compare registered pinned NUTS options."""
    from zen_europe.datasets.dataset_collections.geometry_sources import GEOMETRY_SOURCES

    def identity(label):
        prefix, separator, version = str(label).partition("_")

        if (label in GEOMETRY_SOURCES and prefix in ("NUTS", "NUTS0", "NUTS1", "NUTS2", "NUTS3") and separator and version.isdigit()):
            return version

        return None

    first_version = identity(first)

    return (first_version is not None and first_version == identity(second))