"""Spatial mapping tools.

SHARED CORE: overlap_pieces, hierarchy_mapping, apply_additive_mapping and
mapping_diagnostics are also used by the carbon path. Keep their contracts
stable when extending parameter methods.

ACTIVE CARBON ENTRY POINT: retained_population_fractions.

PARAMETER DRAFT ENTRY POINT: reaggregate(method="area" or "population").
No existing parameter setter calls it yet. Its orchestration can evolve
without changing the shared core or the carbon entry point.

All mapped values are additive totals. Intensive quantities, ratios, and
edge data need their own application rules, not this sum operation.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from zen_creator import AssumptionInformation, SourceInformation


# ---------------- General numerical helpers --------------------

def weighted_mean(values, weights):
    """Return the weighted mean of equally ordered one-dimensional inputs.

    Missing values must be handled by the caller.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if values.ndim != 1 or values.shape != weights.shape:
        raise ValueError("Values and weights must be matching 1D inputs.")
    if not np.isfinite(values).all() or not np.isfinite(weights).all():
        raise ValueError("Values and weights must be finite.")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Weights must be nonnegative with a positive sum.")

    return float(np.average(values, weights=weights))


# ---------------- Shared core: no dataset reads ----------------

def overlap_pieces(source_regions, target_regions):
    """Return positive-area intersections and their source-area fractions.

    Input polygons are already validated/repaired by the geometry layer.
    ESRI:54009 (Mollweide) is equal-area and supports the overseas territories
    included in some European countries. Only polygons are reprojected.
    """
    source = source_regions.to_crs("ESRI:54009")
    target = target_regions.to_crs("ESRI:54009")
    records = []
    for source_id, row in source.iterrows():
        candidates = target.sindex.query(row.geometry, predicate="intersects")
        for position in candidates:
            target_id = target.index[position]
            other = target.iloc[position]
            if row["country"] != other["country"]:
                continue
            intersection = row.geometry.intersection(other.geometry)
            if intersection.area > 0:
                records.append({
                    "source_id": source_id,
                    "target_id": target_id,
                    "country": row["country"],
                    "fraction": intersection.area / row.geometry.area,
                    "geometry": intersection,
                })
    return gpd.GeoDataFrame(
        records,
        columns=["source_id", "target_id", "country", "fraction", "geometry"],
        geometry="geometry", crs="ESRI:54009",
    )


def hierarchy_mapping(source_ids, target_ids):
    """Map complete NUTS3 source units to known same-vintage parent targets.

    The caller establishes provenance compatibility. This helper does not
    decide whether arbitrary custom names imply a real NUTS hierarchy.
    """
    return pd.DataFrame(
        [(source, target, 1.0) for source in source_ids for target in target_ids
         if str(source).startswith(str(target))],
        columns=["source_id", "target_id", "fraction"],
    )


def apply_additive_mapping(values, mapping, target_ids):
    """Apply source fractions to Series or DataFrame rows; preserve data columns."""
    series_input = isinstance(values, pd.Series)
    table = values.to_frame() if series_input else values
    rows = table.loc[mapping["source_id"]].copy()
    rows.index = mapping.index
    rows = rows.mul(mapping["fraction"], axis=0)
    rows["__target_id"] = mapping["target_id"]
    mapped = rows.groupby("__target_id", sort=False).sum(min_count=1)
    mapped.index.name = "node"
    absent = pd.Index(target_ids).difference(mapped.index)
    mapped = mapped.reindex(target_ids)
    # Geometrically uncovered targets receive zero; existing NaN data are not filled.
    mapped.loc[absent] = 0.0
    if series_input:
        return mapped.iloc[:, 0].rename(values.name)
    return mapped


def mapping_diagnostics(values, mapping, target_ids, tolerance=1e-9, target_groups=None):
    """Summarise split exposure from an existing mapping, without geometry work.

    target_groups maps target IDs to reporting groups (country, node or system).
    Omit it for one group per target. Each source row counts once per group.
    For DataFrames of the same quantity over years/scenarios, absolute values
    are summed across columns, producing one content-weighted summary per group.
    Different quantities/units should be evaluated in separate calls.

    Positive fractions contribute; tolerance < fraction < 1 - tolerance denotes
    a split. Tolerance changes this classification only, never mapping weights.
    """
    if not 0 <= tolerance < 0.5:
        raise ValueError("Diagnostic tolerance must lie between 0 and 0.5.")
    table = values.to_frame() if isinstance(values, pd.Series) else values
    magnitude = table.abs().sum(axis=1, min_count=1)
    groups = (pd.Series(list(target_ids), index=target_ids) if target_groups is None
              else pd.Series(target_groups).reindex(target_ids))
    contributing = mapping.loc[mapping["fraction"].gt(0)].copy()
    contributing["group"] = contributing["target_id"].map(groups)
    contributing["split"] = (
        contributing["fraction"].gt(tolerance)
        & contributing["fraction"].lt(1 - tolerance)
    )
    records = []
    for group in groups.unique():
        part = contributing.loc[contributing["group"].eq(group)]
        source_ids = part["source_id"].unique()
        split_ids = part.loc[part["split"], "source_id"].unique()
        total = magnitude.loc[source_ids].sum(min_count=1) if len(source_ids) else 0.0
        affected = magnitude.loc[split_ids].sum(min_count=1) if len(split_ids) else 0.0
        records.append({
            "scope": group,
            "contributing_source_value": total,
            "split_source_value": affected,
            "disaggregation_share": affected / total if total > 0 else np.nan,
        })
    return pd.DataFrame(records).set_index("scope")


def _allocation_source(description, metadata):
    """Use the repo's existing reporting objects; never write to an Attribute."""
    if metadata:
        return SourceInformation(description=description, metadata=metadata)
    return AssumptionInformation(description=description)


# ---------------- Population reference helpers ----------------
# Used by carbon and the parameter draft. Dataset loading is lazy.

def _population_reader(source_path=None):
    """Load GHSL using the supplied or standard raw-data directory."""
    from zen_europe.datasets.datasets.energy_system.ghsl_population import GHSLPopulation

    if source_path is None:
        source_path = (Path(__file__).resolve().parents[2] / "data" / "raw_data")

    return GHSLPopulation(source_path)


def _hierarchy_applies(target_regions, source_label, source_ids):
    from zen_europe.utils.spatial_representation import same_nuts_classification
    return (
        "source_version" in target_regions
        and all(
            same_nuts_classification(label, source_label)
            for label in target_regions["source_version"]
        )
        and all(any(str(s).startswith(str(t)) for s in source_ids) for t in target_regions.index)
    )


def _mapped_population(regions, reader, tolerance=1e-9):
    """Population per supplied polygon; does not use model-country shortcuts.

    Returns counts, full-source disaggregation diagnostics and source citations.
    Distinct input polygons are evaluated individually and may overlap.
    """
    counts, diagnostics, metadata = [], [], {reader.name: reader.metadata}
    for country, target in regions.groupby("country"):
        data = reader.data.loc[reader.data["country"].eq(country)]
        if data.empty:
            raise ValueError(f"GHSL population is unavailable for {country}.")
        label = data["geometry_source"].iloc[0]
        if _hierarchy_applies(target, label, data.index):
            mapping = hierarchy_mapping(data.index, target.index)
        else:
            source, citations = reader.load_source_regions(country)
            mapping = overlap_pieces(source, target)
            metadata.update(citations)
        values = data["population"]
        counts.append(apply_additive_mapping(values, mapping, target.index))
        diagnostics.append(mapping_diagnostics(values, mapping, target.index, tolerance))
    return (
        pd.concat(counts).reindex(regions.index),
        pd.concat(diagnostics),
        metadata,
    )


# ---------------- Active carbon entry point ----------------

def retained_population_fractions(representation, source_path, tolerance=1e-9):
    """Return country fractions, diagnostic rows and existing reporting objects.

    country_coverage=True is the resolver's hierarchy-based completeness
    result. None means the gap check was disabled; False means detected gaps.
    We trust custom reference coverage only under the user's hierarchy contract.
    """
    target = representation.geometries
    coverage = representation.country_coverage
    fractions, records, sources = {}, [], []
    reader = None

    for country, regions in target.groupby("country", sort=True):
        if coverage.get(country) is True:
            fractions[country] = 1.0
            records.append((country, "complete coverage", 1.0, 0.0))
            continue

        if reader is None:
            reader = _population_reader(source_path)
        data = reader.data.loc[reader.data["country"].eq(country)]
        if data.empty or data["population"].sum() <= 0:
            raise ValueError(f"No positive GHSL country denominator for {country}.")
        label = data["geometry_source"].iloc[0]
        metadata = {reader.name: reader.metadata}

        if coverage.get(country) is False and _hierarchy_applies(regions, label, data.index):
            # For retained scope only, multiple target IDs cannot double-count a leaf.
            included = [any(str(s).startswith(str(t)) for t in regions.index) for s in data.index]
            retained = data.loc[included, "population"].sum()
            share = 0.0
            method = "NUTS hierarchy"
        else:
            # Internal target boundaries do not split a country budget.
            scope = gpd.GeoDataFrame(
                {"country": [country]}, index=[country],
                geometry=[regions.geometry.union_all()], crs=regions.crs,
            )
            source, citations = reader.load_source_regions(country)
            mapping = overlap_pieces(source, scope)
            retained = apply_additive_mapping(data["population"], mapping, [country]).iloc[0]
            diagnostic = mapping_diagnostics(data["population"], mapping, [country], tolerance)
            share = diagnostic["disaggregation_share"].iloc[0]
            metadata.update(citations)
            metadata["target_geometry"] = representation.metadata
            method = "polygon area overlap"

        fraction = float(retained / data["population"].sum())
        fractions[country] = fraction
        records.append((country, method, fraction, share))
        if method == "polygon area overlap":
            description = (
                f"{country}: polygon area overlap, assumed uniform population density "
                f"within source regions; disaggregation share {share:.4g}; "
                f"retained population fraction {fraction:.6g}."
            )
            repaired = source.index[source["geometry_processing"].eq("make_valid")].tolist()
            if repaired:
                description += f" Source geometry repairs with make_valid: {repaired}."
        else:
            description = (
                f"{country}: population selected by the matching NUTS hierarchy; "
                f"retained population fraction {fraction:.6g}."
            )
        sources.append(SourceInformation(description=description, metadata=metadata))

    diagnostic = pd.DataFrame(records, columns=[
        "country", "method", "retained_fraction", "disaggregation_share"
    ]).set_index("country")
    complete = diagnostic.index[diagnostic["method"].eq("complete coverage")].tolist()
    if complete:
        sources.append(AssumptionInformation(
            description=f"Countries completely covered under the geometry source hierarchy: {complete}."
        ))
    return pd.Series(fractions, name="retained_fraction").rename_axis("country"), diagnostic, sources


# ---------------- Additive parameter mapping ----------------

def area_mapping(source_regions, target_regions):
    """Build fractions using compatible hierarchy or polygon overlap."""
    parts = []

    for country, target in target_regions.groupby("country",sort=False):
        source = source_regions.loc[source_regions["country"].eq(country)]

        labels = (source["source_version"].unique() if "source_version" in source else [])

        if (len(labels) == 1 and _hierarchy_applies(target,labels[0],source.index)):
            mapping = hierarchy_mapping(source.index,target.index)
        else:
            mapping = overlap_pieces(source, target)[["source_id", "target_id", "fraction"]]

        parts.append(mapping)

    if parts:
        return pd.concat(parts, ignore_index=True)

    return pd.DataFrame(columns=["source_id", "target_id", "fraction"])

def population_reference(target_regions,source_path=None,tolerance=1e-9):
    """Return target counts, national counts, diagnostics and citation."""
    reader = _population_reader(source_path)

    counts = []
    diagnostics = []
    metadata = {reader.name: reader.metadata}

    for country, target in target_regions.groupby("country",sort=False):
        data = reader.data.loc[reader.data["country"].eq(country)]

        if data.empty or data["population"].sum() <= 0:
            raise ValueError(f"No positive GHSL population reference for {country}.")

        label = data["geometry_source"].iloc[0]

        if _hierarchy_applies(target, label, data.index):
            mapping = hierarchy_mapping(data.index,target.index)
        else:
            source, citations = reader.load_source_regions(country)
            mapping = overlap_pieces(source, target)
            metadata.update(citations)

        values = data["population"]

        counts.append(apply_additive_mapping(values,mapping,target.index))

        diagnostics.append(mapping_diagnostics(values,mapping,target.index,tolerance,target_groups=target["country"]))

    denominator = reader.data.groupby("country")["population"].sum()

    source = SourceInformation(
        description=(
            "GHSL 2020 population mapped to target regions; "
            "uniform population density within source regions "
            "where polygon overlap is required."
        ),
        metadata=metadata,
    )

    return (
        pd.concat(counts).reindex(target_regions.index),
        denominator,
        pd.concat(diagnostics),
        source,
    )

def _population_mapping(source_regions,target_regions,source_path,tolerance):
    """Return allocation fractions, spatial fractions and citations."""
    fractions = []
    spatial = []
    metadata = {}
    reader = None

    for country, target in target_regions.groupby("country", sort=False):
        source = source_regions.loc[source_regions["country"].eq(country)]
        labels = (source["source_version"].unique() if "source_version" in source else [])

        # Complete source units inside compatible target parents:
        # exact aggregation, without population weighting.
        if (len(labels) == 1 and _hierarchy_applies(target,labels[0],source.index)):
            mapping = hierarchy_mapping(source.index,target.index)
            fractions.append(mapping)
            spatial.append(mapping.copy())
            continue

        if source.empty:
            continue

        if reader is None:
            reader = _population_reader(source_path)

        data = reader.data.loc[reader.data["country"].eq(country)]

        if data.empty:
            raise ValueError(f"GHSL population is unavailable for {country}.")

        label = data["geometry_source"].iloc[0]
        metadata[reader.name] = reader.metadata

        if (_hierarchy_applies(source, label, data.index) and _hierarchy_applies(target, label, data.index)):
            # Both sets of regions can be described using GHSL leaves.
            population = data["population"]

            source_area = source.to_crs("ESRI:54009").geometry.area
            target_area = target.to_crs("ESRI:54009").geometry.area

            records = []
            shapes = []

            for source_id in source.index:
                for target_id in target.index:
                    if str(source_id).startswith(str(target_id)):
                        weight = 1.0
                        area_fraction = 1.0

                    elif str(target_id).startswith(str(source_id)):
                        denominator = population.loc[population.index.str.startswith(str(source_id))].sum()

                        if denominator <= 0:
                            raise ValueError(
                                "Population allocation is undefined "
                                f"for source {source_id} with zero "
                                "reference population."
                            )

                        numerator = population.loc[population.index.str.startswith(str(target_id))].sum()
                        weight = numerator / denominator
                        area_fraction = (target_area.loc[target_id] / source_area.loc[source_id])

                    else:
                        continue

                    records.append((source_id, target_id, weight))
                    shapes.append((source_id, target_id, area_fraction))

            fractions.append(pd.DataFrame(records,columns=["source_id","target_id","fraction"]))
            spatial.append(pd.DataFrame(shapes,columns=["source_id","target_id","fraction"]))

        else:
            # Arbitrary source-target intersections.
            pieces = overlap_pieces(source, target)
            mapping = pieces[["source_id", "target_id", "fraction"]].copy()
            spatial.append(mapping.copy())

            if not pieces.empty:
                source_counts, _, citations = _mapped_population(source,reader,tolerance)
                metadata.update(citations)
                intersections = pieces[["country", "geometry"]].copy()
                intersections.index = pd.Index(range(len(intersections)),name="intersection")
                intersection_counts, _, citations = (_mapped_population(intersections,reader,tolerance))
                metadata.update(citations)

                denominator = pieces["source_id"].map(source_counts)

                if denominator.le(0).any():
                    raise ValueError(
                        "Population allocation is undefined for an "
                        "intersecting source polygon with zero "
                        "reference population."
                    )

                mapping["fraction"] = (intersection_counts.to_numpy() / denominator.to_numpy())

            fractions.append(mapping)

    empty = pd.DataFrame(columns=["source_id", "target_id", "fraction"])

    return (
        pd.concat(fractions, ignore_index=True)
        if fractions else empty.copy(),
        pd.concat(spatial, ignore_index=True)
        if spatial else empty.copy(),
        metadata,
    )

def reaggregate(
    values,
    source_regions,
    target_regions,
    method="area",
    source_path=None,
    tolerance=1e-9,
    source_metadata=None,
    target_metadata=None,
    diagnostic_scope="country",
):
    """
    Return mapped additive values, diagnostics and reporting information.
    
    Inputs are prepared by the caller: unique IDs, finite additive values,
    declared CRS and country labels, and suitable target coverage.
    Geometry validation and overlap checks are not repeated here.
    """

    source_regions = source_regions.loc[values.index]

    if diagnostic_scope == "country":
        groups = target_regions["country"]

    elif diagnostic_scope == "node":
        groups = pd.Series(target_regions.index,index=target_regions.index)

    elif diagnostic_scope == "system":
        groups = pd.Series("system",index=target_regions.index)

    else:
        raise ValueError(f"Unknown diagnostic scope: {diagnostic_scope!r}.")

    metadata = {}

    if source_metadata:
        metadata["parameter_source"] = source_metadata

    if target_metadata:
        metadata["target_geometry"] = target_metadata

    if method == "area":
        mapping = area_mapping(source_regions, target_regions)
        spatial_mapping = mapping

        description = (
            "Additive allocation by compatible NUTS hierarchy "
            "or polygon-area overlap; uniform density within "
            "source polygons for overlap allocation."
        )

    elif method == "population":
        mapping, spatial_mapping, citations = (
            _population_mapping(source_regions, target_regions, source_path, tolerance)
            )

        metadata.update(citations)

        description = (
            "Additive allocation by compatible NUTS hierarchy "
            "or GHSL 2020 population in source-target intersections; "
            "uniform population density within GHSL source regions "
            "where overlap is required."
        )

    else:
        raise ValueError(f"Unknown additive reaggregation method: {method!r}.")

    mapped = apply_additive_mapping(values,mapping,target_regions.index)

    diagnostic = mapping_diagnostics(values, spatial_mapping, target_regions.index, tolerance, target_groups=groups)
    diagnostic["method"] = method

    description += (
        " Disaggregation share by "
        + diagnostic_scope
        + " (full split source-value magnitudes / "
        "full contributing source-value magnitudes):\n"
        + diagnostic["disaggregation_share"].to_string()
    )

    return (
        mapped,
        diagnostic,
        _allocation_source(description, metadata),
    )

# UNUSED IN PRODUCTION.
# Optional validation for callers with unprepared external geometry/data.
# The current mapping workflow trusts inputs prepared by its callers.
# May be removed without changing the current production workflow.
def _check_mapping_inputs(values, source_regions, target_regions):
    """
    Optional validation for unprepared inputs; currently not called.
    """
    if (not values.index.is_unique or not source_regions.index.is_unique or not target_regions.index.is_unique):
        raise ValueError("Reaggregation requires unique source and target IDs.")

    table = (values.to_frame() if isinstance(values, pd.Series) else values)

    if not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError("Reaggregation values must be finite; handle missing data before mapping.")

    if source_regions.crs is None or target_regions.crs is None:
        raise ValueError("Source and target geometries need a declared CRS.")

    for regions in (source_regions, target_regions):
        if ("country" not in regions or regions["country"].isna().any()):
            raise ValueError("This country-bound mapping requires country labels on both geometry tables.")

    # Overlapping targets would count some source values more than once.
    target = target_regions.to_crs("ESRI:54009")

    for position, geometry in enumerate(target.geometry):
        candidates = target.sindex.query(geometry,predicate="intersects")

        for other in candidates:
            if (other > position and geometry.intersection(target.geometry.iloc[other]).area > 0):
                raise ValueError(f"Target polygons overlap: {target.index[position]}, {target.index[other]}.")


# ---------------- Point and connection mapping ----------------

def map_points_to_regions(points, regions, distance_crs="EPSG:3035"):
    """Assign every point to one of the supplied regions.

    Inputs:
        points:
            GeoDataFrame indexed by unique point identifiers.
        regions:
            GeoDataFrame indexed by unique region identifiers.
        distance_crs:
            Projected CRS used for nearest-region distances.
            EPSG:3035 is the default for European applications.

    Assignment:
        1. Use a region containing or touching the point.
        2. Otherwise use the nearest region.
        3. Resolve multiple matches or equal distances by alphabetical
           region identifier.

    Returns:
        assignments:
            Series indexed like points, containing region identifiers.
        nearest_point_ids:
            Index of points assigned by nearest-region distance because
            they did not intersect any supplied region.

    The function does not interpret countries or other grouping attributes.
    Inputs must have valid, nonempty geometries and declared CRSs.
    """
    if regions.empty:
        raise ValueError("Cannot map points without any target regions.")

    assignments = pd.Series(index=points.index, dtype=object, name="region_id")

    if points.empty:
        return assignments, points.index.copy()

    working_points = points.to_crs(regions.crs)

    # Use only identifiers and geometries, independently of other columns.
    point_geometries = gpd.GeoDataFrame(
        {"point_id": points.index.to_numpy()},
        geometry=working_points.geometry.to_numpy(),
        crs=regions.crs,
    )

    region_geometries = gpd.GeoDataFrame(
        {"region_id": regions.index.to_numpy()},
        geometry=regions.geometry.to_numpy(),
        crs=regions.crs,
    )

    # First assign containing or touching regions.
    matches = gpd.sjoin(
        point_geometries,
        region_geometries,
        how="inner",
        predicate="intersects",
    )

    matches = (matches.sort_values("region_id").drop_duplicates("point_id"))
    direct_assignments = (matches.set_index("point_id")["region_id"])
    assignments.loc[direct_assignments.index] = (direct_assignments)

    # Every remaining point receives its nearest region.
    nearest_point_ids = assignments.index[assignments.isna()]

    if len(nearest_point_ids):
        unmatched_points = point_geometries.loc[point_geometries["point_id"].isin(nearest_point_ids)]

        nearest = gpd.sjoin_nearest(
            unmatched_points.to_crs(distance_crs),
            region_geometries.to_crs(distance_crs),
            how="left",
        )

        nearest = (nearest.sort_values("region_id").drop_duplicates("point_id"))
        nearest_assignments = (nearest.set_index("point_id")["region_id"])
        assignments.loc[nearest_assignments.index] = (nearest_assignments)

    return assignments, nearest_point_ids


def map_connection_endpoints(connections, point_regions, from_column="bus0", to_column="bus1"):
    """Assign connection endpoints to regions.

    Original connection identifiers and columns are retained.

    Connections are omitted when:
        - an endpoint is absent from the supplied point mapping; or
        - both endpoints map to the same region.

    No values are redistributed.
    """
    mapped = connections.copy()
    mapped["node_from"] = (mapped[from_column].map(point_regions))
    mapped["node_to"] = (mapped[to_column].map(point_regions))
    mapped = mapped.dropna(subset=["node_from", "node_to"])

    return mapped.loc[mapped["node_from"] != mapped["node_to"]].copy()


def aggregate_connection_values(connections, value_columns):
    """Sum additive connection values by ordered region pair.

    Connections must already contain node_from and node_to.

    Parallel connections are summed. Opposite directions remain separate.
    Use this for additive totals such as capacity, not for distances,
    efficiencies or other intensive quantities.
    """
    return (
        connections
        .groupby(["node_from", "node_to"],sort=True)[list(value_columns)]
        .sum(min_count=1)
        )
