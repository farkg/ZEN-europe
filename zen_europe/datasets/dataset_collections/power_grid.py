import geopandas as gpd
import pandas as pd
import warnings

from zen_creator import DatasetCollection

from zen_europe.datasets.datasets.technology.osm_power_grid import (
    OSMPowerBuses,
    OSMPowerLines,
    OSMPowerLinks,
)
from zen_europe.datasets.datasets.technology.iosn_candidate_units import (
    IoSNCandidateUnits,
)
from zen_europe.datasets.datasets.technology.tyndp_electricity_results import (
    TYNDPElectricityModellingResults,
)
from zen_europe.datasets.datasets.carrier.entsoe import ENTSOE
from zen_europe.utils.spatial_reaggregation import (
    aggregate_connection_values,
    map_connection_endpoints,
    map_points_to_regions,
    weighted_mean,
)

MAX_REALISTIC_NTC_RATIO = 2.0


class _PowerGridNTC(ENTSOE):
    """Isolate grid NTC requests from other ENTSO-E reader instances."""

    name = "entsoe_power_grid"


def ac_rating_to_mw(apparent_power_mva, power_fraction=1.0):
    """Approximate active-power reference from apparent-power rating. power_fraction=1 assumes unity power factor."""

    return apparent_power_mva * power_fraction


class PowerGrid(DatasetCollection):
    """Physical grid data and country-level planning connections."""

    name = "power_grid"

    def _get_data(self):
        return {
            "osm_power_buses": OSMPowerBuses(self.source_path),
            "osm_power_lines": OSMPowerLines(self.source_path),
            "osm_power_links": OSMPowerLinks(self.source_path),
            "iosn_candidate_units": IoSNCandidateUnits(self.source_path),
            "tyndp_electricity_modelling_results": (TYNDPElectricityModellingResults(self.source_path)),
            "entsoe_ntc": _PowerGridNTC(settings=None, set_nodes=[], source_path=self.source_path),
        }

    def _get_existing_border_data(self, settings, method):
        """Read and prepare full-scope existing country-border capacities."""
        reader = self.data["entsoe_ntc"]
        reader.settings = settings
        sources = reader.get_transmission_capacity_sources()
        borders, clusters = self.prepare_border_capacities(sources, method=method)
        return reader, sources, borders, clusters

    def get_bus_points(self):
        """Return bus locations with ZEN-europe country codes."""
        buses = self.data["osm_power_buses"].data.copy()

        buses["country"] = buses["country"].replace({"GB": "UK", "GR": "EL"})

        return gpd.GeoDataFrame(
            buses.drop(columns="geometry"),
            geometry=gpd.points_from_xy(buses["x"], buses["y"]),
            crs="EPSG:4326",
        )

    def get_connections(self):
        """
        Return physical connections with reference ratings in GW.
        These ratings are not the final modelled capacities.
        """
        country_of = (self.data["osm_power_buses"].data["country"].replace({"GB": "UK", "GR": "EL"}))
        ac = self.data["osm_power_lines"].data
        dc = self.data["osm_power_links"].data

        ac_connections = pd.DataFrame(
            {
                "bus0": ac["bus0"],
                "bus1": ac["bus1"],
                "rating_gw": ac_rating_to_mw(ac["s_nom"]) / 1000,
                "connection_type": "AC",
            },
            index=ac.index,
        )

        dc_connections = pd.DataFrame(
            {
                "bus0": dc["bus0"],
                "bus1": dc["bus1"],
                "rating_gw": dc["p_nom"] / 1000,
                "connection_type": "DC",
            },
            index=dc.index,
        )

        # Prefix identifiers to distinguish the two source tables.
        ac_connections.index = "AC:" + ac_connections.index.astype(str)
        dc_connections.index = "DC:" + dc_connections.index.astype(str)

        connections = pd.concat([ac_connections, dc_connections])
        connections.index.name = "connection_id"
        connections["country_from"] = connections["bus0"].map(country_of)
        connections["country_to"] = connections["bus1"].map(country_of)

        return connections

    def get_bus_region_mapping(self, representation):
        """Assign buses to retained regions or identified country gaps.

        Returns:
            mapping: assignments for buses of represented countries.
            nearest_bus_ids: buses requiring nearest-region assignment.
            omitted_bus_ids: buses assigned to identified gap regions.
        """
        regions = representation.geometries
        gaps = representation.country_gaps
        buses = self.get_bus_points()

        mappings = []
        nearest_ids = []
        omitted_ids = []

        for country, retained_regions in regions.groupby("country", sort=True):
            country_buses = buses.loc[buses["country"] == country]

            mapping_regions = retained_regions[["geometry"]].copy()

            if country in gaps.index:
                # Sort after ordinary IDs so retained polygons win
                # shared-boundary ties with the temporary gap region.
                gap_id = "\uffffgap:" + str(country)

                while gap_id in regions.index:
                    gap_id += ":"

                gap_region = gpd.GeoDataFrame(
                    geometry=[gaps.loc[country, "geometry"]],
                    index=[gap_id],
                    crs=gaps.crs,
                ).to_crs(regions.crs)

                mapping_regions = gpd.GeoDataFrame(
                    pd.concat([mapping_regions, gap_region]),
                    geometry="geometry",
                    crs=regions.crs,
                )

            country_mapping, country_nearest = map_points_to_regions(country_buses, mapping_regions)

            country_omitted = country_mapping.index[~country_mapping.isin(retained_regions.index)]

            mappings.append(country_mapping)
            nearest_ids.extend(country_nearest.tolist())
            omitted_ids.extend(country_omitted.tolist())

        if mappings:
            mapping = pd.concat(mappings)
        else:
            mapping = pd.Series(dtype=object, name="region_id")

        return (
            mapping,
            pd.Index(nearest_ids, name=buses.index.name),
            pd.Index(omitted_ids, name=buses.index.name),
        )

    def get_mapped_connections(self, representation):
        """Return physical connections between retained target regions.

        Connections incident to gap-assigned buses are discarded without
        redistribution. Connections internal to one region are omitted.
        """
        (bus_mapping, nearest_bus_ids, omitted_bus_ids) = self.get_bus_region_mapping(representation)

        retained_mapping = bus_mapping.loc[bus_mapping.isin(representation.geometries.index)]

        mapped = map_connection_endpoints(self.get_connections(),retained_mapping)

        return mapped, nearest_bus_ids, omitted_bus_ids


    def get_region_pairs(self, representation):
        """Return physical region pairs and their processing report."""
        mapped, nearest_bus_ids, omitted_bus_ids = (self.get_mapped_connections(representation))
        forward = mapped[["node_from", "node_to"]]
        reverse = forward.rename(columns={"node_from": "node_to", "node_to": "node_from"})[["node_from", "node_to"]]
        pairs = (
            pd.concat([forward, reverse], ignore_index=True)
            .drop_duplicates()
            .sort_values(["node_from", "node_to"])
            .reset_index(drop=True)
        )

        description = (
            "OSM AC-line and DC-link buses are assigned separately within "
            "each country to retained target regions or identified country "
            "gaps. Points outside those polygons are assigned to the nearest "
            "polygon. Multiple matches and equal-distance ties are resolved "
            "by alphabetical region identifier, with retained regions "
            "taking precedence over temporary gap regions. Buses assigned "
            "to gaps and their incident connections are discarded without "
            "redistribution. Connections within one target region are "
            "omitted. Parallel physical connections produce one region "
            "pair in each direction. "
            f"Buses assigned to identified gaps: {len(omitted_bus_ids)}."
        )
        assumptions = []

        if len(nearest_bus_ids):
            retained_nearest_ids = nearest_bus_ids.difference(omitted_bus_ids, sort=False)

            assumptions.append(
                f"{len(nearest_bus_ids)} OSM buses required nearest-region assignment. Of these, "
                f"{len(retained_nearest_ids)} were assigned to retained regions and "
                f"{len(nearest_bus_ids) - len(retained_nearest_ids)} "
                "to identified gaps. Nearest-assigned buses retained in the spatial scope: "
                + ", ".join(map(str, retained_nearest_ids)) + "."
            )

        unchecked_countries = sorted(
            country for country in representation.geometries["country"].unique()
            if representation.country_coverage.get(country) is None
        )

        if unchecked_countries:
            assumptions.append(
                "Country coverage was not checked for: "
                + ", ".join(unchecked_countries)
                + ". Bus allocation treats the supplied target regions "
                "as complete country coverage. If areas are omitted, "
                "buses from those areas may be assigned to retained regions "
                "because no gap geometries are available."
            )

        report = {
            "description": description,
            "assumptions": assumptions,
        }

        return pairs, report


    def get_planning_country_pairs(self):
        """Return planning country connections separately by datasource."""
        candidates_reader = self.data["iosn_candidate_units"]
        candidates = candidates_reader.data
        candidates = candidates.loc[candidates[candidates_reader.CAPACITY_COLUMN] > 0, ["node_from", "node_to"]]

        tyndp = self.data["tyndp_electricity_modelling_results"].data
        tyndp = tyndp.loc[tyndp["Value"] > 0, ["node_from", "node_to"]]

        def unique_pairs(table):
            return sorted({
                tuple(sorted((country_from, country_to)))
                for country_from, country_to in table.itertuples(index=False, name=None)
                if country_from != country_to
            })

        return {
            "iosn_candidate_units": unique_pairs(candidates),
            "tyndp_electricity_modelling_results": unique_pairs(tyndp),
        }


    # ---------------- Capacity calibration ----------------

    def get_border_ratings(self):
        """Full-ZEN physical border ratings [GW], with each direction once."""
        from zen_europe.datasets.dataset_collections.geometry_sources import SUPPORTED_COUNTRIES

        connections = self.get_connections()
        keep = (
            connections["country_from"].isin(SUPPORTED_COUNTRIES)
            & connections["country_to"].isin(SUPPORTED_COUNTRIES)
            & connections["country_from"].ne(connections["country_to"])
        )
        forward = connections.loc[keep, ["country_from", "country_to", "rating_gw"]]
        reverse = forward.rename(columns={"country_from": "country_to", "country_to": "country_from"})
        return pd.concat([forward, reverse]).groupby(
            ["country_from", "country_to"], sort=True
        )["rating_gw"].sum(min_count=1).to_frame()

    def get_edge_ratings(self, representation, edges):
        """Aggregate physical ratings to final directed model edges [GW]."""
        mapped, nearest, omitted = self.get_mapped_connections(representation)
        reverse = mapped.rename(columns={"node_from": "node_to", "node_to": "node_from"})
        ratings = aggregate_connection_values(pd.concat([mapped, reverse]), ["rating_gw"])["rating_gw"]
        table = edges[["node_from", "node_to"]].copy()
        pairs = pd.MultiIndex.from_frame(table[["node_from", "node_to"]])
        table["rating_gw"] = ratings.reindex(pairs, fill_value=0).to_numpy()
        country_of = representation.geometries["country"]
        table["country_from"] = table["node_from"].map(country_of)
        table["country_to"] = table["node_to"].map(country_of)
        report = {
            "description": "Physical ratings summed over parallel connections; both directions retained. "
            "Country-specific bus assignments and gap exclusions used; no redistribution.",
            "nearest_bus_ids": nearest.tolist(),
            "omitted_bus_ids": omitted.tolist(),
            "unchecked_countries": sorted(
                c for c in country_of.unique() if representation.country_coverage.get(c) is None
            ),
        }
        return table, report

    @staticmethod
    def _reference_share(table, method):
        """One factor from known directed capacities with positive ratings."""
        if method == "ratio_of_sums": # same as weighted mean, but also includes edges without known capacity rating
            known = table.loc[table["capacity_gw"].notna()]
            denominator = known["rating_gw"].sum()
            return (float(known["capacity_gw"].sum() / denominator) if denominator > 0 else None)
        valid = table.loc[table["capacity_gw"].notna() & table["rating_gw"].gt(0)]
        if valid.empty:
            return None
        shares = valid["capacity_gw"] / valid["rating_gw"]
        if method == "weighted_mean":
            return weighted_mean(shares, valid["rating_gw"])
        if method == "max":
            return float(shares.max())
        raise ValueError(f"Unknown powerline calibration method: {method!r}.")

    def prepare_border_capacities(self, sources, method="weighted_mean"):
        """Disaggregate source scopes and fill missing physical interfaces.

        Both directions and known internal borders contribute to cluster
        references, once per directed border. Estimates never feed another
        cluster reference. Raw values remain unchanged in the reader/cache.
        Unrealistic large NTC values are corrected to the line ratings as a fallback.
        """
        if method not in {"weighted_mean", "max"}:
            raise ValueError(f"Unknown powerline calibration method: {method!r}.")
        ratings = self.get_border_ratings()
        rows = {(r["border_from"], r["border_to"]): r for r in sources["borders"]}
        keys = sorted(set(ratings.index) | set(rows))
        index = pd.MultiIndex.from_tuples(keys, names=["country_from", "country_to"])
        table = ratings.reindex(index, fill_value=0).copy()
        table["source_row_present"] = [pair in rows for pair in table.index]
        table["capacity_gw"] = float("nan")
        table["candidate"] = None
        table["countries_from"] = None
        table["countries_to"] = None
        table["status"] = "missing_source"
        table["cluster"] = None
        a = table.index.get_level_values("country_from")
        b = table.index.get_level_values("country_to")
        for pair, row in rows.items():
            table.at[pair, "candidate"] = row.get("candidate")
            table.at[pair, "countries_from"] = "+".join(sorted(row["countries_from"]))
            table.at[pair, "countries_to"] = "+".join(sorted(row["countries_to"]))
            if row["value_mw"] is None:
                continue
            capacity = float(row["value_mw"]) / 1000
            scope = a.isin(row["countries_from"]) & b.isin(row["countries_to"])
            denominator = table.loc[scope, "rating_gw"].sum()
            rating = table.at[pair, "rating_gw"]
            if denominator > 0:
                table.at[pair, "capacity_gw"] = capacity * rating / denominator
                table.at[pair, "status"] = "source_allocated"
            elif set(row["countries_from"]) == {pair[0]} and set(row["countries_to"]) == {pair[1]}:
                table.at[pair, "capacity_gw"] = capacity
                table.at[pair, "status"] = "source_without_rating"
            else:
                table.at[pair, "capacity_gw"] = 0.0
                table.at[pair, "status"] = "no_physical_rating"

        # NTC screening rule: large mismatches use the physical rating.
        reset = (table["rating_gw"].gt(0) & table["capacity_gw"].gt(MAX_REALISTIC_NTC_RATIO * table["rating_gw"]))
        table.loc[reset, "capacity_gw"] = table.loc[reset, "rating_gw"]
        table.loc[reset, "status"] = "rating_reset"

        # Missing interfaces connect countries into undirected components.
        missing = table["capacity_gw"].isna() & table["rating_gw"].gt(0)
        adjacency = {}
        for left, right in table.index[missing]:
            adjacency.setdefault(left, set()).add(right)
            adjacency.setdefault(right, set()).add(left)
        pending = set(adjacency)
        clusters = []
        while pending:
            stack = [min(pending)]
            members = set()
            while stack:
                country = stack.pop()
                if country not in members:
                    members.add(country)
                    stack.extend(adjacency[country] - members)
            pending -= members
            incident = a.isin(members) | b.isin(members)
            reference = table.loc[incident & ~missing]
            factor = self._reference_share(reference, method)
            fallback = factor is None
            if fallback:
                factor = 1.0
                warnings.warn(
                    f"No reference capacities for missing-border cluster {sorted(members)}; "
                    "using physical ratings (share 1).", UserWarning, stacklevel=2,
                )
            label = "+".join(sorted(members))
            selected = missing & a.isin(members) & b.isin(members)
            table.loc[selected, "capacity_gw"] = table.loc[selected, "rating_gw"] * factor
            table.loc[selected, "status"] = "rating_fallback" if fallback else "cluster_estimate"
            table.loc[selected, "cluster"] = label
            clusters.append({
                "cluster": label, "method": method, "share": factor,
                "rating_fallback": fallback,
                "reference_borders": [f"{x}->{y}" for x, y in reference.index[
                    reference["capacity_gw"].notna() & reference["rating_gw"].gt(0)
                ]],
            })
        table["share"] = table["capacity_gw"] / table["rating_gw"].where(table["rating_gw"].gt(0))
        return table, pd.DataFrame(clusters)

    def get_country_factors(self, borders, method="weighted_mean"):
        """One domestic factor per country, using both border directions."""
        a = borders.index.get_level_values("country_from")
        b = borders.index.get_level_values("country_to")
        records = []

        for country in sorted(set(a) | set(b)):
            reference = borders.loc[(a == country) | (b == country)]
            factor = self._reference_share(reference, method)
            fallback = factor is None

            if fallback:
                factor = 1.0
                warnings.warn(
                    f"No reference capacities for {country}; domestic share 1 used.",
                    UserWarning,
                    stacklevel=2,
                )

            records.append((country, factor, fallback))

        return pd.DataFrame(
            records,
            columns=["country", "share", "rating_fallback"],
        ).set_index("country")

    def get_existing_capacity_factors(self, settings, method="weighted_mean"):
        """Return border shares, domestic shares, direct capacities, year, reports.

        Factors use the complete supported country scope and are independent
        of the model's spatial representation.
        """
        reader, sources, borders, clusters = (self._get_existing_border_data(settings, method))
        factors = self.get_country_factors(borders, method=method)
        reports = self.get_existing_factor_reporting(reader, sources, borders, clusters, factors, method)

        border_shares = borders.loc[borders["rating_gw"].gt(0), "share"].copy()
        domestic_shares = factors["share"].copy()
        direct_capacities = borders.loc[borders["rating_gw"].eq(0) & borders["capacity_gw"].gt(0),"capacity_gw"].copy()

        return (
            border_shares,
            domestic_shares,
            direct_capacities,
            sources["year"],
            reports,
        )

    @staticmethod
    def _source_information(description, metadata):
        """Explicit citations, including cached and pre-resolved sources."""
        from zen_creator import SourceInformation

        if isinstance(metadata, dict):
            return [entry for value in metadata.values() for entry in PowerGrid._source_information(description, value)]

        return [SourceInformation(description=description, metadata=metadata)]

    def get_existing_factor_reporting(self, reader, sources, borders, clusters, factors, method):
        """Sources and assumptions for NTC-based grid capacities."""
        from zen_creator import AssumptionInformation

        reports = self._source_information(
            f"Annual maximum {sources['product']} NTC for "
            f"{sources['year']} from ENTSO-E. Parallel and subtractive "
            "query components are combined on simultaneous valid "
            "intervals. Positive observations covering the fewest "
            "additional countries are preferred, then the largest value.",
            reader.metadata,
        )

        reports += self._source_information(
            "Physical line ratings from OSM; AC apparent-power ratings use unity power factor and DC links use active-power ratings.",
            {name: self.data[name].metadata for name in ("osm_power_buses", "osm_power_lines", "osm_power_links")},
        )

        description = (
            "Multi-country NTC is distributed in proportion to "
            "country-border line ratings. A border with zero rating "
            "receives zero from a grouped observation; a border-specific "
            "observation retains its reported capacity. "
            f"NTC screening rule: NTC/R > {MAX_REALISTIC_NTC_RATIO:g} "
            "is reset to R."
        )

        reset = [f"{a}->{b}" for a, b in borders.index[borders["status"].eq("rating_reset")]]

        if reset:
            description += (" Corrected borders: " + ", ".join(reset) + ".")

        rule = ("rating-weighted mean" if method == "weighted_mean" else "maximum")

        if not clusters.empty:
            description += (
                f" Missing borders use the {rule} NTC/R of known "
                "incoming, outgoing and internal borders of each "
                "connected country group; estimated borders are "
                "excluded from these references. Estimated group factors: "
                + "; ".join(
                    f"{row['cluster']}={row['share']:.6g}"
                    + (" (no reference; factor 1)" if row["rating_fallback"] else "")
                    for _, row in clusters.iterrows()
                )
                + "."
            )

        if factors is not None:
            description += (
                f" Domestic factors use the {rule} NTC/R of completed "
                "incoming and outgoing country borders, including "
                "borders outside the model scope."
            )

            fallback = factors.index[factors["rating_fallback"]].tolist()
            if fallback:
                description += (" No reference; factor 1 used for: " + ", ".join(fallback) + ".")

        reports.append(AssumptionInformation(description=description))
        return reports

    def get_mapping_reporting(self, representation, mapping_report):
        """Sources and assumptions for spatial grid allocation."""
        from zen_creator import AssumptionInformation

        reports = self._source_information("Regional geometries used to assign grid buses to model nodes.", representation.metadata)

        description = (
            "Physical line ratings are summed by model edge. "
            "Connections within one model node are omitted. "
            "Bus assignment is restricted to its country; points "
            "outside the polygons use the nearest polygon. Ties use "
            "alphabetical region order, preferring retained regions "
            "over gaps. Gap-assigned connections are excluded without "
            "redistribution. Domestic factors are identical in both directions."
        )

        if mapping_report["nearest_bus_ids"]:
            description += (f" Nearest-assigned buses: {len(mapping_report['nearest_bus_ids'])}.")

        if mapping_report["omitted_bus_ids"]:
            description += (f" Gap-excluded buses: {len(mapping_report['omitted_bus_ids'])}.")

        if mapping_report["unchecked_countries"]:
            description += (
                " Country coverage was unchecked; supplied regions were treated as complete coverage for: "
                + ", ".join(mapping_report["unchecked_countries"])
                + "."
            )

        reports.append(AssumptionInformation(description=description))
        return reports

    @staticmethod
    def _symmetric_planning_capacity(values):
        """Retain the larger reported planning value for both directions."""
        reverse = values.copy()
        reverse.index = pd.MultiIndex.from_tuples([(b, a) for a, b in values.index], names=values.index.names)
        return pd.concat([values, reverse], axis=1).max(axis=1)

    def get_capacity_limit_factors(self, settings, ntc_method="weighted_mean"):
        """Return border factors, domestic factors, direct limits and reports."""
        from zen_creator import AssumptionInformation
        from zen_europe.datasets.dataset_collections.geometry_sources import SUPPORTED_COUNTRIES

        choice = settings.data_source.potential_capacity_power_line

        if choice not in {"candidates", "tyndp", "both"}:
            raise ValueError(f"Unknown powerline limit source: {choice!r}.")

        ratings = self.get_border_ratings()["rating_gw"]
        countries = list(SUPPORTED_COUNTRIES)
        options = {}
        reports = []

        if choice in {"candidates", "both"}:
            reader, sources, borders, clusters = (self._get_existing_border_data(settings, ntc_method))
            reports += self.get_existing_factor_reporting(reader, sources, borders, clusters, None, ntc_method)

            candidate_reader = self.data["iosn_candidate_units"]
            increase = self._symmetric_planning_capacity(
                candidate_reader.get_capacity_increase(countries)
            ).rename_axis(["country_from", "country_to"])

            index = borders.index.union(increase.index)
            baseline = (borders["capacity_gw"].fillna(0).reindex(index, fill_value=0))
            options["candidates"] = (baseline + increase.reindex(index, fill_value=0))

            reports += self._source_information(
                "IoSN candidate increases are summed by country border, "
                "made symmetric using the larger direction, and added "
                "directly to the corrected existing NTC baseline. "
                "Unlisted increases are zero.",
                candidate_reader.metadata,
            )

        if choice in {"tyndp", "both"}:
            reader = self.data["tyndp_electricity_modelling_results"]

            options["tyndp"] = self._symmetric_planning_capacity(
                reader.get_export_capacity(countries)
            ).rename_axis(["country_from", "country_to"])

            reports += self._source_information(
                f"TYNDP {reader.SCENARIO}, {reader.YEAR}, climate year "
                f"{reader.CLIMATE_YEAR}: total export capacities summed "
                "by country border. Both directions use the larger "
                "reported value.",
                reader.metadata,
            )

            if choice == "tyndp":
                reports += self._source_information(
                    "OSM AC/DC physical reference ratings; AC uses unity power factor.",
                    {
                        name: self.data[name].metadata
                        for name in ("osm_power_buses", "osm_power_lines", "osm_power_links")
                    },
                )

        index = ratings.index
        for values in options.values():
            index = index.union(values.index)

        table = ratings.reindex(index, fill_value=0).to_frame()
        table["capacity_gw"] = pd.DataFrame({name: values.reindex(index, fill_value=0) for name, values in options.items()}).max(axis=1)
        table["share"] = (table["capacity_gw"] / table["rating_gw"].where(table["rating_gw"].gt(0)))
        factors = self.get_country_factors(table, method="ratio_of_sums")

        description = (
            "Domestic limit factors equal the sum of incident "
            "country-border limits divided by the sum of their existing "
            "physical ratings, including both directions and borders "
            "outside the model scope. New corridors contribute their "
            "limits with zero existing rating."
        )

        if choice == "both":
            description = ("Each directed country border uses the larger of the candidate and TYNDP limits. " + description)

        if choice in {"tyndp", "both"}:
            description += " Unlisted TYNDP border capacities are zero."

        fallback = factors.index[factors["rating_fallback"]].tolist()

        if fallback:
            description += (" No rating reference; factor 1 used for: " + ", ".join(fallback) + ".")

        reports.append(AssumptionInformation(description=description))

        direct = table.loc[ table["rating_gw"].eq(0) & table["capacity_gw"].gt(0), "capacity_gw"]

        return (table.loc[table["rating_gw"].gt(0), "share"], factors["share"], direct, reports)
