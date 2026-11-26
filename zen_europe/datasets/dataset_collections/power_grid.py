import geopandas as gpd
import pandas as pd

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
from zen_europe.utils.spatial_reaggregation import (
    map_connection_endpoints,
    map_points_to_regions,
)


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
        }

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