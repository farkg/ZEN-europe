from types import SimpleNamespace
import unittest

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, box

from zen_europe.datasets.dataset_collections.power_grid import PowerGrid
from zen_europe.utils.spatial_representation import (
    add_country_connections,
    apply_edge_adjustments,
    edge_table,
    get_infrastructure_edges,
)


class FakeInfrastructure:
    def __init__(self, pairs):
        self.pairs = pairs
        self.calls = 0

    def get_region_pairs(self, representation):
        self.calls += 1

        return edge_table(self.pairs), {
            "description": "Synthetic infrastructure.",
            "assumptions": [],
        }


def country_representation():
    regions = gpd.GeoDataFrame(
        {"country": ["AA", "BB", "CC"]},
        geometry=[
            box(0, 0, 1, 1),
            box(3, 0, 4, 1),
            box(7, 0, 8, 1),
        ],
        index=["AA", "BB", "CC"],
        crs="EPSG:3035",
    )

    return SimpleNamespace(
        geometries=regions,
        node_ids=regions.index.tolist(),
    )


class InfrastructureTests(unittest.TestCase):
    def test_no_infrastructure_sources(self):
        edges, reports = get_infrastructure_edges(
            country_representation(),
            {},
        )

        self.assertTrue(edges.empty)
        self.assertEqual(reports, {})

    def test_sources_called_once_and_pairs_deduplicated(self):
        electricity = FakeInfrastructure([
            ("AA", "BB"),
            ("BB", "AA"),
        ])

        gas = FakeInfrastructure([
            ("AA", "BB"),
            ("BB", "CC"),
        ])

        edges, reports = get_infrastructure_edges(
            country_representation(),
            {
                "electricity": electricity,
                "gas": gas,
            },
        )

        self.assertEqual(electricity.calls, 1)
        self.assertEqual(gas.calls, 1)

        self.assertEqual(
            set(edges.index),
            {"AA-BB", "BB-AA", "BB-CC"},
        )

        self.assertEqual(
            set(reports),
            {"electricity", "gas"},
        )

    def test_country_request_has_one_addition_and_both_sources(self):
        edges, additions = add_country_connections(
            edge_table([]),
            [("AA", "CC"), ("CC", "AA")],
            country_representation(),
            pair_sources={
                ("AA", "CC"): {"candidate", "tyndp"},
            },
        )

        self.assertEqual(
            set(edges.index),
            {"AA-CC", "CC-AA"},
        )

        self.assertEqual(len(additions), 1)
        self.assertIn(
            "[sources: candidate, tyndp]",
            additions[0],
        )

    def test_existing_country_connection_is_not_repeated(self):
        initial = edge_table([
            ("AA", "CC"),
            ("CC", "AA"),
        ])

        edges, additions = add_country_connections(
            initial,
            [("AA", "CC")],
            country_representation(),
            pair_sources={
                ("AA", "CC"): {"candidate"},
            },
        )

        pd.testing.assert_frame_equal(edges, initial)
        self.assertEqual(additions, [])

    def test_user_removal_remains_directed(self):
        representation = country_representation()

        edges, _ = add_country_connections(
            edge_table([]),
            [("AA", "CC")],
            representation,
        )

        settings = SimpleNamespace(
            add_edges=[],
            remove_edges=[("AA", "CC")],
        )

        adjusted = apply_edge_adjustments(
            edges,
            representation,
            settings,
        )

        self.assertNotIn("AA-CC", adjusted.index)
        self.assertIn("CC-AA", adjusted.index)

    def test_gap_assigned_buses_are_removed(self):
        regions = gpd.GeoDataFrame(
            {"country": ["CH", "CH"]},
            geometry=[
                box(0, 0, 1, 1),
                box(2, 0, 3, 1),
            ],
            index=["CH1", "CH3"],
            crs="EPSG:3035",
        )

        gaps = gpd.GeoDataFrame(
            geometry=[box(1, 0, 2, 1)],
            index=pd.Index(["CH"], name="country"),
            crs="EPSG:3035",
        )

        buses = gpd.GeoDataFrame(
            {"country": ["CH", "CH", "CH", "CH"]},
            geometry=[
                Point(0.5, 0.5),
                Point(1.5, 0.5),
                Point(2.5, 0.5),
                Point(1.5, 1.1),
            ],
            index=["left", "gap", "right", "outside_gap"],
            crs="EPSG:3035",
        )

        representation = SimpleNamespace(
            geometries=regions,
            node_ids=regions.index.tolist(),
            country_gaps=gaps,
            country_coverage={"CH": False},
        )

        connections = pd.DataFrame(
            {
                "bus0": ["left", "left", "left"],
                "bus1": ["right", "gap", "outside_gap"],
            },
            index=["retained", "removed_inside", "removed_nearest"],
        )

        # Synthetic source tables avoid reading external datasets.
        source = SimpleNamespace(
            get_bus_points=lambda: buses,
            get_connections=lambda: connections,
        )

        source.get_bus_region_mapping = (
            lambda rep: PowerGrid.get_bus_region_mapping(
                source, rep
            )
        )

        mapping, nearest, omitted = (
            source.get_bus_region_mapping(representation)
        )

        self.assertTrue(mapping.notna().all())
        self.assertEqual(
            set(omitted),
            {"gap", "outside_gap"},
        )
        self.assertIn("outside_gap", nearest)

        mapped, _, _ = PowerGrid.get_mapped_connections(
            source,
            representation,
        )

        self.assertEqual(
            set(mapped.index),
            {"retained"},
        )

    def test_planning_sources_remain_identifiable(self):
        source = SimpleNamespace(
            data={
                "iosn_candidate_units": SimpleNamespace(
                    CAPACITY_COLUMN="increase",
                    data=pd.DataFrame({
                        "node_from": ["AA", "AA"],
                        "node_to": ["CC", "BB"],
                        "increase": [100, 0],
                    }),
                ),
                "tyndp_electricity_modelling_results": (
                    SimpleNamespace(
                        data=pd.DataFrame({
                            "node_from": ["CC"],
                            "node_to": ["AA"],
                            "Value": [200],
                        }),
                    )
                ),
            }
        )

        requests = PowerGrid.get_planning_country_pairs(source)

        self.assertEqual(
            requests["iosn_candidate_units"],
            [("AA", "CC")],
        )

        self.assertEqual(
            requests["tyndp_electricity_modelling_results"],
            [("AA", "CC")],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)