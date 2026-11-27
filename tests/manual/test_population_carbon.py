"""Population/carbon regression checks; run from Spyder or with Python.

Synthetic tests import the repository functions, use small real polygons and
replace population/inventory inputs. They perform no network calls. The CSV
check runs only when the prepared GHSL CSV exists in this checkout. These tests
do not replace the manual create_model integration checks described in the guide.
"""
from pathlib import Path
import importlib
import sys
import unittest
import warnings
from types import SimpleNamespace as NS
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
from zen_creator import MetaData
from zen_europe.datasets.dataset_collections.geometry_sources import GeometrySource
from zen_europe.datasets.dataset_collections.carbon_constraints import CarbonConstraints
from zen_europe.datasets.datasets.energy_system.ghsl_population import GHSLPopulation

spatial = importlib.import_module("zen_europe.utils.spatial_representation")
reaggregation = importlib.import_module("zen_europe.utils.spatial_reaggregation")
REPO_ROOT = Path(__file__).resolve().parents[2]


def citation(name="fixture"):
    return MetaData(
        name=name,
        title="Synthetic test fixture",
        author=["Test"],
        publication="Test fixture",
        publication_year=2020,
        url="https://example.org/synthetic-test-fixture",
        note="Artificial data used only for automated tests.",
    )


def polygons(ids, shapes, countries=None, versions=None):
    return gpd.GeoDataFrame({
        "country": countries or ["CH"] * len(ids),
        "source_version": versions or ["NUTS_2024"] * len(ids),
        "geometry_processing": ["none"] * len(ids),
    }, index=pd.Index(ids, name="node_id"), geometry=shapes, crs="ESRI:54009")


def representation(ids=("CH",), shapes=None, countries=None, versions=None, coverage=None):
    shapes = shapes if shapes is not None else [box(0, 0, 20, 10)]
    return spatial.SpatialRepresentation(
        geometries=polygons(list(ids), shapes, countries, versions),
        geometry_source="fixture", metadata={"fixture": citation()},
        country_coverage={"CH": True} if coverage is None else coverage,
    )


class PopulationReference:
    name = "ghsl_population"
    metadata = citation("ghsl_population")

    def __init__(self):
        self.data = pd.DataFrame({
            "country": ["CH", "CH"],
            "geometry_source": ["NUTS3_2024", "NUTS3_2024"],
            "population": [25., 75.],
        }, index=pd.Index(["CH001", "CH002"], name="node_id"))
        self.geometry_loads = 0

    def load_source_regions(self, country):
        if country != "CH":
            raise ValueError(country)
        self.geometry_loads += 1
        regions = polygons(["CH001", "CH002"], [box(0, 0, 10, 10), box(10, 0, 20, 10)])
        return regions.join(self.data[["population"]]), {"NUTS3_2024": citation("geometry")}


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.source = polygons(["a", "b", "outside"],
                               [box(0, 0, 10, 10), box(10, 0, 20, 10), box(30, 0, 40, 10)])
        self.target = polygons(["t"], [box(0, 0, 12.5, 10)])
        self.values = pd.Series([60., 40., 1000000.], index=self.source.index)

    def test_overlap_fractions(self):
        mapping = reaggregation.overlap_pieces(self.source, self.target)
        self.assertEqual(set(mapping.source_id), {"a", "b"})
        np.testing.assert_allclose(mapping.set_index("source_id").loc[["a", "b"], "fraction"], [1, .25])

    def test_additive_allocation(self):
        mapping = reaggregation.overlap_pieces(self.source, self.target)
        result = reaggregation.apply_additive_mapping(self.values, mapping, self.target.index)
        self.assertAlmostEqual(result.loc["t"], 70.)

    def test_diagnostic_uses_values_not_areas(self):
        mapping = reaggregation.overlap_pieces(self.source, self.target)
        result = reaggregation.mapping_diagnostics(self.values, mapping, self.target.index)
        self.assertAlmostEqual(result.loc["t", "disaggregation_share"], .4)
        self.assertAlmostEqual(result.loc["t", "contributing_source_value"], 100.)

    def test_boundary_touch_does_not_contribute(self):
        target = polygons(["t"], [box(0, 0, 10, 10)])
        mapping = reaggregation.overlap_pieces(self.source, target)
        self.assertEqual(mapping.source_id.tolist(), ["a"])

    def test_other_country_is_not_mapped(self):
        target = polygons(["t"], [box(0, 0, 20, 10)], countries=["AT"])
        self.assertTrue(reaggregation.overlap_pieces(self.source, target).empty)

    def test_no_overlap_assigns_zero(self):
        target = polygons(["t"], [box(100, 0, 110, 10)])
        mapping = reaggregation.overlap_pieces(self.source, target)
        result = reaggregation.apply_additive_mapping(self.values, mapping, target.index)
        self.assertEqual(result.iloc[0], 0.)
        diagnostic = reaggregation.mapping_diagnostics(self.values, mapping, target.index)
        self.assertTrue(pd.isna(diagnostic.disaggregation_share.iloc[0]))

    def test_multiyear_values(self):
        mapping = reaggregation.overlap_pieces(self.source, self.target)
        values = pd.DataFrame({2020: self.values, 2030: self.values * 2})
        result = reaggregation.apply_additive_mapping(values, mapping, self.target.index)
        np.testing.assert_allclose(result.loc["t"], [70, 140])

    def test_tolerance_changes_only_diagnostic(self):
        mapping = pd.DataFrame({"source_id": ["a"], "target_id": ["t"], "fraction": [5e-10]})
        a = reaggregation.mapping_diagnostics(self.values, mapping, ["t"])
        b = reaggregation.mapping_diagnostics(self.values, mapping, ["t"], tolerance=0)
        self.assertEqual(a.disaggregation_share.iloc[0], 0.)
        self.assertEqual(b.disaggregation_share.iloc[0], 1.)
        self.assertGreater(reaggregation.apply_additive_mapping(self.values, mapping, ["t"]).iloc[0], 0.)

    def test_country_summary_counts_source_once(self):
        mapping = pd.DataFrame({"source_id": ["a", "b", "b"],
                                "target_id": ["t1", "t1", "t2"], "fraction": [1., .25, .75]})
        diagnostic = reaggregation.mapping_diagnostics(
            self.values, mapping, ["t1", "t2"], target_groups={"t1": "CH", "t2": "CH"})
        self.assertEqual(len(diagnostic), 1)
        self.assertEqual(diagnostic.loc["CH", "contributing_source_value"], 100.)
        self.assertEqual(diagnostic.loc["CH", "disaggregation_share"], .4)


class CoverageTests(unittest.TestCase):
    def settings(self, **changes):
        values = dict(geometry_source="fixture", selected_countries=[],
                      NUTS0_countries=[], NUTS1_countries=[], NUTS2_countries=[], NUTS3_countries=[],
                      include_nodes=None, exclude_nodes=[], check_nuts_gaps=True,
                      resolve_nuts_overlaps=True)
        values.update(changes)
        return NS(**values)

    def resolve(self, **changes):
        regions = polygons(["CH", "CH001", "CH002"],
                           [box(0, 0, 20, 10), box(0, 0, 10, 10), box(10, 0, 20, 10)])
        regions["level"] = [0, 3, 3]
        source = GeometrySource(regions=regions.reset_index(), name="fixture",
                                metadata={"NUTS_2024": citation()})
        with patch.object(spatial, "get_geometry_source", return_value=source):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                return spatial.resolve_spatial_representation(self.settings(**changes), REPO_ROOT)

    def test_complete_country(self):
        self.assertEqual(self.resolve().country_coverage, {"CH": True})

    def test_complete_subdivision(self):
        self.assertEqual(self.resolve(include_nodes=["CH001", "CH002"]).country_coverage, {"CH": True})

    def test_partial_inclusion(self):
        self.assertEqual(self.resolve(include_nodes=["CH001"]).country_coverage, {"CH": False})

    def test_partial_exclusion(self):
        self.assertEqual(self.resolve(include_nodes=["CH001", "CH002"], exclude_nodes=["CH002"]).country_coverage,
                         {"CH": False})

    def test_disabled_check_is_unknown(self):
        self.assertEqual(self.resolve(check_nuts_gaps=False).country_coverage, {"CH": None})

    def test_missing_requested_coverage_errors(self):
        with self.assertRaises(ValueError):
            self.resolve(selected_countries=["CH"], include_nodes=["CH001"])


class RetainedPopulationTests(unittest.TestCase):
    def setUp(self):
        self.reader = PopulationReference()
        self.loader = patch.object(reaggregation, "_population_reader", return_value=self.reader)
        self.loader.start()
        self.addCleanup(self.loader.stop)

    def test_complete_country_avoids_population_loading(self):
        with patch.object(reaggregation, "_population_reader", side_effect=AssertionError("Unnecessary read")):
            fractions, _, _ = reaggregation.retained_population_fractions(representation(), REPO_ROOT)
        self.assertEqual(fractions.loc["CH"], 1.)

    def test_matching_partial_hierarchy(self):
        rep = representation(["CH001"], [box(0, 0, 10, 10)], coverage={"CH": False})
        fractions, diagnostics, sources = reaggregation.retained_population_fractions(rep, REPO_ROOT)
        self.assertEqual(fractions.CH, .25)
        self.assertEqual(diagnostics.loc["CH", "method"], "NUTS hierarchy")
        self.assertEqual(self.reader.geometry_loads, 0)
        self.assertTrue(sources)

    def test_custom_partial_overlap(self):
        rep = representation(["custom"], [box(0, 0, 5, 10)], versions=["custom"], coverage={"CH": False})
        fractions, diagnostics, sources = reaggregation.retained_population_fractions(rep, REPO_ROOT)
        self.assertAlmostEqual(fractions.CH, .125)
        self.assertEqual(diagnostics.loc["CH", "disaggregation_share"], 1.)
        self.assertEqual(self.reader.geometry_loads, 1)
        self.assertIn("uniform population density", sources[0].description)

    def test_disabled_check_uses_overlap(self):
        rep = representation(coverage={"CH": None})
        fractions, diagnostics, _ = reaggregation.retained_population_fractions(rep, REPO_ROOT)
        self.assertEqual(fractions.CH, 1.)
        self.assertEqual(diagnostics.loc["CH", "method"], "polygon area overlap")
        self.assertEqual(self.reader.geometry_loads, 1)

    def test_carbon_ignores_internal_boundaries(self):
        rep = representation(["a", "b"], [box(0, 0, 5, 10), box(5, 0, 20, 10)],
                             versions=["custom", "custom"], coverage={"CH": None})
        fractions, diagnostics, _ = reaggregation.retained_population_fractions(rep, REPO_ROOT)
        self.assertEqual(fractions.CH, 1.)
        self.assertEqual(diagnostics.loc["CH", "disaggregation_share"], 0.)

    def test_unknown_population_country_errors(self):
        rep = representation(["AT"], countries=["AT"], coverage={"AT": False})
        with self.assertRaises(ValueError):
            reaggregation.retained_population_fractions(rep, REPO_ROOT)


class CarbonTests(unittest.TestCase):
    def setUp(self):
        # Bypass construction/downloads and the singleton cache only in this fixture.
        self.collection = object.__new__(CarbonConstraints)
        self.collection.source_path = REPO_ROOT
        self.collection.settings = NS(
            time=NS(
                reference_year=2022,
                last_year=2050,
                years=list(range(2022, 2051)),
            ),
            emissions=NS(
                correct_budget_with_global_emissions=True,
                extrapolate_missing_years=False,
            ),
        )
        self.calls = []
        calls = self.calls
        class Inventory:
            def __init__(self, country, multiplier):
                self.country, self.multiplier = country, multiplier
                self.metadata = citation(country)
            def get_emissions_sectors(self, sectors, nodes=None):
                calls.append((self.country, "sectors", nodes))
                if self.country == "CH" and nodes != ["CH"]:
                    raise AssertionError(nodes)
                return pd.DataFrame([[10., 8., 6.]], columns=[1990, 2021, 2022]) * self.multiplier
            def get_emissions_total(self, selection):
                calls.append((self.country, "total", selection))
                return pd.Series({1990: 20., 2021: 16., 2022: 12.}) * self.multiplier
        class WorldBank:
            metadata = citation("worldbank")
            def get_population(self, nodes, years):
                return pd.DataFrame(100., index=nodes, columns=years)
            def get_population_world(self, years):
                return pd.Series(1000., index=years)
        class ONS:
            metadata = citation("ons_industry_emissions")
            def get_emissions_sectors(self, sectors):
                # These fixtures model "power", so ONS contributes no sectors.
                return pd.DataFrame(columns=[1990, 2021, 2022], dtype=float)
        self.collection._data = {
            "worldbank_population": WorldBank(), "eea_ghg_inventory": Inventory("CH", 1),
            "desnz_ghg_inventory": Inventory("UK", 2),
            "ipcc_ar6": NS(metadata=citation("ipcc")),
            "global_carbon_budget": NS(metadata=citation("global")),
            "ons_industry_emissions": ONS(),
        }
        self.collection.get_remaining_global_carbon_budget = lambda: 100.
        self.reader = PopulationReference()
        loader = patch.object(reaggregation, "_population_reader", return_value=self.reader)
        loader.start()
        self.addCleanup(loader.stop)

    def energy(self, rep=None):
        class AttributeFixture:
            def __init__(self): self.sources = []
            def set_data(self, **kwargs): self.__dict__.update(kwargs); self.sources.append(kwargs["source"])
            def add_source(self, source): self.sources.append(source)
        return NS(model=NS(spatial_representation=rep or representation(), sectors=["power"]),
                  carbon_emissions_budget=AttributeFixture(), carbon_emissions_annual_limit=AttributeFixture())

    def test_country_is_read_from_geometry_not_node_id(self):
        rep = representation(["CH001"], [box(0, 0, 10, 10)], coverage={"CH": False})
        self.assertEqual(self.collection._represented_countries(self.energy(rep)), ["CH"])

    def test_no_fractions_means_unscaled_inventory(self):
        result = self.collection.calculate_sector_emissions(self.energy())
        self.assertEqual(result.loc[2022], 6.)
        self.assertFalse(any(c[0] == "UK" for c in self.calls))

    def test_explicit_fractions_scale_inventory(self):
        result = self.collection.calculate_sector_emissions(self.energy(), pd.Series({"CH": .25}))
        self.assertEqual(result.loc[2022], 1.5)

    def test_total_inventory_is_not_population_scaled(self):
        result = self.collection.calculate_total_emissions(self.energy())
        self.assertEqual(result.loc[2022], 12.)

    def test_person_year_share(self):
        es = self.energy()
        self.assertAlmostEqual(self.collection.calculate_budget_share_egal(es, pd.Series({"CH": 1.})), .1)
        self.assertAlmostEqual(self.collection.calculate_budget_share_egal(es, pd.Series({"CH": .25})), .025)

    def test_full_budget(self):
        attr = self.collection.calculate_carbon_budget(self.energy())
        self.assertAlmostEqual(attr.default_value, 5.)
        self.assertNotIn("desnz_ghg_inventory", attr.source.metadata)

    def test_partial_budget(self):
        rep = representation(["CH001"], [box(0, 0, 10, 10)], coverage={"CH": False})
        attr = self.collection.calculate_carbon_budget(self.energy(rep))
        self.assertAlmostEqual(attr.default_value, 1.25)

    def test_partial_annual_limit_and_baseline(self):
        rep = representation(["CH001"], [box(0, 0, 10, 10)], coverage={"CH": False})
        attr = self.collection.calculate_carbon_emissions_annual_limit(self.energy(rep))
        self.assertAlmostEqual(attr.df.loc[2030], 1.125)
        self.assertAlmostEqual(attr.df.loc[2040], .25)
        self.assertEqual(attr.df.loc[2050], 0.)
        self.assertIn("including 1990", attr.source.description)

    def test_uk_only_does_not_query_eea(self):
        rep = representation(["UK"], countries=["UK"], versions=["NUTS_2021"], coverage={"UK": True})
        attr = self.collection.calculate_carbon_budget(self.energy(rep))
        self.assertAlmostEqual(attr.default_value, 5.)
        self.assertFalse(any(c[0] == "CH" for c in self.calls))
        self.assertIn("desnz_ghg_inventory", attr.source.metadata)
        self.assertNotIn("eea_ghg_inventory", attr.source.metadata)

    def test_missing_inventory_year_is_not_zero_or_removed(self):
        inventory = self.collection._data["eea_ghg_inventory"]
        inventory.get_emissions_sectors = lambda *args: pd.DataFrame(
            {1990: [10.], 2021: [8.], 2022: [np.nan]})
        result = self.collection.calculate_sector_emissions(self.energy())
        self.assertIn(2022, result.index)
        self.assertTrue(pd.isna(result.loc[2022]))

    def test_missing_country_contribution_is_not_skipped(self):
        rep = representation(["CH", "UK"], [box(0, 0, 20, 10), box(30, 0, 50, 10)],
                             countries=["CH", "UK"], versions=["NUTS_2024", "NUTS_2021"],
                             coverage={"CH": True, "UK": True})
        inventory = self.collection._data["desnz_ghg_inventory"]
        inventory.get_emissions_sectors = lambda *args: pd.DataFrame(
            {1990: [20.], 2021: [16.], 2022: [np.nan]})
        result = self.collection.calculate_sector_emissions(self.energy(rep))
        self.assertIn(2022, result.index)
        self.assertTrue(pd.isna(result.loc[2022]))

    def test_two_countries_receive_their_own_scaling_factors(self):
        rep = representation(["CH", "UK"], [box(0, 0, 20, 10), box(30, 0, 50, 10)],
                             countries=["CH", "UK"], versions=["NUTS_2024", "NUTS_2021"],
                             coverage={"CH": True, "UK": True})
        result = self.collection.calculate_sector_emissions(
            self.energy(rep), pd.Series({"CH": .25, "UK": .5}))
        self.assertAlmostEqual(result.loc[2022], 7.5)
        
    def test_ons_supplement_is_included_and_scaled(self):
        ons = self.collection._data["ons_industry_emissions"]
        ons.get_emissions_sectors = lambda sectors: pd.DataFrame(
            [[2., 2., 2.]],
            columns=[1990, 2021, 2022],
        )

        rep = representation(
            ["UK"],
            countries=["UK"],
            versions=["NUTS_2021"],
            coverage={"UK": True},
        )
        energy = self.energy(rep)

        national = self.collection.calculate_sector_emissions(energy)
        represented = self.collection.calculate_sector_emissions(
            energy, pd.Series({"UK": .25})
        )

        # UK inventory contributes 12; ONS contributes another 2.
        self.assertAlmostEqual(national.loc[2022], 14.)
        self.assertAlmostEqual(represented.loc[2022], 3.5)

    def test_regional_historic_correction_scales_partial_country(self):
        self.collection.settings.emissions.correct_budget_with_global_emissions = False
        self.collection.get_remaining_global_carbon_budget = lambda: 1000.

        inventory = self.collection._data["eea_ghg_inventory"]
        inventory.get_emissions_total = lambda nodes: pd.Series({
            1990: 20.,
            2020: 20.,
            2021: 16.,
            2022: 12.,
        })

        rep = representation(
            ["CH001"],
            [box(0, 0, 10, 10)],
            coverage={"CH": False},
        )
        attr = self.collection.calculate_carbon_budget(self.energy(rep))

        # Population share: 0.025, giving a budget allocation of 25.
        # Retained historic emissions: 0.25 * (20 + 16) = 9.
        # National sector share: 6 / 12 = 0.5.
        self.assertAlmostEqual(attr.default_value, (25. - 9.) * .5)    


class RealCSVTests(unittest.TestCase):
    def test_prepared_population_csv_once(self):
        path = REPO_ROOT / "data/raw_data/01-energy_system/GHSL_population" / GHSLPopulation.FILE
        if not path.exists():
            self.skipTest("Prepared GHSL CSV is absent in this checkout")
        data = pd.read_csv(path, index_col="node_id")
        self.assertTrue(data.index.is_unique)
        self.assertEqual(len(data), 1384)
        self.assertEqual(data.country.nunique(), 28)
        self.assertFalse(data.isna().any().any())
        self.assertTrue(np.isfinite(data.population).all())
        self.assertTrue(data.population.ge(0).all())
        self.assertTrue(data.loc[data.country.eq("UK"), "geometry_source"].eq("NUTS3_2021").all())
        self.assertTrue(data.loc[~data.country.eq("UK"), "geometry_source"].eq("NUTS3_2024").all())


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2, exit=False)
