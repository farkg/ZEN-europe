"""Offline geometry, allocation and biomass orchestration tests.

Run in the ZEN-europe environment after copying the implementation files:
    python tests/manual/test_biomass_spatial.py
No source downloads and no full Model.build() are performed.
"""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest
import importlib

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
from zen_creator import MetaData, SourceInformation
from zen_europe.utils import spatial_reaggregation as sr
from zen_europe.datasets.dataset_collections import biomass_spatial as bm
from zen_europe.datasets.datasets.carrier.enspreso_biomass import EnspresoBiomassRegionalAvailability as Regional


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

def polygons(ids, shapes, country="CH", version="custom"):
    return gpd.GeoDataFrame({"country": country, "source_version": version},
                            index=ids, geometry=shapes, crs="ESRI:54009")


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.source = polygons(["s1", "s2", "remote"], [box(0,0,1,1),box(1,0,2,1),box(5,0,6,1)])
        self.values = pd.Series([20.,80.,10000.],index=self.source.index)

    def test_additive_full_and_value_diagnostic(self):
        target=polygons(["a","b"],[box(0,0,1.5,1),box(1.5,0,2,1)])
        mapped,diagnostic,_=sr.reaggregate(self.values,self.source,target)
        np.testing.assert_allclose(mapped,[60,40])
        self.assertAlmostEqual(diagnostic.loc["CH","disaggregation_share"],.8)
        self.assertEqual(diagnostic.loc["CH","contributing_source_value"],100)

    def test_partial_no_renormalisation(self):
        target=polygons(["a"],[box(0,0,1.5,1)])
        mapped,_,_=sr.reaggregate(self.values,self.source,target)
        self.assertAlmostEqual(mapped.sum(),60)

    def test_columns_preserved(self):
        target=polygons(["a"],[box(0,0,2,1)])
        values=pd.DataFrame({2020:self.values,2030:self.values*2})
        mapped,_,_=sr.reaggregate(values,self.source,target)
        np.testing.assert_allclose(mapped.iloc[0],[100,200])

    def test_no_intersection_zero(self):
        target=polygons(["a"],[box(10,0,11,1)])
        mapped,diagnostic,_=sr.reaggregate(self.values,self.source,target)
        self.assertEqual(mapped.iloc[0],0)
        self.assertTrue(np.isnan(diagnostic.loc["CH","disaggregation_share"]))

    def test_country_separation(self):
        target=polygons(["a"],[box(0,0,2,1)],country="DE")
        mapped,_,_=sr.reaggregate(self.values,self.source,target)
        self.assertEqual(mapped.iloc[0],0)



    def test_invalid_method_rejected(self):
        with self.assertRaises(ValueError):sr.reaggregate(self.values,self.source,self.source,method="other")


    def test_tolerance_only_changes_diagnostic(self):
        target=polygons(["a"],[box(0,0,.999,1)])
        a,da,_=sr.reaggregate(self.values,self.source,target,tolerance=1e-9)
        b,db,_=sr.reaggregate(self.values,self.source,target,tolerance=.01)
        pd.testing.assert_series_equal(a,b)
        self.assertEqual(da.loc["CH","disaggregation_share"],1)
        self.assertEqual(db.loc["CH","disaggregation_share"],0)

    def test_population_allocation_and_partial(self):
        source=polygons(["country"],[box(0,0,2,1)])
        target=polygons(["a"],[box(0,0,1,1)])
        population=NS(name="fixture",metadata=citation(),data=pd.DataFrame({
            "country":["CH","CH"],"geometry_source":["custom","custom"],"population":[25.,75.]
        },index=["p1","p2"]))
        geometry=polygons(["p1","p2"],[box(0,0,1,1),box(1,0,2,1)])
        population.load_source_regions=lambda country:(geometry,{"fixture":citation()})
        with patch.object(sr,"_population_reader",return_value=population):
            mapped,_,_=sr.reaggregate(pd.Series([200.],index=source.index),source,target,
                                     method="population",source_path=Path("."))
        self.assertAlmostEqual(mapped.iloc[0],50)

    def test_carbon_complete_does_not_load_population(self):
        rep=NS(geometries=polygons(["CH"],[box(0,0,2,1)]),country_coverage={"CH":True})
        with patch.object(sr,"_population_reader",side_effect=AssertionError("unexpected load")):
            fractions,_,_=sr.retained_population_fractions(rep,Path("."))
        self.assertEqual(fractions.loc["CH"],1)

    def test_same_vintage_hierarchy(self):
        source=polygons(["CH01","CH02"],[box(0,0,1,1),box(1,0,2,1)],version="NUTS2_2013")
        target=polygons(["CH0"],[box(0,0,2,1)],version="NUTS1_2013")
        with patch.object(sr,"overlap_pieces",side_effect=AssertionError("geometry work unnecessary")):
            mapped,diagnostic,_=sr.reaggregate(pd.Series([20.,80.],index=source.index),source,target)
        self.assertEqual(mapped.iloc[0],100)
        self.assertEqual(diagnostic.loc["CH","disaggregation_share"],0)

    def test_carbon_partial_overlap(self):
        geo=polygons(["p1","p2"],[box(0,0,1,1),box(1,0,2,1)])
        geo["geometry_processing"]="none"
        reader=NS(name="fixture",metadata=citation(),data=pd.DataFrame({
            "country":["CH","CH"],"geometry_source":["custom","custom"],"population":[25.,75.]
        },index=geo.index),load_source_regions=lambda country:(geo,{"fixture":citation()}))
        rep=NS(geometries=polygons(["a"],[box(0,0,1,1)]),country_coverage={"CH":False},metadata={"fixture":citation()})
        with patch.object(sr,"_population_reader",return_value=reader):
            fractions,_,_=sr.retained_population_fractions(rep,Path("."))
            counts,denominator,_,_=sr.population_reference(rep.geometries,Path("."))
        self.assertEqual(fractions.loc["CH"],.25)
        self.assertEqual(counts.iloc[0],25)
        self.assertEqual(denominator.loc["CH"],100)

    def test_population_exact_aggregation_needs_no_population(self):
        source=polygons(["CH01","CH02"],[box(0,0,1,1),box(1,0,2,1)],version="NUTS2_2024")
        target=polygons(["CH0"],[box(0,0,2,1)],version="NUTS1_2024")
        with patch.object(sr,"_population_reader",side_effect=AssertionError("unnecessary read")),patch.object(sr,"overlap_pieces",side_effect=AssertionError("unnecessary overlap")):
            mapped,_,_=sr.reaggregate(pd.Series([20.,80.],index=source.index),source,target,method="population")
        self.assertEqual(mapped.iloc[0],100)

    def test_population_disaggregation_uses_nested_hierarchy(self):
        source=polygons(["CH01"],[box(0,0,2,1)],version="NUTS2_2024")
        target=polygons(["CH011","CH012"],[box(0,0,1,1),box(1,0,2,1)],version="NUTS3_2024")
        population=NS(name="fixture",metadata=citation(),data=pd.DataFrame({
            "country":["CH","CH"],"geometry_source":["NUTS3_2024","NUTS3_2024"],"population":[25.,75.]
        },index=["CH011","CH012"]))
        with patch.object(sr,"_population_reader",return_value=population),patch.object(sr,"overlap_pieces",side_effect=AssertionError("unnecessary overlap")):
            mapped,diagnostic,_=sr.reaggregate(pd.Series([200.],index=source.index),source,target,method="population",source_path=Path("."))
        np.testing.assert_allclose(mapped,[50,150])
        self.assertEqual(diagnostic.loc["CH","disaggregation_share"],1)



class ReaderTests(unittest.TestCase):
    def reader(self):
        reader=object.__new__(Regional)
        reader.data=pd.DataFrame([
            ["CH","ENS_Med","x",2010,"CH01",20.],
            ["CH","ENS_Med","MINBIOWOO",2010,"CH01",10.],
            ["CH","ENS_Med","MINBIOWOO",2020,"CH02",30.],
        ],columns=["NUTS0","Scenario","E-Comm","Year","NUST2","NUTS2 Potential available by Bio Commodity"])
        return reader

    def test_current_year(self):
        values,info=self.reader().get_reference("CH","MINBIOWOO",2020)
        self.assertEqual(values.index.tolist(),["CH02"])
        self.assertEqual(info["selection"],"own year")

    def test_same_type_2010(self):
        values,info=self.reader().get_reference("CH","x",2050)
        self.assertEqual(values.iloc[0],20)
        self.assertEqual(info["selection"],"own type, 2010")

    def test_specified_reference_always_2010(self):
        values,info=self.reader().get_reference("CH","missing",2050)
        self.assertEqual(values.index.tolist(),["CH01"])
        self.assertEqual(values.iloc[0],10)
        self.assertEqual(info["selection"],"specified reference type, 2010")

    def test_no_reference_errors(self):
        with self.assertRaises(ValueError):self.reader().get_reference("DE","missing",2050)

    def test_london_area_split_conserves(self):
        geometry=polygons(["UKI3","UKI4"],[box(0,0,1,1),box(1,0,4,1)],country="UK",version="NUTS2_2013")
        reader=self.reader();reader.source_path=Path(".")
        with patch("zen_europe.utils.spatial_representation.load_pinned_source_regions",return_value=(geometry,citation())):
            values,_,_,changes=reader.load_reference_regions(pd.Series([80.],index=["UKI1"]))
        np.testing.assert_allclose(values,[20,60]);self.assertTrue(changes)


class BiomassTests(unittest.TestCase):
    def calculate(self,complete,one_node=False,usable_shares=None):
        source=polygons(["s1","s2"],[box(0,0,1,1),box(1,0,2,1)])
        target=polygons(["CH"],[box(0,0,2,1)]) if one_node else polygons(["a"],[box(0,0,1,1)])
        rep=NS(geometries=target,country_coverage={"CH":complete},metadata={"fixture":citation()})
        element=NS(model=NS(spatial_representation=rep),source_path=Path("."))
        national=NS(name="national",metadata=citation(),get_national_potentials=lambda *args:pd.Series(
            [200.,300.],index=pd.MultiIndex.from_tuples([("CH","x",2020),("CH","x",2030)],names=["country","commodity","year"])))
        national.data=pd.DataFrame({"Scenario":["ENS_Med","ENS_Med"],"Year":[2020,2030]})
        regional=NS(name="regional",metadata=citation(),get_reference=lambda *args:(pd.Series([20.,80.],index=source.index),{
            "reference_commodity":"x","reference_year":2010,"selection":"own type, 2010"}),
            load_reference_regions=lambda values:(values,source,{"fixture":citation()},[]))
        with patch.object(bm,"EnspresoBiomassAvailability",return_value=national),patch.object(bm,"EnspresoBiomassRegionalAvailability",return_value=regional):
            return (bm.compute_spatial_potentials(element,["x"]) if usable_shares is None else
                    bm.compute_spatial_potentials(element,usable_shares=usable_shares))

    def test_country_node_national_totals(self):
        values,_,_=self.calculate(True,True)
        np.testing.assert_allclose(values.iloc[0],[200,300])

    def test_partial_reference_denominator(self):
        values,report,_=self.calculate(False)
        np.testing.assert_allclose(values.iloc[0],[40,60])
        self.assertEqual(report.retained_fraction.iloc[0],.2)

    def test_complete_scope_calibration(self):
        values,report,_=self.calculate(True)
        np.testing.assert_allclose(values.iloc[0],[200,300])
        self.assertEqual(report.retained_fraction.iloc[0],1)

    def test_zero_baseline_all_zero(self):
        base,var=bm._reference_and_variation(pd.DataFrame({2020:[0.],2030:[0.]},index=["a"]))
        self.assertEqual(base.iloc[0],0);self.assertTrue(var.eq(1).all().all())

    def test_zero_baseline_future_positive_errors(self):
        with self.assertRaises(ValueError):bm._reference_and_variation(pd.DataFrame({2020:[0.],2030:[1.]},index=["a"]))

    def test_fractional_usable_share(self):
        values,_,_=self.calculate(False,usable_shares={"x":.25})
        np.testing.assert_allclose(values.iloc[0],[10,15])

    def test_zero_share_unavailable_type_is_ignored(self):
        values,_,_=self.calculate(False,usable_shares={"x":1,"unavailable":0})
        np.testing.assert_allclose(values.iloc[0],[40,60])

    def test_all_zero_shares_return_zero(self):
        values,_,_=self.calculate(False,usable_shares={"x":0,"unavailable":0})
        self.assertTrue(values.eq(0).all().all())

    def test_invalid_usable_shares(self):
        for value in [-.1,1.1,float("nan")]:
            with self.assertRaises(ValueError):bm._usable_shares(None,{"x":value})



class AttributeTests(unittest.TestCase):
    def test_assignment_export_and_report(self):
        import tempfile
        from zen_creator import Attribute
        element=NS(name="biomass",model=NS(_build_stack=[]),_built_attribute_names={"availability_import"})
        element.availability_import=Attribute("availability_import",element=element)
        power=pd.DataFrame({2020:[2.,3.],2021:[4.,6.]},index=pd.Index(["a","b"],name="node"))
        source=SourceInformation(description="Fixture allocation.",metadata=citation())
        with patch.object(bm,"_annual_power",return_value=(power,None,source)):
            attribute=bm.get_availability_import(element,["x"])
        self.assertIs(attribute,element.availability_import)
        np.testing.assert_allclose(attribute.df,[2,3])
        np.testing.assert_allclose(attribute.yearly_variations_df,[[1,2],[1,2]])
        with tempfile.TemporaryDirectory() as folder:
            attribute.save_data(folder,"biomass")
            self.assertTrue((Path(folder)/"availability_import.csv").is_file())
            self.assertTrue((Path(folder)/"availability_import_yearly_variation.csv").is_file())
        self.assertIn("Fixture allocation",attribute.sources_to_str())


if __name__=="__main__":unittest.main(verbosity=2)
