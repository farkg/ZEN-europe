"""Real-data topology checks and power-line input assessment.

Save as tests/manual/run_infrastructure_r7.py and run in the ZEN-europe env.
Only set_edges is built; no technology parameters or existing model folders
are overwritten. Every case runs in a fresh process to isolate singletons.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import os
import subprocess
import sys
import warnings

CONFIG_RELATIVE_PATH = Path("tests/configs/zen_europe_biomass_test_config.yaml")
QUERY_NTC = False  # True enables the existing reader's cached/API NTC query.
EXCLUDED_CH_NODE = "CH012"
CASES = (
    "country_CH_DE",
    "resolved_CH_exclusion",
    "resolved_CH_unchecked",
    "planning_DE_UK",
    "directed_removal",
)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def initialise(repo, config, case):
    from zen_creator import Model
    from zen_creator.utils.settings import Settings
    import zen_europe.model_creator  # Register settings and element classes.
    from zen_europe.settings.cache import set_active_cache_settings

    os.chdir(repo)
    settings = Settings.load_from_yaml(config)
    region = settings.region
    region.geometry_source = "NUTS0"
    region.selected_countries = ["CH", "DE"]
    for level in range(4):
        setattr(region, f"NUTS{level}_countries", [])
    region.include_nodes = None
    region.exclude_nodes = []
    region.add_edges = []
    region.remove_edges = []
    region.check_nuts_gaps = True
    region.resolve_nuts_overlaps = True

    if case in {"resolved_CH_exclusion", "resolved_CH_unchecked"}:
        region.geometry_source = "NUTS3"
        region.selected_countries = ["CH"]
        region.exclude_nodes = [EXCLUDED_CH_NODE]
        region.check_nuts_gaps = case != "resolved_CH_unchecked"
    elif case == "planning_DE_UK":
        region.selected_countries = ["DE", "UK"]
    elif case == "directed_removal":
        region.remove_edges = [("CH", "DE")]

    set_active_cache_settings(settings.cache)
    model = Model.from_config(config, settings=settings)
    require(hasattr(model, "spatial_representation"),
            "The config must select EnergySystemSpatial (energy_system_spatial).")
    return model, settings


def topology_case(model, settings, folder, case):
    import pandas as pd
    from zen_europe.datasets.dataset_collections.power_grid import PowerGrid

    rep = model.spatial_representation
    grid = PowerGrid(source_path=model.source_path)
    regions = rep.geometries
    require(hasattr(rep, "country_gaps"), "country_gaps is missing from the representation.")

    final = model.energy_system.set_edges.df
    require(final is not None, "set_edges produced no table.")
    mapping, nearest, omitted = grid.get_bus_region_mapping(rep)
    mapped, _, _ = grid.get_mapped_connections(rep)
    physical, report = grid.get_region_pairs(rep)
    buses = grid.get_bus_points()
    countries = set(regions["country"])
    expected = set(buses.index[buses["country"].isin(countries)])

    require(set(mapping.index) == expected, "Some included-country buses were not mapped.")
    require(mapping.notna().all(), "A supplied bus has no assignment.")
    require(set(omitted) == set(mapping.index[~mapping.isin(rep.node_ids)]),
            "Omitted-bus diagnostics disagree with assignments.")
    require((set(mapped["bus0"]) | set(mapped["bus1"])).isdisjoint(omitted),
            "A gap-assigned bus survived connection filtering.")
    require(final.index.is_unique, "Final edge IDs are duplicated.")
    require(final["node_from"].isin(rep.node_ids).all()
            and final["node_to"].isin(rep.node_ids).all(), "Unknown final edge endpoint.")
    require((final["node_from"] != final["node_to"]).all(), "Final self-connection.")
    final_pairs = set(final.itertuples(index=False, name=None))
    physical_pairs = set(physical.itertuples(index=False, name=None))
    require((physical_pairs - set(settings.region.remove_edges)) <= final_pairs,
            "A physical region connection was lost without a user removal.")

    coverage = rep.country_coverage
    if case == "resolved_CH_exclusion":
        require(coverage["CH"] is False, "CH should have checked incomplete coverage.")
        require("CH" in rep.country_gaps.index, "CH gap geometry is missing.")
        require(EXCLUDED_CH_NODE not in rep.node_ids, "Excluded node remains represented.")
        require(len(omitted) > 0, "No OSM bus fell in the chosen gap: exclusion test was not exercised.")
    elif case == "resolved_CH_unchecked":
        require(coverage["CH"] is None, "Unchecked CH coverage should be None.")
        require(rep.country_gaps.empty, "Unchecked coverage generated gap polygons.")
        require(len(omitted) == 0, "Unchecked mapping unexpectedly omitted gap buses.")
        require(any("not checked" in a.lower() for a in report["assumptions"]),
                "Unchecked-coverage assumption is missing from the infrastructure report.")
    else:
        require(all(coverage[c] is True for c in countries), "Expected complete coverage.")
        require(rep.country_gaps.empty, "Complete coverage generated gap polygons.")

    if case == "directed_removal":
        require(("CH", "DE") not in final_pairs, "Directed removal was undone.")
        require(("DE", "CH") in final_pairs, "Reverse edge was also removed.")
    if case == "planning_DE_UK":
        require({("DE", "UK"), ("UK", "DE")} <= final_pairs,
                "DE-UK country connection is absent.")

    final.to_csv(folder / "final_edges.csv")
    physical.to_csv(folder / "physical_region_pairs.csv", index=False)
    mapped.to_csv(folder / "mapped_physical_connections.csv")
    detail = buses[["country", "x", "y"]].reindex(mapping.index).copy()
    detail["region_id"] = mapping
    detail["nearest_assignment"] = detail.index.isin(nearest)
    detail["omitted_by_gap"] = detail.index.isin(omitted)
    detail.to_csv(folder / "bus_assignments.csv")
    regions[["country", "level", "source_version"]].to_csv(folder / "target_regions.csv")
    rep.country_gaps.to_csv(folder / "country_gaps.csv")
    pd.Series(coverage, name="complete").rename_axis("country").to_csv(folder / "coverage.csv")
    (folder / "sources.md").write_text(model.energy_system.set_edges.sources_to_str(), encoding="utf-8")
    print(f"PASSED: {case}")
    print(f"Nodes={len(regions)}, directed final edges={len(final)}, physical pairs={len(physical)}")
    print(f"Mapped buses={len(mapping)}, nearest assignments={len(nearest)}, gap assignments={len(omitted)}")


def assess_inputs(model, settings, folder, query_ntc):
    import numpy as np
    import pandas as pd
    from zen_europe.datasets.dataset_collections.power_grid import PowerGrid
    from zen_europe.datasets.dataset_collections.geometry_sources import SUPPORTED_COUNTRIES
    from zen_europe.datasets.dataset_collections.power_line_capacity_limit import PowerLineCapacityLimit

    grid = PowerGrid(source_path=model.source_path)
    scope = sorted(set(SUPPORTED_COUNTRIES))
    connections = grid.get_connections()
    require(connections["rating_gw"].notna().all()
            and connections["rating_gw"].gt(0).all(), "Missing/nonpositive physical reference rating.")
    require(connections[["country_from", "country_to"]].notna().all().all(),
            "Physical endpoint country is missing.")
    connections = connections.loc[connections["country_from"].isin(scope)
                                  & connections["country_to"].isin(scope)].copy()

    def ratings_by_pair(zone=False):
        table = connections.copy()
        for side in ("from", "to"):
            values = table[f"country_{side}"]
            if zone:
                values = values.replace({"DE": "DE_LU", "LU": "DE_LU"})
            table[side] = values
        table = table.loc[table["from"] != table["to"]].copy()
        pairs = [tuple(sorted(pair)) for pair in zip(table["from"], table["to"])]
        table["a"] = [pair[0] for pair in pairs]
        table["b"] = [pair[1] for pair in pairs]
        return table.groupby(["a", "b"]).agg(
            rating_gw=("rating_gw", "sum"),
            physical_connections=("rating_gw", "size"),
        )

    country_ratings = ratings_by_pair()
    zone_ratings = ratings_by_pair(zone=True)
    country_ratings.to_csv(folder / "physical_country_borders.csv")
    zone_ratings.to_csv(folder / "physical_reference_zone_borders.csv")

    candidate_reader = grid.data["iosn_candidate_units"]
    tyndp_reader = grid.data["tyndp_electricity_modelling_results"]
    increase = PowerLineCapacityLimit._symmetric(candidate_reader.get_capacity_increase(scope))
    tyndp = PowerLineCapacityLimit._symmetric(tyndp_reader.get_export_capacity(scope))

    request_rows = []
    physical_country_pairs = set(country_ratings.index)
    for source, pairs in grid.get_planning_country_pairs().items():
        for a, b in pairs:
            if a in scope and b in scope:
                request_rows.append({"source": source, "country_a": a, "country_b": b,
                                     "has_direct_physical_connection": (a, b) in physical_country_pairs})
    requests = pd.DataFrame(request_rows, columns=["source", "country_a", "country_b", "has_direct_physical_connection"])
    requests.to_csv(folder / "planning_connections.csv", index=False)

    ntc = None
    if query_ntc:
        from zen_europe.datasets.datasets.carrier.entsoe import ENTSOE
        print("Querying historical NTC for the full supported country scope; this can take time.", flush=True)
        raw = ENTSOE(settings=settings, set_nodes=scope, source_path=model.source_path).get_transmission_capacity()
        raw.to_csv(folder / "historical_ntc_raw.csv")
        series = raw["capacity_existing"].groupby(level="edge").sum()
        ntc = pd.Series({tuple(edge.split("-")): value for edge, value in series.items()}, dtype=float)
        ntc.index = pd.MultiIndex.from_tuples(ntc.index, names=["node_from", "node_to"])

    pairs = set(increase.index) | set(tyndp.index)
    for a, b in country_ratings.index:
        pairs.update([(a, b), (b, a)])
    if ntc is not None:
        pairs.update(ntc.index)
    pairs = sorted(pair for pair in pairs if pair[0] in scope and pair[1] in scope and pair[0] != pair[1])
    index = pd.MultiIndex.from_tuples(pairs, names=["country_from", "country_to"])
    table = pd.DataFrame(index=index)
    table["rating_country_border_gw"] = [country_ratings["rating_gw"].get(tuple(sorted(p)), 0.0) for p in pairs]
    zones = [{"DE": "DE_LU", "LU": "DE_LU"}.get(c, c) for pair in pairs for c in pair]
    table["zone_from"] = zones[::2]
    table["zone_to"] = zones[1::2]
    table["rating_reference_zone_border_gw"] = [
        zone_ratings["rating_gw"].get(tuple(sorted((a, b))), 0.0) if a != b else np.nan
        for a, b in zip(table["zone_from"], table["zone_to"])
    ]
    table["candidate_increase_gw"] = increase.reindex(index).fillna(0)
    table["limit_tyndp_gw"] = tyndp.reindex(index).fillna(0)
    table["historical_ntc_gw"] = ntc.reindex(index).fillna(0) if ntc is not None else np.nan
    table["limit_candidates_gw"] = table["historical_ntc_gw"] + table["candidate_increase_gw"]
    table["limit_both_gw"] = table[["limit_candidates_gw", "limit_tyndp_gw"]].max(axis=1) if ntc is not None else np.nan
    denominator = table["rating_reference_zone_border_gw"].where(table["rating_reference_zone_border_gw"] > 0)
    for label, column in [("N", "historical_ntc_gw"), ("L_candidates", "limit_candidates_gw"),
                          ("L_tyndp", "limit_tyndp_gw"), ("L_both", "limit_both_gw")]:
        table[f"{label}_over_R_zone"] = table[column] / denominator
    table["N_exceeds_R_zone"] = table["N_over_R_zone"] > 1
    table["tyndp_below_historical_ntc"] = table["limit_tyndp_gw"] < table["historical_ntc_gw"]
    table["internal_to_reference_zone"] = table["zone_from"] == table["zone_to"]
    table["reference_zone_direction_rows"] = table.groupby(["zone_from", "zone_to"])["zone_from"].transform("size")
    table.to_csv(folder / "border_capacity_assessment.csv")

    notes = (
        "Ratings use AC s_nom * 1.0 and DC p_nom, converted to GW. All physical connections are used before target-scope filtering.\n"
        "Country borders and DE-LU reference-zone borders are both exported. DE-LU grouping exists only in this assessment.\n"
        "The old artificial DE-LU capacity insertion is not applied: that interface is internal to the planned reference zone.\n"
        "Historical NTC is a reference independent of the existing-capacity enable flag. Limit alternatives are compared, not assigned to model attributes.\n"
        "TYNDP and candidate values use the existing readers and their symmetric maximum-direction treatment.\n"
        "These are diagnostic country rows, not a final DE-LU-zone capacity allocation. Multiple country rows can refer to one zone direction; do not sum duplicate bidding-zone NTC values.\n"
        "N > R or TYNDP < N are findings for modelling review, not automatic test failures or corrected input values.\n"
        "NTC uses the existing reader, including its missing-value-to-zero treatment. A zero is not independently verified as an observed zero.\n"
        f"Historical NTC requested: {query_ntc}. Without it, N-dependent columns are intentionally empty.\n"
    )
    (folder / "ASSESSMENT_NOTES.txt").write_text(notes, encoding="utf-8")
    print("INPUT ASSESSMENT WRITTEN (not a capacity-model validation).")
    print("Planning connections without direct physical counterparts:")
    print(requests.loc[~requests["has_direct_physical_connection"]].to_string(index=False))
    if ntc is not None:
        flagged = table.loc[table["N_exceeds_R_zone"] | table["tyndp_below_historical_ntc"]]
        print("Ratio/limit findings:")
        print(flagged.to_string())
    else:
        print("NTC ratios not assessed: set QUERY_NTC=True for the next run.")


def worker(args):
    import json
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        try:
            model, settings = initialise(Path(args.repo), Path(args.config), args.case)
            if args.case == "input_assessment":
                assess_inputs(model, settings, folder, args.ntc)
            else:
                topology_case(model, settings, folder, args.case)
                if args.case == "resolved_CH_unchecked":
                    require(any("gap checking is disabled" in str(w.message).lower() for w in caught),
                            "Unchecked exclusion did not issue the general coverage warning.")
            (folder / "status.json").write_text(json.dumps({"status": "passed" if args.case != "input_assessment" else "written"}), encoding="utf-8")
        finally:
            (folder / "warnings.txt").write_text(
                "\n".join(f"{w.category.__name__}: {w.message}" for w in caught), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=(*CASES, "input_assessment"))
    parser.add_argument("--repo")
    parser.add_argument("--config")
    parser.add_argument("--output")
    parser.add_argument("--ntc", action="store_true")
    parser.add_argument("--assessment-only", action="store_true")
    args = parser.parse_args()
    if args.case:
        worker(args)
        return

    repo = Path(__file__).resolve().parents[2]
    require((repo / "zen_europe").is_dir(), "Save this script under the repo's tests/manual folder.")
    config = Path(args.config).resolve() if args.config else repo / CONFIG_RELATIVE_PATH
    require(config.is_file(), f"Config not found: {config}. Edit CONFIG_RELATIVE_PATH at the top of this script.")
    output = repo / "data/created_models/infrastructure_edge_tests" / datetime.now().strftime("R7_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print("Results:", output, flush=True)
    failures = []
    selected_cases = ("input_assessment",) if args.assessment_only else (*CASES, "input_assessment")
    for case in selected_cases:
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--case", case,
                   "--repo", str(repo), "--config", str(config), "--output", str(output / case)]
        if case == "input_assessment" and (QUERY_NTC or args.ntc):
            command.append("--ntc")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        result = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = result.stdout + "\n" + result.stderr
        (output / f"{case}.log").write_text(log, encoding="utf-8")
        print(log, flush=True)
        if result.returncode:
            failures.append(case)
    print("Results:", output)
    require(not failures, f"Failed cases: {failures}. See their .log files.")
    if args.assessment_only:
        print("INPUT ASSESSMENT COMPLETED. Topology checks were not run in this invocation.")
    else:
        print("R7 TOPOLOGY CHECKS PASSED: five real-data cases. Input assessment exported separately.")


if __name__ == "__main__":
    main()
