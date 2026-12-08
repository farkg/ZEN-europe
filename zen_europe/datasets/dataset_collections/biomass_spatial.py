"""Spatial allocation of national ENSPRESO biomass potentials.

Readers provide unmodified source data and source geometries.
The reaggregation utility transfers additive reference values.
This collection selects biomass references, applies usable shares,
scales to national amounts, and assigns availability attributes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from zen_creator import DatasetCollection, Scenario, SourceInformation

from zen_europe.datasets.datasets.carrier.enspreso_biomass import (
    EnspresoBiomassAvailability,
    EnspresoBiomassRegionalAvailability,
)
from zen_europe.utils.constants import Constants
from zen_europe.utils.spatial_reaggregation import (
    population_reference,
    reaggregate,
)


# ---------------- Usable biomass shares ----------------

def _usable_shares(biomass_types, usable_shares):
    """Return enabled factors and the complete declared share dictionary."""
    if biomass_types is None and usable_shares is None:
        raise ValueError(
            "Supply biomass_types or usable_shares."
        )

    if biomass_types is not None and usable_shares is not None:
        raise ValueError(
            "Supply either biomass_types or usable_shares, not both."
        )

    factors = (
        dict(usable_shares)
        if usable_shares is not None
        else dict.fromkeys(biomass_types or [], 1.0)
    )

    for code, value in factors.items():
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(
                f"Usable share for {code} must be finite "
                "and between 0 and 1."
            )

    enabled = {
        code: float(value)
        for code, value in factors.items()
        if value > 0
    }

    return enabled, factors

class BiomassSpatial(DatasetCollection):
    """Spatial allocation and availability of ENSPRESO biomass potentials."""

    name = "biomass_spatial"

    def _get_data(self):
        return {
            "national": EnspresoBiomassAvailability(self.source_path),
            "regional": EnspresoBiomassRegionalAvailability(self.source_path),
        }

    # ---------------- Spatial snapshot calculation ----------------

    def compute_spatial_potentials(
        self,
        element,
        biomass_types=None,
        scenario="ENS_Med",
        reference_commodity="MINBIOWOO",
        tolerance=1e-9,
        usable_shares=None,
    ):
        """Return target snapshot PJ/a, diagnostic rows and source information.

        Regional reference selection:
            own type/requested year;
            otherwise own type/2010;
            otherwise the specified reference type/2010.

        Municipal waste uses GHSL 2020 population.

        Usable shares change national amounts, not the reference distributions.
        Partial target coverage retains the full-country reference denominator.
        """
        factors, declared_shares = _usable_shares(biomass_types, usable_shares)
        biomass_types = list(factors)

        representation = element.model.spatial_representation
        target = representation.geometries

        national_reader = self.data["national"]
        regional_reader = None

        national = national_reader.get_national_potentials(biomass_types, scenario)

        if factors:
            years = sorted(national.index.get_level_values("year").unique())
        else:
            # All declared usable shares may deliberately be zero.
            years = sorted(
                national_reader.data.loc[
                    national_reader.data["Scenario"].eq(scenario),
                    "Year",
                ].unique()
            )

        if not years:
            raise ValueError(f"No national ENSPRESO values for {scenario}/{biomass_types}.")

        result = pd.DataFrame(0.0, index=target.index, columns=years)

        citations = {national_reader.name: national_reader.metadata}

        notes = []
        diagnostics = []

        # Reuse an already mapped reference within this calculation.
        reference_cache = {}

        for country, regions in target.groupby("country", sort=True):
            complete = (representation.country_coverage.get(country) is True)

            country_node = (
                complete
                and len(regions) == 1
                and regions.index[0] == country
            )

            if country_node:
                notes.append(f"{country}: complete country node; national values assigned directly.")

            for commodity in biomass_types:
                for year in years:
                    key = (country, commodity, year)

                    if key not in national.index:
                        raise ValueError(
                            "Missing national ENSPRESO amount: "
                            f"{key}/{scenario}; "
                            "not interpreted as zero."
                        )

                    amount = (float(national.loc[key]) * factors[commodity])

                    if not np.isfinite(amount) or amount < 0:
                        raise ValueError(f"Invalid national biomass amount: {key}={amount}.")

                    if amount == 0:
                        continue

                    # No spatial reference is needed for a complete country node.
                    if country_node:
                        result.loc[regions.index, year] += amount
                        continue

                    if commodity == "MINBIOMUN1":
                        cache_key = (country, "population")

                        if cache_key not in reference_cache:
                            counts, totals, diagnostic, source = (
                                population_reference(regions, element.source_path, tolerance)
                            )

                            reference_cache[cache_key] = (
                                counts,
                                float(totals.loc[country]),
                                diagnostic,
                                source,
                            )

                        (mapped, denominator, diagnostic, source) = reference_cache[cache_key]

                        citations["population_reference"] = (source.metadata)

                        reference_label = "GHSL 2020 population"
                        selection = "population"

                    else:
                        if regional_reader is None:
                            regional_reader = self.data["regional"]

                        values, selection_info = (
                            regional_reader.get_reference(
                                country,
                                commodity,
                                year,
                                scenario,
                                reference_commodity,
                            )
                        )

                        ref_type = selection_info["reference_commodity"]
                        ref_year = selection_info["reference_year"]

                        cache_key = (country, ref_type, ref_year)

                        if cache_key not in reference_cache:
                            (values, source_regions, metadata, changes) = regional_reader.load_reference_regions(values)

                            mapped, diagnostic, source = reaggregate(
                                values,
                                source_regions,
                                regions,
                                method="area",
                                tolerance=tolerance,
                                source_metadata=metadata,
                                target_metadata=representation.metadata,
                            )

                            reference_cache[cache_key] = (
                                mapped,
                                float(values.sum()),
                                diagnostic,
                                source,
                            )

                            notes.extend(changes)

                        (mapped, denominator, diagnostic, source) = reference_cache[cache_key]

                        citations[regional_reader.name] = (regional_reader.metadata)
                        citations["regional_geometry"] = (source.metadata)

                        reference_label = f"{ref_type}/{ref_year}"
                        selection = selection_info["selection"]

                    if denominator <= 0:
                        raise ValueError(f"No positive reference denominator for {key}.")

                    # Report this ratio; it does not alter the mapping.
                    raw_fraction = float(mapped.sum() / denominator)

                    if complete:
                        # Preserve the usable national total when coverage
                        # is confirmed complete, despite boundary differences.
                        if mapped.sum() <= 0:
                            raise ValueError(
                                f"Complete target country {country} "
                                "has no reference overlap."
                            )

                        allocation_denominator = float(
                            mapped.sum()
                        )
                    else:
                        # Do not redistribute content from excluded regions.
                        allocation_denominator = denominator

                    factor = amount / allocation_denominator

                    result.loc[regions.index, year] += (mapped * factor)

                    entry = diagnostic.loc[country]

                    diagnostics.append({
                        "country": country,
                        "commodity": commodity,
                        "year": year,
                        "reference": reference_label,
                        "selection": selection,
                        "source_overlap_fraction": raw_fraction,
                        "retained_fraction": float(
                            mapped.sum()
                            / allocation_denominator
                        ),
                        "contributing_PJ": float(
                            entry["contributing_source_value"]
                            * factor
                        ),
                        "split_PJ": float(
                            entry["split_source_value"]
                            * factor
                        ),
                    })

        report = pd.DataFrame(diagnostics)

        if not report.empty:
            for (
                country,
                commodity,
                selection,
                reference,
            ), rows in report.groupby(
                [
                    "country",
                    "commodity",
                    "selection",
                    "reference",
                ],
                sort=True,
            ):
                if selection not in ("own year", "population"):
                    notes.append(
                        f"{country}/{commodity}: {selection}; "
                        f"reference {reference}; "
                        f"years {rows['year'].tolist()}."
                    )

            for country, rows in report.groupby("country", sort=True):
                total = rows["contributing_PJ"].sum()

                share = (
                    rows["split_PJ"].sum() / total
                    if total > 0
                    else float("nan")
                )

                notes.append(
                    f"{country}: value-weighted disaggregation "
                    f"share {share:.6g} across commodity/year "
                    "allocations; source overlap fraction range "
                    f"{rows['source_overlap_fraction'].min():.6g}"
                    "–"
                    f"{rows['source_overlap_fraction'].max():.6g}; "
                    "retained fraction range "
                    f"{rows['retained_fraction'].min():.6g}"
                    "–"
                    f"{rows['retained_fraction'].max():.6g}."
                )

        result.index.name = "node"
        citations["target_geometry"] = representation.metadata

        description = (
            f"ENSPRESO {scenario}, usable national potentials "
            f"retained separately for {biomass_types}. "
            "Usable shares (fixed across countries and years): "
            f"{declared_shares}. "
            "Zero-share commodities are excluded from availability; "
            "usable shares are modeling assumptions, not source-data "
            "corrections. "
            "Regional references use the requested year, otherwise "
            "the same commodity in 2010. "
            "Where neither is available, the explicitly specified "
            f"reference is {reference_commodity} in 2010. "
            "Municipal waste uses GHSL 2020 population. "
            "UKI1/UKI2 are allocated to their NUTS 2013 replacement "
            "regions by area. "
            "References are mapped by compatible hierarchy or polygon "
            "overlap; uniform reference density is assumed within "
            "source polygons for overlap. "
            "Complete countries are scaled to retain national totals; "
            "partial countries retain the complete-country reference "
            "denominator, leaving excluded shares unassigned. "
            "For complete countries only, normalisation absorbs "
            "source/target boundary discrepancies, as quantified by "
            "the source overlap fractions. "
            "Disaggregation diagnostics use full values of contributing "
            "source regions, not overlap area. "
            "Population and biomass references are scaled to biomass "
            "PJ before combining the diagnostic; snapshots are not "
            "a cumulative energy budget.\n"
            + "\n".join(dict.fromkeys(notes))
        )

        return (
            result,
            report,
            SourceInformation(description=description, metadata=citations),
        )


    # ---------------- Temporal processing ----------------

    def _annual_power(
        self,
        element,
        biomass_types,
        scenario,
        reference_commodity,
        usable_shares=None,
    ):
        """Interpolate target snapshot potentials and convert PJ/a to GW."""
        potential, diagnostic, source = self.compute_spatial_potentials(
            element,
            biomass_types,
            scenario,
            reference_commodity,
            usable_shares=usable_shares,
        )

        years = range(
            int(potential.columns.min()),
            int(potential.columns.max()) + 1,
        )

        potential = (
            potential.reindex(columns=years)
            .interpolate(axis=1)
        )

        power = (
            potential
            / Constants.GJ_PER_MWH
            * 1000
            / Constants.HOURS_PER_YEAR
        )

        reference_year = element.settings.time.reference_year

        if reference_year not in power.columns:
            raise ValueError(
                f"Reference year {reference_year} is outside "
                f"ENSPRESO {min(years)}–{max(years)}."
            )

        return (
            power.loc[:, reference_year:],
            diagnostic,
            source,
        )

    @staticmethod
    def _reference_and_variation(power):
        """Separate reference-year availability and relative yearly changes."""
        baseline = power.iloc[:, 0].rename(
            "availability_import"
        )

        cannot_represent = (
            baseline.eq(0)
            & power.ne(0).any(axis=1)
        )

        if cannot_represent.any():
            raise ValueError(
                "Zero reference-year availability with positive later "
                "availability cannot be represented by multiplicative "
                "variations: "
                f"{power.index[cannot_represent].tolist()}. "
                "Use annual_cap_biomass_import=true for the absolute "
                "annual-availability route."
            )

        variation = power.div(
            baseline.replace(0, np.nan),
            axis=0,
        )

        variation.loc[baseline.eq(0)] = 1.0

        return baseline, variation


    # ---------------- Attribute assignment ----------------

    def get_availability_import(
        self,
        element,
        biomass_types=None,
        scenario="ENS_Med",
        reference_commodity="MINBIOWOO",
        usable_shares=None,
    ):
        """Assign reference-year availability and its yearly variations."""
        power, _, source = self._annual_power(
            element,
            biomass_types,
            scenario,
            reference_commodity,
            usable_shares,
        )

        baseline, variation = self._reference_and_variation(power)

        source.description += (
            " Snapshot target potentials are linearly interpolated "
            "to annual values, converted from PJ/a to GW, and "
            "variations expressed relative to the reference year."
        )

        return element.availability_import.set_data(
            source=source,
            df=baseline,
            unit="GW",
            yearly_variations_df=variation,
        )


    def get_availability_import_scenario(
        self,
        element,
        biomass_types=None,
        *,
        name,
        ens_scenario,
        suffix,
        reference_commodity="MINBIOWOO",
        usable_shares=None,
    ):
        """Create a spatial availability variation for another ENSPRESO scenario."""
        power, _, source = self._annual_power(
            element,
            biomass_types,
            ens_scenario,
            reference_commodity,
            usable_shares,
        )

        element.availability_import.add_source(source)

        baseline, variation = self._reference_and_variation(power)

        return Scenario(
            name,
            suffix=suffix,
            df=baseline,
            yearly_variations_df=variation,
        )


    def get_availability_import_yearly(
        self,
        element,
        biomass_types=None,
        scenario="ENS_Med",
        reference_commodity="MINBIOWOO",
        usable_shares=None,
    ):
        """Assign absolute annual availability in GWh."""
        power, _, source = self._annual_power(
            element,
            biomass_types,
            scenario,
            reference_commodity,
            usable_shares,
        )

        annual = (power * Constants.HOURS_PER_YEAR).T.rename_axis("year")

        source.description += (
            " Snapshot target potentials are linearly interpolated "
            "to annual values and converted from PJ/a to GWh."
        )

        return element.availability_import_yearly.set_data(
            source=source,
            df=annual,
            unit="GWh",
        )
