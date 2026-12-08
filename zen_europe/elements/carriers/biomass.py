from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from zen_creator import Model

from zen_creator.elements import Carrier
from zen_creator.utils.attribute import Attribute

from zen_europe.datasets.datasets.carrier.enspreso_biomass import (
    EnspresoBiomassPrice,
)
from zen_europe.datasets.datasets.financial.ECB import ECBInflation
from zen_europe.datasets.dataset_collections.biomass_spatial import BiomassSpatial


class Biomass(Carrier):
    """All data and assumptions for the (solid) biomass carrier."""

    name: str = "biomass"

    # solid-biomass ENSPRESO energy-commodity codes, ported from
    # Input_data_creation/carriers.py::_extract_biomass_availability
    _biomass_types = [
        "MINBIOAGRW1",
        "MINBIOFRSR1a",
        "MINBIOWOO",
        "MINBIOWOOW1",
        "MINBIOWOOW1a",
        "MINBIOMUN1",
    ]
    # Provisional inclusion shares for the spatial availability calculation.
    # The six previously selected types remain enabled.
    _biomass_usable_shares = {
        "MINBIOAGRW1": 1.0,
        "MINBIOGAS1": 0.0,
        "MINBIOFRSR1a": 1.0,
        "MINBIOCRP11": 0.0,
        "MINBIOCRP21": 0.0,
        "MINBIOCRP31": 0.0,
        "MINBIOCRP41": 0.0,
        "MINBIOCRP41a": 0.0,
        "MINBIOLIQ1": 0.0,
        "MINBIORPS1": 0.0,
        "MINBIOFRSR1": 0.0,
        "MINBIOWOO": 1.0,
        "MINBIOWOOa": 0.0,
        "MINBIOWOOW1": 1.0,
        "MINBIOWOOW1a": 1.0,
        "MINBIOMUN1": 1.0,
        "MINBIOSLU1": 0.0,
    }

    # Explicit reference where no own regional distribution is available.
    _spatial_reference_commodity = "MINBIOWOO"

    def __init__(self, model: Model, power_unit: str = "MW"):
        super().__init__(model=model, power_unit=power_unit)
        # set the inflation rate function from the ECB dataset
        # TODO make the inflation rate function directly available in the model,
        # so that it can be used by other elements as well
        ecb = ECBInflation(source_path=self.source_path)
        self.get_inflation_rate = ecb.get_inflation_rate

    # ----Example of optional methods for overriding default attributes ------

    def _set_availability_import(self) -> Attribute:
        """Return the import availability of biomass from spatially resolved ENSPRESO potentials."""
        if self.settings.availability.annual_cap_biomass_import:
            return self.availability_import

        biomass_spatial = BiomassSpatial(source_path=self.source_path)
        attr = biomass_spatial.get_availability_import(
            element=self,
            usable_shares=self._biomass_usable_shares,
            reference_commodity=self._spatial_reference_commodity,
        )

        if self.settings.scenario.sensitivity_biomass:
            attr.add_scenarios(
                [
                    biomass_spatial.get_availability_import_scenario(
                        element=self,
                        usable_shares=self._biomass_usable_shares,
                        name="biomass_low",
                        ens_scenario="ENS_Low",
                        suffix="low",
                        reference_commodity=(
                            self._spatial_reference_commodity
                        ),
                    ),
                    biomass_spatial.get_availability_import_scenario(
                        element=self,
                        usable_shares=self._biomass_usable_shares,
                        name="biomass_high",
                        ens_scenario="ENS_High",
                        suffix="high",
                        reference_commodity=(
                            self._spatial_reference_commodity
                        ),
                    ),
                ]
            )

        return attr

    def _set_availability_import_yearly(self) -> Attribute:
        """Return the import availability of biomass from spatially resolved ENSPRESO potentials."""
        if self.settings.availability.annual_cap_biomass_import:
            biomass_spatial = BiomassSpatial(source_path=self.source_path)
            return biomass_spatial.get_availability_import_yearly(
                element=self,
                usable_shares=self._biomass_usable_shares,
                reference_commodity=(self._spatial_reference_commodity),
            )

        return self.availability_import_yearly

    def _set_price_import(self) -> Attribute:
        """Return the import price of biomass from ENSPRESO potentials.

        We assume that the price of biomass is that of chips and pellets (MINBIOWOOa)
        as a proxy for the price of all solid biomass types."""
        enspreso = EnspresoBiomassPrice(self.source_path)
        return enspreso.get_price_import(
            element=self,
            biomass_types=["MINBIOWOOa"],
            regional_prices=self.settings.cost.use_nodal_biomass_prices,
        )
