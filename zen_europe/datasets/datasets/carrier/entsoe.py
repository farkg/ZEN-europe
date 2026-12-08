from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence, TypeVar, cast

import pandas as pd
import requests
from entsoe import EntsoeRawClient
from entsoe.exceptions import (
    InvalidBusinessParameterError,
    InvalidPSRTypeError,
    NoMatchingDataError,
)
from entsoe.mappings import NEIGHBOURS as _SUBZONE_NEIGHBOURS
from entsoe.parsers import parse_crossborder_flows, parse_generation, parse_loads
from zen_creator.datasets.datasets.dataset import Dataset
from zen_creator.datasets.datasets.metadata import MetaData
from zen_creator.utils.settings import Settings

from zen_europe.utils.utils import NODE_TO_ISO2

logger = logging.getLogger(__name__)

# This dataset queries the ENTSO-E Transparency Platform via the entsoe-py
# package (EntsoeRawClient for HTTP + entsoe.parsers for XML parsing), which
# is already a transitive dependency and handles the schema's edge cases
# (sparse/repeated positions, resolution mixes, retries) more robustly than a
# hand-rolled parser would. This module supplies: the country universe to
# iterate, node-name translation (EL/UK -> ENTSO-E's GR/GB), country-level
# folding of the bidding-zone adjacency table (for NTC edge selection), and
# disk caching / unit conversion on top of the raw per-country queries.

_API_KEY_ENV_VAR = "ENTSOE_API_KEY"

# Countries queried by default (the "full ENTSO-E universe" of mappable
# countries); callers subset the result to whatever nodes/edges they need.
# Keyed using the country code used elsewhere in ZEN-europe (Greece = "EL"
# and the United Kingdom = "UK", matching ENTSO-E's own "GR"/"GB").
_NODES: list[str] = [
    "AL",
    "AT",
    "BA",
    "BE",
    "BG",
    "BY",
    "CH",
    "CY",
    "CZ",
    "DE",
    "DK",
    "EE",
    "EL",
    "ES",
    "FI",
    "FR",
    "GE",
    "HR",
    "HU",
    "IE",
    "IS",
    "IT",
    "LT",
    "LU",
    "LV",
    "MD",
    "ME",
    "MK",
    "MT",
    "NL",
    "NO",
    "PL",
    "PT",
    "RO",
    "RS",
    "RU",
    "SE",
    "SI",
    "SK",
    "TR",
    "UA",
    "UK",
    "XK",
]


def _entsoe_code(node: str) -> str:
    return NODE_TO_ISO2.get(node, node)


# Bidding-zone -> country-node folding for the NEIGHBOURS adjacency table
# (entsoe-py doesn't provide this, since several countries report more than
# one bidding zone).
_SUBZONE_TO_NODE: dict[str, str] = {
    "DE_AT_LU": "DE",
    "DE_LU": "DE",
    "GB": "UK",
    "NIE": "UK",
    "GR": "EL",
    "IT_GR": "IT",
    "NO_1": "NO",
    "NO_2": "NO",
    "NO_3": "NO",
    "NO_4": "NO",
    "NO_5": "NO",
    "DK_1": "DK",
    "DK_2": "DK",
    "SE_1": "SE",
    "SE_2": "SE",
    "SE_3": "SE",
    "SE_4": "SE",
    "IT_NORD": "IT",
    "IT_NORD_AT": "IT",
    "IT_NORD_CH": "IT",
    "IT_NORD_FR": "IT",
    "IT_CNOR": "IT",
    "IT_CSUD": "IT",
    "IT_SUD": "IT",
    "IT_SARD": "IT",
    "IT_SICI": "IT",
    "IT_BRNN": "IT",
    "IT_CALA": "IT",
    "IT_FOGN": "IT",
    "IT_ROSN": "IT",
    "IE_SEM": "IE",
    "RU_KGD": "RU",
}


def _country_level_neighbours() -> dict[str, set[str]]:
    """Fold entsoe-py's bidding-zone adjacency table down to one entry per
    country node, dropping self-loops introduced by countries with several
    zones (DE, DK, NO, SE, IT, IE)."""
    neighbours: dict[str, set[str]] = {}
    for zone, adjacent_zones in _SUBZONE_NEIGHBOURS.items():
        node = _SUBZONE_TO_NODE.get(zone, zone)
        for adjacent_zone in adjacent_zones:
            adjacent_node = _SUBZONE_TO_NODE.get(adjacent_zone, adjacent_zone)
            if adjacent_node == node:
                continue
            neighbours.setdefault(node, set()).add(adjacent_node)
            neighbours.setdefault(adjacent_node, set()).add(node)
    return neighbours


_NEIGHBOURS = _country_level_neighbours()


# Errors that mean "this particular country/query has no data" rather than a
# transient failure; safe to log and skip.
_SKIP_ERRORS = (NoMatchingDataError, InvalidPSRTypeError, InvalidBusinessParameterError)

# The per-country queries are independent HTTP requests, so they run in a small
# thread pool (the platform allows 400 requests per minute per token). A request
# that fails transiently is retried before the whole query is given up on.
_MAX_WORKERS = 12
_REQUEST_ATTEMPTS = 3
_RETRY_DELAY_SECONDS = 2.0

_Item = TypeVar("_Item")
_Result = TypeVar("_Result")


class _QueryFailedError(RuntimeError):
    """A request kept failing, so the query result would be incomplete."""


def _request_with_retry(request: Callable[[], _Result], description: str) -> _Result:
    """Run `request`, retrying transient `requests` errors with a growing delay.

    Errors in `_SKIP_ERRORS` (no data) are not transient and propagate at once."""
    for attempt in range(1, _REQUEST_ATTEMPTS + 1):
        try:
            return request()
        except requests.RequestException as exc:
            if attempt == _REQUEST_ATTEMPTS:
                raise _QueryFailedError(
                    f"{description} failed after {_REQUEST_ATTEMPTS} attempts: {exc}"
                ) from exc
            logger.warning(f"{description} failed ({exc}); retrying")
            time.sleep(_RETRY_DELAY_SECONDS * attempt)
    raise AssertionError("unreachable")


def _map_parallel(
    function: Callable[[_Item], _Result], items: Sequence[_Item]
) -> list[_Result]:
    """Apply `function` to every item in a thread pool, keeping the item order.

    The first `_QueryFailedError` is raised, so a partial result is never
    returned (and therefore never cached)."""
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        return list(pool.map(function, items))


class ENTSOE(Dataset[pd.DataFrame]):
    """ENTSO-E Transparency Platform dataset class.

    Queries electricity demand, generation, installed capacity, net transfer
    capacity, and historic nuclear capacity factors from the ENTSO-E
    Transparency Platform (via entsoe-py), per country, and caches results
    under ``source_path / "02-carrier" / "entsoe"``.

    Requires an API security token in the ``ENTSOE_API_KEY`` environment
    variable. To obtain one, register on https://transparency.entsoe.eu/ and
    send an email to transparency@entsoe.eu with "Restful API access" in the
    subject line and the registered e-mail address in the body. Then log in,
    go to "My Account Settings" and generate an API token. See
    https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188-How-to-get-security-token
    """

    name = "entsoe"

    def __init__(
        self,
        settings: Settings | None,
        set_nodes: list[str],
        source_path: Path | str | None = None,
    ):
        self.settings = settings
        self.set_nodes = set_nodes
        self.last_entsoe_year = datetime.now().year - 1
        self._client: EntsoeRawClient | None = None
        super().__init__(source_path=source_path)

    def _set_metadata(self) -> MetaData:
        return MetaData(
            name=self.name,
            title="ENTSO-E Transparency Platform",
            author=["ENTSO-E"],
            publication="ENTSO-E Transparency Platform",
            publication_year=datetime.now().year,
            url="https://transparency.entsoe.eu/",
            note=(
                "Queried via the entsoe-py package against the ENTSO-E "
                "Transparency Platform RESTful API; requires an API "
                f"security token in the {_API_KEY_ENV_VAR} environment variable."
            ),
        )

    def _set_path(self) -> Path | None:
        return None

    def _set_data(self) -> pd.DataFrame:
        return pd.DataFrame()  # placeholder; actual data is queried on demand

    # -------- entsoe-py client ------------------

    @property
    def _entsoe_client(self) -> EntsoeRawClient:
        if self._client is None:
            api_key = os.environ.get(_API_KEY_ENV_VAR)
            if not api_key:
                raise RuntimeError(
                    f"ENTSO-E API key not found. Set the {_API_KEY_ENV_VAR} "
                    "environment variable to an API token.\nTo obtain one, register "
                    "on https://transparency.entsoe.eu/ and send an email to "
                    "transparency@entsoe.eu with 'Restful API access' in the subject "
                    "line and the registered e-mail address in the body. Then log in, "
                    "go to 'My Account Settings' and generate an API token. See "
                    "https://transparencyplatform.zendesk.com/hc/en-us/articles/"
                    "12845911031188-How-to-get-security-token\n"
                    "Then, add the token to your environment variables and "
                    "restart the Python process.\nYou will not need the token if you "
                    "have already have a cached dataset."
                )
            session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(
                pool_connections=1, pool_maxsize=_MAX_WORKERS
            )
            session.mount("https://", adapter)
            self._client = EntsoeRawClient(api_key=api_key, session=session)
        return self._client

    # -------- disk cache ------------------

    def _cache_paths(self, name: str) -> tuple[Path, Path]:
        if self.source_path is None:
            raise ValueError("source_path must be set to cache ENTSO-E data.")
        base = Path(self.source_path) / "02-carrier" / "entsoe" / name
        return base.with_suffix(".feather"), base.with_suffix(".json")

    def _cached_query(self, name, query):
        """Return the cached result for `name`, querying and caching it on
        first use. ENTSO-E queries loop over every country and are slow, so
        results are persisted as feather files with a small json sidecar
        recording how to restore the original index/columns."""
        data_path, meta_path = self._cache_paths(name)

        overwrite = self.settings.cache.overwrite_entsoe
        if data_path.exists() and meta_path.exists() and not overwrite:
            logger.info(f"Loading cached ENTSO-E data for '{name}' from {data_path}")
            frame = pd.read_feather(data_path)
            meta = json.loads(meta_path.read_text())
            frame = frame.set_index(list(frame.columns[: meta["n_index_levels"]]))
            if meta["columns_are_int"]:
                frame.columns = frame.columns.astype(int)
            return frame.squeeze("columns") if meta["is_series"] else frame

        logger.info(f"Querying ENTSO-E for '{name}' (this may take a while)...")
        data = query()

        is_series = isinstance(data, pd.Series)
        columns_are_int = not is_series and all(
            isinstance(c, int) for c in data.columns
        )
        reset = data.reset_index()
        reset.columns = reset.columns.astype(str)

        data_path.parent.mkdir(parents=True, exist_ok=True)
        # write to a temporary file and move it into place, so that models
        # generated in parallel (zen-europe --all) never read a half-written
        # cache; the sidecar goes last, as the cache only counts once both exist
        tmp_data_path = data_path.with_name(f"{data_path.name}.{os.getpid()}.tmp")
        reset.to_feather(tmp_data_path)
        os.replace(tmp_data_path, data_path)
        tmp_meta_path = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
        tmp_meta_path.write_text(
            json.dumps(
                {
                    "n_index_levels": data.index.nlevels,
                    "is_series": is_series,
                    "columns_are_int": columns_are_int,
                }
            )
        )
        os.replace(tmp_meta_path, meta_path)
        return data

    # -------- outward-facing accessors ------------------

    def get_demand(self) -> pd.DataFrame:
        """Hourly electricity demand [GW] per country, for the configured
        time-series year, indexed by hour of year."""
        demand = self._cached_query("demand", self._query_demand)
        demand = demand.where(demand != 0)
        demand = demand.interpolate().fillna(0)
        demand = demand / 1000  # MW -> GW
        demand = demand.reset_index(drop=True)
        demand.index.name = "time"
        return demand

    def get_generation(self, psr_type: str, year: int | None = None) -> pd.DataFrame:
        """Hourly actual generation [GW] per country for a given production
        type (see `entsoe.mappings.PSRTYPE_MAPPINGS`), indexed by hour of year.

        Args:
            psr_type: ENTSO-E production-type code, e.g. "B14" for nuclear.
            year: Year to query; defaults to `settings.time.reference_year`.
        """
        year = year if year is not None else self.last_entsoe_year
        generation = self._cached_query(
            f"generation_{psr_type}_{year}",
            lambda: self._query_generation(psr_type, year),
        )
        generation = generation.astype(float).interpolate()
        generation = generation / 1000  # MW -> GW
        generation = generation.reset_index(drop=True)
        generation.index.name = "time"
        return generation

    def get_capacity_existing(
        self, psr_type: str, year: int | None = None
    ) -> pd.Series:
        """Year-ahead installed generation capacity [GW] per country for a
        given production type, indexed by (node, year_construction).

        Args:
            psr_type: ENTSO-E production-type code, e.g. "B14" for nuclear.
            year: Year to query; defaults to `settings.time.reference_year`.
        """
        year = year if year is not None else self.last_entsoe_year
        capacity = self._cached_query(
            f"capacity_{psr_type}_{year}",
            lambda: self._query_capacity_existing(psr_type, year),
        )
        capacity = capacity.dropna()
        capacity = capacity[capacity != 0]
        return capacity / 1000  # MW -> GW

    def get_transmission_capacity(self) -> pd.DataFrame:
        """Net transfer capacity [GW] between neighbouring countries,
        indexed by (edge, year_construction), where edge is "NODE_FROM-NODE_TO".

        Countries that share a merged bidding zone (e.g. DE and LU) have no
        direct NTC series and are not included; callers modeling such edges
        need to substitute their own assumption.
        """
        year = self.settings.time.reference_year - 1
        last_entsoe_year = self.last_entsoe_year
        if year > last_entsoe_year:
            logging.info(
                f"Reference year {year} is after the last "
                f"available ENTSO-E year {last_entsoe_year}. "
                f"Using {last_entsoe_year} instead."
            )
            year = last_entsoe_year
        monthly = self.settings.data_source.use_monthly_entsoe_ntc
        # only the edges between the model nodes are queried, so the cache is
        # specific to that set of edges
        edges_hash = hashlib.sha1(json.dumps(self._ntc_edges()).encode()).hexdigest()[
            :8
        ]
        cache_name = (
            f"transmission_capacity_{'monthly' if monthly else 'yearly'}"
            f"_{year}_{edges_hash}"
        )
        capacity = self._cached_query(
            cache_name, lambda: self._query_transmission_capacity(year, monthly)
        )
        capacity = capacity.fillna(0).sort_index() / 1000  # MW -> GW
        capacity.index = pd.MultiIndex.from_arrays(
            [capacity.index, [year] * len(capacity)],
            names=["edge", "year_construction"],
        )
        return capacity.rename("capacity_existing").to_frame()

    def get_transmission_capacity_sources(self, year: int | None = None, monthly: bool | None = None) -> dict:
        """Full-scope NTC sources [MW]: combine timelines, then take maxima."""
        import tempfile

        if self.source_path is None:
            raise ValueError("source_path must be set to load/cache NTC sources")

        requested_year = (
            self.settings.time.reference_year - 1
            if year is None
            else year
        )
        if not isinstance(requested_year, int) or isinstance(requested_year, bool):
            raise TypeError("year must be an integer delivery year")

        year = min(requested_year, self.last_entsoe_year)
        if year != requested_year:
            logger.info("NTC year %s exceeds the calendar-year cap; using %s", requested_year, year)

        monthly = (
            self.settings.data_source.use_monthly_entsoe_ntc
            if monthly is None
            else monthly
        )
        if not isinstance(monthly, bool):
            raise TypeError("monthly must be True (month-ahead) or False (year-ahead)")

        product = "monthahead" if monthly else "yearahead"
        directory = (Path(self.source_path) / "02-carrier" / "entsoe" / "ntc_sources")

        registry_bytes = (directory / "candidates.json").read_bytes()
        fingerprint = hashlib.sha256(registry_bytes).hexdigest()[:12]
        cache = directory / f"{year}_{product}_{fingerprint}.json"

        if cache.exists() and not self.settings.cache.overwrite_entsoe:
            return json.loads(cache.read_text(encoding="utf-8"))

        registry = json.loads(registry_bytes)
        start, end = self._year_bounds(year)

        # Initialise once before worker threads share the client.
        _ = self._entsoe_client

        def query(eic_from, eic_to):
            return self._query_ntc_source_series(eic_from, eic_to, start, end, monthly)

        result = dict(
            year=year,
            product=product,
            borders=self._select_transmission_sources(registry, query, _map_parallel))

        handle, temporary = tempfile.mkstemp(prefix=cache.name + ".", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, cache)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

        return result

    def _query_ntc_source_series(self, area_from, area_to, start, end, monthly):
        """Return parsed MW observations with their explicit validity ends.

        Retaining Period/resolution boundaries allows interval alignment without
        carrying a value into a reporting gap or beyond its declared period.
        """
        import bs4
        from entsoe.series_parsers import _resolution_to_timedelta

        client = self._entsoe_client
        method = (
            client.query_net_transfer_capacity_monthahead
            if monthly
            else client.query_net_transfer_capacity_yearahead
        )

        try:
            xml = _request_with_retry(
                lambda: method(country_code_from=area_from, country_code_to=area_to, start=start, end=end),
                (f"Transmission capacity series from {area_from} to {area_to}"),
                )
        except _SKIP_ERRORS:
            return pd.DataFrame(columns=["value", "end"])

        soup = bs4.BeautifulSoup(xml, "html.parser")
        frames = []

        for timeseries in soup.find_all("timeseries"):
            curve = timeseries.find("curvetype").text

            for period in timeseries.find_all("period"):
                # Reuse entsoe-py's value parser for each declared Period.
                fragment = (f"<TimeSeries><curveType>{curve}</curveType>{period}</TimeSeries>")
                values = parse_crossborder_flows(fragment)

                if values.empty:
                    continue

                offset = pd.tseries.frequencies.to_offset(_resolution_to_timedelta(period.find("resolution").text))
                period_end = pd.Timestamp(period.find("end").text)

                frame = pd.DataFrame(
                    dict(
                        value=values,
                        end=[min(t + offset, period_end, end).tz_convert("UTC") for t in values.index],
                        ),
                    )
                frame.index = pd.DatetimeIndex([max(t, start).tz_convert("UTC") for t in frame.index])
                frame = frame.loc[frame.index < frame["end"]]
                frames.append(frame)

        if not frames:
            return pd.DataFrame(columns=["value", "end"])

        result = pd.concat(frames).sort_index()

        # Identical repeated records are harmless. Conflicting records cannot
        # define a unique timeline and require inspection rather than guessing.
        result = (result.reset_index(names="time").drop_duplicates().set_index("time"))

        if not result.index.is_unique:
            raise ValueError(f"Conflicting NTC intervals for {area_from} -> {area_to}")

        if len(result) > 1 and (result["end"].iloc[:-1].array > result.index[1:].array).any():
            raise ValueError(f"Overlapping NTC intervals for {area_from} -> {area_to}")

        return result

    @staticmethod
    def _select_transmission_sources(registry, query, map_queries=map):
        """Combine signed intervals before maximising; never fill missing terms."""
        from itertools import groupby

        areas = registry["areas"]
        values = {}
        output = []

        for border in registry["borders"]:
            for reverse in (False, True):
                bf, bt = (border["countries"][::-1] if reverse else border["countries"])

                def terms(candidate):
                    return [
                        (p[1], p[0], p[2] if len(p) == 3 else 1)
                        if reverse
                        else (p[0], p[1], p[2] if len(p) == 3 else 1)
                        for p in candidate["queries"]
                    ]

                def name(candidate):
                    return "".join((" - " if sign < 0 else (" + " if i else "")) + a + "->" + b for i, (a, b, sign) in enumerate(terms(candidate)))

                candidates = sorted(border["candidates"], key=lambda c: (c["extra_countries"], name(c)))

                zero = None
                selected = None

                for _, tier in groupby(candidates, key=lambda c: c["extra_countries"]):
                    tier = list(tier)

                    needed = sorted({(areas[a]["eic"], areas[b]["eic"]) for c in tier for a, b, sign in terms(c)} - values.keys())

                    def fetch(pair):
                        return query(*pair)

                    for pair, value in zip(needed, map_queries(fetch, needed), strict=True):
                        values[pair] = value

                    available = []

                    for c in tier:
                        inputs = [values[areas[a]["eic"], areas[b]["eic"]] for a, b, sign in terms(c)]

                        if any(frame.empty for frame in inputs):
                            continue

                        # The expression can change at any input's start/end. End timestamps are exclusive.
                        grid = pd.DatetimeIndex(sorted({t for frame in inputs for t in (list(frame.index) + list(frame["end"]))}))

                        columns = []

                        for frame, (_, _, sign) in zip(inputs, terms(c), strict=True):
                            aligned = frame.reindex(grid, method="ffill")
                            valid = (aligned["end"].notna() & (grid < aligned["end"]))
                            columns.append(aligned["value"].where(valid) * sign)

                        combined = pd.concat(columns, axis=1).sum(axis=1, min_count=len(columns))
                        combined = combined.loc[(grid < max(grid)) & combined.notna()]

                        if combined.empty:
                            continue

                        total = float(combined.max())

                        if not pd.notna(total) or total < 0:
                            continue

                        record = dict(
                            border_from=bf,
                            border_to=bt,
                            value_mw=total,
                            status="data" if total > 0 else "zero",
                            countries_from=(c["countries_to"] if reverse else c["countries_from"]),
                            countries_to=(c["countries_from"] if reverse else c["countries_to"]),
                            candidate=name(c),
                            )

                        if total > 0:
                            available.append((total, name(c), record))
                        elif zero is None:
                            zero = record

                    if available:
                        selected = min(available, key=lambda item: (-item[0], item[1]))[2]
                        break

                output.append(
                    selected
                    or zero
                    or dict(
                        border_from=bf,
                        border_to=bt,
                        value_mw=None,
                        status="no_data",
                        countries_from=[],
                        countries_to=[],
                        candidate=None,
                    )
                )

        return sorted(output, key=lambda r: (r["border_from"], r["border_to"]))

    # -------- per-country query loops ------------------

    def _query_demand(self) -> pd.DataFrame:
        year = self.settings.time.time_series_year
        year_entsoe = self.last_entsoe_year
        if year > year_entsoe:
            logging.info(
                f"Year {year} is after the last available ENTSO-E year "
                f"{year_entsoe}. Using {year_entsoe} instead."
            )
            year = year_entsoe
        start, end = self._year_bounds(year)
        demand = pd.DataFrame(
            index=pd.date_range(start, end, freq="1h", inclusive="left")
        )
        client = self._entsoe_client
        nodes = list(self.set_nodes)

        def query_node(node: str) -> pd.Series | None:
            logger.info(f"Querying ENTSO-E demand for {node}")
            area = _entsoe_code(node)
            try:
                xml_text = _request_with_retry(
                    lambda: client.query_load(area, start=start, end=end),
                    f"Load query for {node}",
                )
                frame = parse_loads(xml_text, process_type="A16")
            except _SKIP_ERRORS:
                try:
                    xml_text = _request_with_retry(
                        lambda: client.query_load_forecast(
                            area, start=start, end=end, process_type="A01"
                        ),
                        f"Load forecast query for {node}",
                    )
                    frame = parse_loads(xml_text, process_type="A01")
                    logger.info(f"Using forecasted load for {node}")
                except _SKIP_ERRORS:
                    logger.info(f"No demand data found for {node}")
                    return None
            series = frame.iloc[:, 0]
            if series.empty:
                return None
            return series.resample("1h").mean()

        for node, series in zip(nodes, _map_parallel(query_node, nodes), strict=True):
            if series is not None:
                demand[node] = series
        demand.index.name = "time"
        return demand

    def _query_generation(self, psr_type: str, year: int) -> pd.DataFrame:
        year_entsoe = self.last_entsoe_year
        if year > year_entsoe:
            logging.info(
                f"Year {year} is after the last available ENTSO-E year "
                f"{year_entsoe}. Using {year_entsoe} instead."
            )
            year = year_entsoe
        start, end = self._year_bounds(year)
        generation = pd.DataFrame(
            index=pd.date_range(start, end, freq="1h", inclusive="left")
        )
        client = self._entsoe_client
        nodes = list(self.set_nodes)

        def query_node(node: str) -> pd.Series | None:
            logger.info(f"Querying ENTSO-E generation for {node} of type {psr_type}")
            area = _entsoe_code(node)
            try:
                xml_text = _request_with_retry(
                    lambda: client.query_generation(
                        area, start=start, end=end, psr_type=psr_type
                    ),
                    f"Generation query for {node} ({psr_type})",
                )
            except _SKIP_ERRORS:
                logger.info(f"No generation data found for {node} ({psr_type})")
                return None
            series = parse_generation(xml_text, nett=True)
            if isinstance(series, pd.DataFrame):
                # multiple production sub-series can remain if netting wasn't
                # applicable; sum whatever generation-like columns are left
                series = series.sum(axis=1)
            if series.empty:
                return None
            return series.resample("1h").mean()

        for node, series in zip(nodes, _map_parallel(query_node, nodes), strict=True):
            if series is not None:
                generation[node] = series
        generation.index.name = "time"
        return generation

    def _query_capacity_existing(self, psr_type: str, year: int) -> pd.Series:
        year_entsoe = self.last_entsoe_year
        if year > year_entsoe:
            logging.info(
                f"Year {year} is after the last available ENTSO-E year "
                f"{year_entsoe}. Using {year_entsoe} instead."
            )
            year = year_entsoe
        start, end = self._year_bounds(year)
        client = self._entsoe_client
        nodes = list(self.set_nodes)

        def query_node(node: str) -> float | None:
            logger.info(
                f"Querying ENTSO-E installed capacity for {node} of type {psr_type}"
            )
            area = _entsoe_code(node)
            try:
                xml_text = _request_with_retry(
                    lambda: client.query_installed_generation_capacity(
                        area, start=start, end=end, psr_type=psr_type
                    ),
                    f"Installed capacity query for {node} ({psr_type})",
                )
            except _SKIP_ERRORS:
                logger.info(f"No installed capacity data found for {node} ({psr_type})")
                return None
            series = parse_generation(xml_text, nett=True)
            if isinstance(series, pd.DataFrame):
                series = series.sum(axis=1)
            if series.empty:
                return None
            series.index = cast(pd.DatetimeIndex, series.index).year
            series = series.groupby(series.index).sum()
            return (
                float(series.loc[year])
                if year in series.index
                else float(series.iloc[-1])
            )

        capacity: dict[str, float] = {
            node: value
            for node, value in zip(nodes, _map_parallel(query_node, nodes), strict=True)
            if value is not None
        }
        index = pd.MultiIndex.from_tuples(
            [(node, year) for node in capacity], names=["node", "year_construction"]
        )
        return pd.Series(
            [capacity[node] for node, _ in index], index=index, name="capacity_existing"
        )

    def _query_transmission_capacity(self, year: int, monthly: bool) -> pd.Series:
        year_entsoe = self.last_entsoe_year
        if year > year_entsoe:
            logging.info(
                f"Reference year {year} is after the last "
                f"available ENTSO-E year {year_entsoe}. "
                f"Using {year_entsoe} instead."
            )
            year = year_entsoe
        start, end = self._year_bounds(year)
        edges = self._ntc_edges()
        _ = self._entsoe_client  # create the client before the threads share it

        def query_edge(edge: tuple[str, str]) -> float:
            node_from, node_to = edge
            logger.info(
                f"Querying ENTSO-E transmission capacity from {node_from} to {node_to}"
            )
            return self._query_ntc(node_from, node_to, start, end, monthly)

        values = _map_parallel(query_edge, edges)
        capacity = {
            f"{node_from}-{node_to}": value
            for (node_from, node_to), value in zip(edges, values, strict=True)
        }
        return pd.Series(capacity, dtype=float)

    def _ntc_edges(self) -> list[tuple[str, str]]:
        """The directed neighbouring country pairs between the model nodes."""
        nodes = set(self.set_nodes).intersection(_NODES)
        return sorted(
            (node_from, node_to)
            for node_from, adjacent in _NEIGHBOURS.items()
            for node_to in adjacent
            if node_from in nodes and node_to in nodes
        )

    def _query_ntc(
        self,
        node_from: str,
        node_to: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
        monthly: bool,
    ) -> float:
        area_from = _entsoe_code(node_from)
        area_to = _entsoe_code(node_to)
        client = self._entsoe_client
        query = (
            client.query_net_transfer_capacity_monthahead
            if monthly
            else client.query_net_transfer_capacity_yearahead
        )
        try:
            xml_text = _request_with_retry(
                lambda: query(
                    country_code_from=area_from,
                    country_code_to=area_to,
                    start=start,
                    end=end,
                ),
                f"Transmission capacity query from {node_from} to {node_to}",
            )
        except _SKIP_ERRORS:
            logger.info(
                f"No transmission capacity data found from {node_from} to {node_to}"
            )
            return float("nan")
        series = parse_crossborder_flows(xml_text)
        if series.empty:
            return float("nan")
        return float(series.max())

    @staticmethod
    def _year_bounds(year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
        start = pd.Timestamp(year=year, month=1, day=1, tz="Europe/Brussels")
        end = pd.Timestamp(year=year + 1, month=1, day=1, tz="Europe/Brussels")
        return start, end
