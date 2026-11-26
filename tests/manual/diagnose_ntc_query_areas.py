"""Compare country and bidding-zone NTC queries without modifying ZEN readers.

Save under tests/manual/. Uses ENTSOE_API_KEY from the environment or asks
for it locally. No token, request URL or raw exception message is exported.
The ZEN-europe cache is neither read nor changed.
"""
from datetime import datetime
from getpass import getpass
from importlib.metadata import version
from pathlib import Path
import logging
import os

import pandas as pd
import requests
from entsoe import EntsoeRawClient
from entsoe.exceptions import (
    InvalidBusinessParameterError,
    InvalidPSRTypeError,
    NoMatchingDataError,
)
from entsoe.mappings import lookup_area
from entsoe.parsers import parse_crossborder_flows

YEAR = 2021  # Match the year in historical_ntc_raw.csv.
PAIRS = [
    ("DE", "NL"),
    ("DE_LU", "NL"),
    ("NL", "DE_LU"),
    ("DK", "DE"),
    ("DK_1", "DE_LU"),
    ("DK_2", "DE_LU"),
    ("DK", "SE"),
    ("DK_1", "SE_3"),
    ("DK_2", "SE_4"),
    ("DK", "NO"),
    ("DK_1", "NO_2"),
    ("CH", "FR"),  # Control: a country pair that returned data earlier.
]
PRODUCTS = ("monthahead", "yearahead")


def clean_token(token):
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        token = token[1:-1].strip()
    return token


def run_query(client, product, area_from, area_to, start, end):
    row = {
        "product": product,
        "area_from": area_from,
        "area_to": area_to,
        "year": YEAR,
        "status": "",
        "error_type": "",
        "http_status": None,
        "n_points": 0,
        "n_valid": 0,
        "minimum_mw": None,
        "maximum_mw": None,
        "from_eic": "",
        "to_eic": "",
    }
    try:
        row["from_eic"] = lookup_area(area_from).value
        row["to_eic"] = lookup_area(area_to).value
        query = (
            client.query_net_transfer_capacity_monthahead
            if product == "monthahead"
            else client.query_net_transfer_capacity_yearahead
        )
        xml_text = query(
            country_code_from=area_from,
            country_code_to=area_to,
            start=start,
            end=end,
        )
        series = parse_crossborder_flows(xml_text)
        row["n_points"] = len(series)
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        row["n_valid"] = len(numeric)
        if len(numeric):
            row["status"] = "data"
            row["minimum_mw"] = float(numeric.min())
            row["maximum_mw"] = float(numeric.max())
        else:
            row["status"] = "empty_series"
    except NoMatchingDataError:
        row["status"] = "no_matching_data"
        row["error_type"] = "NoMatchingDataError"
    except (InvalidBusinessParameterError, InvalidPSRTypeError) as exc:
        row["status"] = "query_rejected"
        row["error_type"] = type(exc).__name__
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        code = response.status_code if response is not None else None
        row["http_status"] = code
        row["error_type"] = type(exc).__name__
        row["status"] = "authentication_failed" if code in (401, 403) else "request_failed"
    except Exception as exc:
        # Never print str(exc): HTTP exception strings can contain the token.
        row["status"] = "client_or_parser_error"
        row["error_type"] = type(exc).__name__
    return row


def main():
    repo = Path(__file__).resolve().parents[2]
    if not (repo / "zen_europe").is_dir():
        raise RuntimeError("Save this script under ZEN-europe/tests/manual/.")

    token = clean_token(os.environ.get("ENTSOE_API_KEY", ""))
    if not token:
        token = clean_token(getpass("ENTSO-E API token (without quotation marks): "))
    if not token:
        raise RuntimeError("No token supplied; no requests made.")

    output = (
        repo / "data/created_models/infrastructure_edge_tests"
        / datetime.now().strftime("NTC_query_diagnostic_%Y%m%d_%H%M%S_%f")
    )
    output.mkdir(parents=True, exist_ok=False)
    print("Results:", output, flush=True)
    start = pd.Timestamp(year=YEAR, month=1, day=1, tz="Europe/Brussels")
    end = pd.Timestamp(year=YEAR + 1, month=1, day=1, tz="Europe/Brussels")
    client = EntsoeRawClient(api_key=token, timeout=30)
    del token
    rows = []
    auth_failed = False

    # Suppress third-party logging during requests so URLs cannot expose tokens.
    previous_logging_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        for product in PRODUCTS:
            for area_from, area_to in PAIRS:
                row = run_query(client, product, area_from, area_to, start, end)
                rows.append(row)
                print(
                    f"{product:10s} {area_from:6s} -> {area_to:6s}: "
                    f"{row['status']}; n={row['n_valid']}; max_MW={row['maximum_mw']}",
                    flush=True,
                )
                if row["status"] == "authentication_failed":
                    auth_failed = True
                    break
            if auth_failed:
                break
    finally:
        logging.disable(previous_logging_disable)
        pd.DataFrame(rows).to_csv(output / "query_comparison.csv", index=False)
        (output / "diagnostic_notes.txt").write_text(
            f"Year: {YEAR}\nentsoe-py version: {version('entsoe-py')}\n"
            f"Requested interval: {start.isoformat()} to {end.isoformat()}\n"
            "Direct queries, independent of ZEN-europe caches. No country aggregation or missing-to-zero conversion.\n"
            "data = parsed numeric points; an actual zero remains a numeric zero.\n"
            "no_matching_data/empty_series do not establish zero transfer capacity.\n"
            "query_rejected means the selected parameters were rejected.\n"
            "request_failed/client_or_parser_error must be investigated, not treated as missing capacity.\n"
            "Monthly and yearly products are compared diagnostically, not used as an automatic modelling fallback.\n"
            "The listed zone pairs are probes, not a complete country-to-zone aggregation specification.\n",
            encoding="utf-8",
        )

    if auth_failed:
        raise RuntimeError("Authentication/authorisation failed. Stopped without printing token or request URL.")
    print("Diagnostic completed. Upload query_comparison.csv and diagnostic_notes.txt.")
    print("No production code or existing caches were changed.")


if __name__ == "__main__":
    main()
