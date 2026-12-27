"""ENTSO-E Transparency Platform ingestion.

Token is read from the ENTSOE_TOKEN environment variable only.
Never hard-code it, never commit it. See README for how to request
a free token.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import pandas as pd
import requests

API_URL = "https://web-api.tp.entsoe.eu/api"
DOMAINS = {"FR": "10YFR-RTE------C", "DE-LU": "10Y1001A1001A82H"}
NS = {"ns": "urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3"}


def _token() -> str:
    token = os.environ.get("ENTSOE_TOKEN")
    if not token:
        raise RuntimeError(
            "ENTSOE_TOKEN is not set. Request a free token first, see README, "
            "then export ENTSOE_TOKEN=... in your shell."
        )
    return token


def _fetch(params: dict) -> str:
    params = {**params, "securityToken": _token()}
    resp = requests.get(API_URL, params=params, timeout=60)
    resp.raise_for_status()
    return resp.text


def _parse_series(xml_text: str, value_tag: str) -> pd.Series:
    """Parse TimeSeries Period points into an hourly UTC series.

    Handles PT60M and PT15M resolutions, resampling to hourly means.
    Sparse positions are forward-filled within each period, which is
    how the platform encodes unchanged values.
    """
    root = ET.fromstring(xml_text)
    points = {}
    for ts in root.iter():
        if not ts.tag.endswith("TimeSeries"):
            continue
        for period in ts:
            if not period.tag.endswith("Period"):
                continue
            start = resolution = None
            pts = {}
            for child in period:
                if child.tag.endswith("timeInterval"):
                    for sub in child:
                        if sub.tag.endswith("start"):
                            start = pd.Timestamp(sub.text)
                elif child.tag.endswith("resolution"):
                    resolution = child.text
                elif child.tag.endswith("Point"):
                    pos = val = None
                    for sub in child:
                        if sub.tag.endswith("position"):
                            pos = int(sub.text)
                        elif sub.tag.endswith(value_tag):
                            val = float(sub.text)
                    if pos is not None and val is not None:
                        pts[pos] = val
            if start is None or not pts:
                continue
            step = pd.Timedelta(minutes=15 if resolution == "PT15M" else 60)
            last = None
            for pos in range(1, max(pts) + 1):
                last = pts.get(pos, last)
                if last is not None:
                    points[start + (pos - 1) * step] = last
    if not points:
        return pd.Series(dtype=float)
    s = pd.Series(points).sort_index()
    s.index = pd.DatetimeIndex(s.index).tz_convert("UTC") if s.index.tz else s.index.tz_localize("UTC")
    return s.resample("h").mean()


def _period(start: str, end: str) -> dict:
    fmt = "%Y%m%d%H%M"
    return {
        "periodStart": pd.Timestamp(start, tz="UTC").strftime(fmt),
        "periodEnd": pd.Timestamp(end, tz="UTC").strftime(fmt),
    }


def fetch_day_ahead_prices(zone: str, start: str, end: str) -> pd.Series:
    domain = DOMAINS[zone]
    xml = _fetch({"documentType": "A44", "in_Domain": domain,
                  "out_Domain": domain, **_period(start, end)})
    return _parse_series(xml, "price.amount").rename("price")


def fetch_load_forecast(zone: str, start: str, end: str) -> pd.Series:
    xml = _fetch({"documentType": "A65", "processType": "A01",
                  "outBiddingZone_Domain": DOMAINS[zone], **_period(start, end)})
    return _parse_series(xml, "quantity").rename("load_forecast")


def fetch_wind_solar_forecast(zone: str, start: str, end: str) -> pd.DataFrame:
    """Document A69, process A01. psrType B18/B19 wind, B16 solar.

    The platform returns one TimeSeries per production type. This
    simplified parser sums all series, so split by psrType before
    using it for serious work, see docs/defense-entretien.md.
    """
    xml = _fetch({"documentType": "A69", "processType": "A01",
                  "in_Domain": DOMAINS[zone], **_period(start, end)})
    total = _parse_series(xml, "quantity")
    return total.rename("wind_solar_forecast").to_frame()
