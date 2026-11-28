"""World Bank country API enrichment with retries and offline fallback."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from retailpulse.utils import ensure_dir, read_json, write_json

LOGGER = logging.getLogger(__name__)

COUNTRY_ALIASES: dict[str, str] = {
    "EIRE": "Ireland",
    "USA": "United States",
    "RSA": "South Africa",
    "UAE": "United Arab Emirates",
    "KOREA": "Korea, Rep.",
    "CZECH REPUBLIC": "Czechia",
    "CHANNEL ISLANDS": "Jersey",
    "EUROPEAN COMMUNITY": "Belgium",
    "WEST INDIES": "Unknown",
    "UNSPECIFIED": "Unknown",
    "HONG KONG": "Hong Kong SAR, China",
    "SAUDI ARABIA": "Saudi Arabia",
    "UNITED KINGDOM": "United Kingdom",
    "UNITED STATES": "United States",
}

FALLBACK_REGIONS: dict[str, str] = {
    "United Kingdom": "Europe & Central Asia",
    "Germany": "Europe & Central Asia",
    "France": "Europe & Central Asia",
    "Ireland": "Europe & Central Asia",
    "Spain": "Europe & Central Asia",
    "Netherlands": "Europe & Central Asia",
    "Belgium": "Europe & Central Asia",
    "Switzerland": "Europe & Central Asia",
    "Portugal": "Europe & Central Asia",
    "Australia": "East Asia & Pacific",
    "Norway": "Europe & Central Asia",
    "Finland": "Europe & Central Asia",
    "Poland": "Europe & Central Asia",
    "Lithuania": "Europe & Central Asia",
    "Denmark": "Europe & Central Asia",
    "Japan": "East Asia & Pacific",
    "Iceland": "Europe & Central Asia",
    "Jersey": "Europe & Central Asia",
    "Guernsey": "Europe & Central Asia",
    "Italy": "Europe & Central Asia",
    "Cyprus": "Europe & Central Asia",
    "Sweden": "Europe & Central Asia",
    "Austria": "Europe & Central Asia",
    "United States": "North America",
    "Israel": "Middle East & North Africa",
    "Singapore": "East Asia & Pacific",
    "Lebanon": "Middle East & North Africa",
    "Malta": "Europe & Central Asia",
    "Canada": "North America",
    "Greece": "Europe & Central Asia",
    "Hong Kong SAR, China": "East Asia & Pacific",
    "South Africa": "Sub-Saharan Africa",
    "Brazil": "Latin America & Caribbean",
    "Bahrain": "Middle East & North Africa",
    "Saudi Arabia": "Middle East & North Africa",
    "Czechia": "Europe & Central Asia",
    "United Arab Emirates": "Middle East & North Africa",
    "Korea, Rep.": "East Asia & Pacific",
    "Unknown": "Unknown",
}


def _fallback_frame() -> pd.DataFrame:
    rows = [
        {
            "country_name": name,
            "cca2": None,
            "region": region,
            "subregion": None,
            "source": "fallback",
        }
        for name, region in FALLBACK_REGIONS.items()
    ]
    return pd.DataFrame(rows)


def fetch_countries(
    url: str,
    cache_path: str | Path,
    *,
    timeout: int = 30,
    retries: int = 3,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch country metadata from REST Countries and cache the normalized result."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        cached = read_json(cache_path, default=[])
        if cached:
            LOGGER.info("Using cached country metadata: %s", cache_path)
            return pd.DataFrame(cached)

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "RetailPulse/0.1 (educational capstone)"},
            )
            response.raise_for_status()
            payload = response.json()
            # World Bank returns [metadata, [country records]]. Keep a small
            # compatibility path for plain list responses as well.
            records = payload[1] if isinstance(payload, list) and len(payload) > 1 and isinstance(payload[1], list) else payload
            if isinstance(records, dict):
                records = records.get("data") or records.get("results") or []
            rows = []
            for item in records:
                if not isinstance(item, dict):
                    continue
                name = item.get("name")
                if not name:
                    continue
                region = item.get("region")
                admin_region = item.get("adminregion")
                rows.append(
                    {
                        "country_name": name,
                        "cca2": item.get("iso2Code") or item.get("id"),
                        "region": region.get("value") if isinstance(region, dict) else "Unknown",
                        "subregion": admin_region.get("value") if isinstance(admin_region, dict) else "Unknown",
                        "income_level": (item.get("incomeLevel") or {}).get("value") if isinstance(item.get("incomeLevel"), dict) else None,
                        "source": "worldbank",
                    }
                )
            if not rows:
                raise ValueError("Country API returned no usable records")
            frame = pd.DataFrame(rows).drop_duplicates(subset=["country_name"]).sort_values("country_name")
            ensure_dir(cache_path.parent)
            write_json(frame.to_dict(orient="records"), cache_path)
            LOGGER.info("Cached %s countries from the World Bank API", len(frame))
            return frame
        except Exception as exc:  # noqa: BLE001 - retry boundary
            last_error = exc
            if attempt < retries:
                wait = 2**attempt
                LOGGER.warning("Country API failed (%s); retrying in %ss", exc, wait)
                time.sleep(wait)

    if cache_path.exists():
        cached = read_json(cache_path, default=[])
        if cached:
            LOGGER.warning("Country API unavailable; using stale cache")
            return pd.DataFrame(cached)

    LOGGER.warning("Country API unavailable; using static fallback (%s)", last_error)
    return _fallback_frame()


def enrich_country_region(
    frame: pd.DataFrame,
    countries: pd.DataFrame | None = None,
    country_column: str = "country",
) -> pd.DataFrame:
    """Map dataset country labels to API region/subregion, preserving unknown values."""
    result = frame.copy()
    if country_column not in result.columns:
        result["country_region"] = "Unknown"
        result["country_subregion"] = "Unknown"
        return result

    normalized = result[country_column].astype("string").str.strip().str.upper()
    canonical = normalized.map(
        lambda value: COUNTRY_ALIASES.get(str(value), str(value).title()) if pd.notna(value) else "Unknown"
    )
    canonical = canonical.fillna("Unknown")
    result["country_canonical"] = canonical

    if countries is None or countries.empty:
        mapping = pd.DataFrame(
            [
                {"country_name": k, "country_region": v, "country_subregion": "Unknown"}
                for k, v in FALLBACK_REGIONS.items()
            ]
        )
    else:
        mapping = countries.rename(columns={"region": "country_region", "subregion": "country_subregion"})
        mapping = mapping[["country_name", "country_region", "country_subregion"]]

    merged = result.merge(
        mapping,
        left_on="country_canonical",
        right_on="country_name",
        how="left",
    )
    fallback_region = merged["country_canonical"].map(FALLBACK_REGIONS)
    merged["country_region"] = merged["country_region"].fillna(fallback_region).fillna("Unknown")
    merged["country_subregion"] = merged["country_subregion"].fillna("Unknown")
    merged = merged.drop(columns=["country_name"], errors="ignore")
    return merged


def load_country_reference(config: dict[str, Any], force: bool = False) -> pd.DataFrame:
    cache_path = Path(config["data"]["reference_dir"]) / "countries.json"
    return fetch_countries(
        config["data"]["country_api_url"],
        cache_path,
        timeout=int(config["data"]["country_api_timeout"]),
        retries=int(config["data"]["country_api_retries"]),
        force=force,
    )
