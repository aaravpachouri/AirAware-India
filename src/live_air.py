from __future__ import annotations



import os

from datetime import datetime, timedelta, timezone

from typing import Any



import requests

from dotenv import load_dotenv





# ============================================================

# CONFIG

# ============================================================



load_dotenv()


def get_api_key() -> str | None:
    """
    Resolve the OpenAQ API key for both hosted and local usage.

    Priority:
    1. Streamlit Cloud Secrets
    2. Local environment / .env

    The key is never hard-coded into the project.
    """
    try:
        import streamlit as st

        secret_key = st.secrets.get("OPENAQ_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass

    env_key = os.getenv("OPENAQ_API_KEY")
    if env_key:
        return env_key.strip()

    return None


API_KEY = get_api_key()

BASE_URL = "https://api.openaq.org/v3"

MAX_STATION_AGE_DAYS = 14
LOCATION_PAGE_SIZE = 1000








# ============================================================

# CPCB-STYLE BREAKPOINTS

# ============================================================



CPCB_BREAKPOINTS = {
    # Continuous concentration boundaries preserve CPCB's integer anchor
    # points while avoiding gaps for fractional sensor averages.
    "pm25": [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200),
             (90, 120, 200, 300), (120, 250, 300, 400),
             (250, float("inf"), 400, 500)],
    "pm10": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 250, 100, 200),
             (250, 350, 200, 300), (350, 430, 300, 400),
             (430, float("inf"), 400, 500)],
    "no2": [(0, 40, 0, 50), (40, 80, 50, 100), (80, 180, 100, 200),
            (180, 280, 200, 300), (280, 400, 300, 400),
            (400, float("inf"), 400, 500)],
    "so2": [(0, 40, 0, 50), (40, 80, 50, 100), (80, 380, 100, 200),
            (380, 800, 200, 300), (800, 1600, 300, 400),
            (1600, float("inf"), 400, 500)],
    "o3": [(0, 50, 0, 50), (50, 100, 50, 100), (100, 168, 100, 200),
           (168, 208, 200, 300), (208, 748, 300, 400),
           (748, float("inf"), 400, 500)],
    "co": [(0, 1, 0, 50), (1, 2, 50, 100), (2, 10, 100, 200),
           (10, 17, 200, 300), (17, 34, 300, 400),
           (34, float("inf"), 400, 500)],
}





# ============================================================

# HTTP SESSION

# ============================================================



# OpenAQ occasionally returns transient 5xx responses (including 500s).
# Retry only idempotent GET requests, honour Retry-After, and let the final
# response raise normally so upstream failures are never mistaken for data.
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

_session = requests.Session()
_retry = Retry(
    total=4,
    connect=4,
    read=4,
    status=4,
    backoff_factor=0.6,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset({"GET"}),
    respect_retry_after_header=True,
    raise_on_status=False,
)
_adapter = HTTPAdapter(max_retries=_retry, pool_connections=20, pool_maxsize=20)
_session.mount("https://", _adapter)
_session.mount("http://", _adapter)

if API_KEY:
    _session.headers.update({"X-API-Key": API_KEY})





_AUTH_BLOCK_SECONDS = 3600
_auth_blocked_until = 0.0


def auth_blocked() -> bool:
    """True while OpenAQ has recently rejected the key (401/403)."""
    import time as _t

    return _t.time() < _auth_blocked_until


def _get(

    endpoint: str,

    params: dict[str, Any] | None = None,

) -> dict:



    global _auth_blocked_until
    if auth_blocked():
        raise RuntimeError(
            "OpenAQ rejected the API key (401 Unauthorized). "
            "Check that OPENAQ_API_KEY is valid and stored correctly. "
            "Requests are paused for a while to avoid hammering OpenAQ."
        )

    if not API_KEY:
        raise RuntimeError(
            "OpenAQ API key is not configured. "
            "For local use, add OPENAQ_API_KEY to your .env file. "
            "For Streamlit Cloud, add OPENAQ_API_KEY under App Settings → Secrets."
        )

    response = _session.get(
        f"{BASE_URL}{endpoint}",
        params=params,
        timeout=20,
    )

    if response.status_code in (401, 403):
        import time as _t

        _auth_blocked_until = _t.time() + _AUTH_BLOCK_SECONDS

    if response.status_code == 401:
        raise RuntimeError(
            "OpenAQ rejected the API key (401 Unauthorized). "
            "Check that OPENAQ_API_KEY is valid and stored correctly."
        )

    if response.status_code == 403:
        raise RuntimeError(
            "OpenAQ denied this request (403 Forbidden). "
            "Check the API key permissions or OpenAQ account."
        )

    response.raise_for_status()

    try:
        return response.json()
    except ValueError as exc:
        raise RuntimeError("OpenAQ returned an invalid response.") from exc





# ============================================================

# HELPERS

# ============================================================



def _normalise_parameter(name: str) -> str:



    name = name.lower().strip()



    aliases = {

        "pm2.5": "pm25",

        "pm25": "pm25",

        "particulate matter pm2.5": "pm25",



        "pm10": "pm10",

        "particulate matter pm10": "pm10",



        "nitrogen dioxide": "no2",

        "no2": "no2",



        "sulfur dioxide": "so2",

        "sulphur dioxide": "so2",

        "so2": "so2",



        "ozone": "o3",

        "o3": "o3",



        "carbon monoxide": "co",

        "co": "co",

    }



    return aliases.get(name, name)





def _parse_datetime(

    value: str | None,

) -> datetime | None:



    if not value:

        return None



    try:

        return datetime.fromisoformat(

            value.replace(

                "Z",

                "+00:00",

            )

        )



    except ValueError:

        return None





def _age_hours(

    timestamp: datetime,

) -> float:



    now = datetime.now(timezone.utc)



    if timestamp.tzinfo is None:

        timestamp = timestamp.replace(

            tzinfo=timezone.utc

        )



    return max(

        0,

        (

            now

            - timestamp.astimezone(

                timezone.utc

            )

        ).total_seconds() / 3600,

    )





# ============================================================

# LOCATION DISCOVERY

# ============================================================



def get_available_locations(

    max_pages: int = 5,

    max_age_days: int = MAX_STATION_AGE_DAYS,

) -> list[dict]:



    """

    Discover recent Indian monitoring stations.



    This endpoint is intentionally kept lightweight.

    Detailed sensor information is fetched only when

    a station is selected.

    """



    locations = []



    for page in range(

        1,

        max_pages + 1,

    ):



        data = _get(

            "/locations",

            params={

                "iso": "IN",

                "monitor": "true",

                "mobile": "false",

                "limit": LOCATION_PAGE_SIZE,

                "page": page,

            },

        )



        results = data.get(

            "results",

            []

        )



        if not results:

            break



        locations.extend(results)



        if len(results) < LOCATION_PAGE_SIZE:

            break





    cutoff = (

        datetime.now(timezone.utc).timestamp()

        - (

            max_age_days

            * 24

            * 60

            * 60

        )

    )





    usable = []



    for location in locations:



        # ----------------------------------------------------

        # LAST DATA

        # ----------------------------------------------------



        datetime_last = (

            location.get("datetimeLast")

            or {}

        )



        last = datetime_last.get(

            "utc"

        )



        timestamp = _parse_datetime(

            last

        )



        if timestamp is None:

            continue



        if timestamp.timestamp() < cutoff:

            continue





        # ----------------------------------------------------

        # COORDINATES

        # ----------------------------------------------------



        coordinates = (

            location.get(

                "coordinates"

            )

            or {}

        )



        latitude = coordinates.get(

            "latitude"

        )



        longitude = coordinates.get(

            "longitude"

        )



        if latitude is None:

            continue



        if longitude is None:

            continue





        # ----------------------------------------------------

        # SAFE PROVIDER

        # ----------------------------------------------------



        provider = (

            location.get("provider")

            or {}

        )



        provider_name = (

            provider.get(

                "name",

                "Unknown",

            )

        )





        # ----------------------------------------------------

        # SAFE COUNTRY

        # ----------------------------------------------------



        country = (

            location.get("country")

            or {}

        )





        # ----------------------------------------------------

        # SAVE LIGHTWEIGHT STATION

        # ----------------------------------------------------



        usable.append(

            {

                "id": location["id"],



                "name": (

                    location.get("name")

                    or f"Station {location['id']}"

                ),



                "locality": (

                    location.get("locality")

                    or ""

                ),



                "city": (

                    location.get("city")

                    or ""

                ),



                "state": (

                    location.get("state")

                    or ""

                ),



                "country": (

                    country.get(

                        "name",

                        "India",

                    )

                ),



                "latitude": latitude,



                "longitude": longitude,



                "timezone": (

                    location.get(

                        "timezone",

                        "Asia/Kolkata",

                    )

                ),



                "provider": provider_name,



                "last_datetime": last,

            }

        )





    # Newest first.

    usable.sort(

        key=lambda x: (

            x["last_datetime"]

            or ""

        ),

        reverse=True,

    )





    # Remove duplicates.

    unique = {}



    for location in usable:



        unique[

            location["id"]

        ] = location





    return list(

        unique.values()

    )





# ============================================================

# FULL LOCATION DETAILS

# ============================================================



def get_location(

    location_id: int,

) -> dict:



    data = _get(

        f"/locations/{location_id}"

    )



    results = data.get(

        "results",

        []

    )



    if not results:

        raise RuntimeError(

            f"Location {location_id} "

            "was not found."

        )



    return results[0]



def find_sensor_compatible_locations(
    locations: list[dict],
    reference_location: dict,
    *,
    max_candidates: int = 40,
    radius_km: float = 50.0,
) -> list[dict]:
    """Find nearby stations with richer pollutant sensor inventories.

    Uses coordinates first so discovery works even when OpenAQ city/locality
    metadata is absent or inconsistent. Falls back to exact city/state only
    when coordinates are unavailable. Inventory is a screening signal, not
    proof of hourly coverage or AQI eligibility.
    """
    def coordinates(item: dict) -> tuple[float, float] | None:
        try:
            lat = float(item.get("latitude", item.get("coordinates", {}).get("latitude")))
            lon = float(item.get("longitude", item.get("coordinates", {}).get("longitude")))
        except (TypeError, ValueError, AttributeError):
            return None
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None
        return lat, lon

    origin = coordinates(reference_location)
    reference_city = str(reference_location.get("city") or reference_location.get("locality") or "").strip().casefold()
    reference_state = str(reference_location.get("state") or "").strip().casefold()
    candidates = []
    for item in locations:
        if item.get("id") == reference_location.get("id"):
            continue
        point = coordinates(item)
        distance = None
        if origin and point:
            from math import asin, cos, radians, sin, sqrt
            lat1, lon1 = map(radians, origin)
            lat2, lon2 = map(radians, point)
            dlat, dlon = lat2 - lat1, lon2 - lon1
            a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
            distance = 6371.0 * 2 * asin(sqrt(min(1.0, a)))
            if distance > max(1.0, min(float(radius_km), 100.0)):
                continue
        elif reference_city:
            city = str(item.get("city") or item.get("locality") or "").strip().casefold()
            state = str(item.get("state") or "").strip().casefold()
            if city != reference_city or (reference_state and state and state != reference_state):
                continue
        else:
            continue
        candidates.append(({**item, "distance_km": round(distance, 1) if distance is not None else None}))
    candidates.sort(key=lambda candidate: (
        candidate.get("distance_km") is None,
        candidate.get("distance_km") if candidate.get("distance_km") is not None else float("inf"),
        candidate.get("last_datetime") or "",
    ))
    results = []
    for candidate in candidates[:max(1, min(int(max_candidates), 40))]:
        try:
            detail = get_location(int(candidate["id"]))
            mapping = _sensor_mapping(detail)
            pollutants = sorted({value[0] for value in mapping.values()})
            has_particulate = bool({"pm25", "pm10"} & set(pollutants))
            eligible_inventory = len(set(pollutants) & {"pm25", "pm10", "no2", "so2", "co", "o3"}) >= 3 and has_particulate
            results.append({
                **candidate,
                "sensor_count": len(mapping),
                "pollutants": pollutants,
                "has_particulate": has_particulate,
                "inventory_eligible": eligible_inventory,
                "metadata_error": None,
            })
        except Exception as exc:
            results.append({
                **candidate,
                "sensor_count": 0,
                "pollutants": [],
                "has_particulate": False,
                "inventory_eligible": False,
                "metadata_error": str(exc)[:200],
            })
    results.sort(
        key=lambda item: (
            not item["inventory_eligible"],
            -len(item["pollutants"]),
            item.get("distance_km") is None,
            item.get("distance_km") if item.get("distance_km") is not None else float("inf"),
            item.get("last_datetime") or "",
        )
    )
    return results


# ============================================================

# SENSOR MAPPING

# ============================================================



def _sensor_mapping(

    location: dict,

) -> dict[int, tuple[str, str]]:



    mapping = {}



    sensors = (

        location.get("sensors")

        or []

    )



    for sensor in sensors:



        sensor_id = sensor.get(

            "id"

        )



        parameter = (

            sensor.get("parameter")

            or {}

        )



        parameter_name = parameter.get(

            "name"

        )



        unit = parameter.get(

            "units",

            ""

        )



        if (

            sensor_id is None

            or not parameter_name

        ):

            continue



        pollutant = (

            _normalise_parameter(

                parameter_name

            )

        )



        mapping[sensor_id] = (

            pollutant,

            unit.lower(),

        )



    return mapping





# ============================================================

# UNIT CONVERSION

# ============================================================



def _convert_value(
    pollutant: str,
    value: float,
    unit: str,
) -> float:
    """Convert supported OpenAQ units to the units used by CPCB breakpoints.

    PM2.5, PM10, NO2, SO2 and O3 are returned in µg/m³.
    CO is returned in mg/m³. Gas conversion factors use the conventional
    25 °C, 1 atm approximation; the live AQI remains explicitly an estimate.
    """
    import math

    if pollutant not in {"pm25", "pm10", "no2", "so2", "o3", "co"}:
        raise ValueError(f"Unsupported pollutant: {pollutant}")

    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid concentration for {pollutant}: {value}")

    normalized_unit = (
        str(unit or "")
        .strip()
        .lower()
        .replace("μ", "µ")
        .replace("³", "3")
        .replace(" ", "")
    )

    is_co = pollutant == "co"
    if normalized_unit in {"µg/m3", "ug/m3"}:
        return value / 1000 if is_co else value

    if normalized_unit == "mg/m3":
        return value if is_co else value * 1000

    factors_ug_per_ppb = {"no2": 1.88, "so2": 2.62, "o3": 1.96}
    if normalized_unit == "ppb":
        if is_co:
            return value * 0.001145  # mg/m³
        if pollutant in factors_ug_per_ppb:
            return value * factors_ug_per_ppb[pollutant]
        raise ValueError(f"ppb is not a supported unit for {pollutant}")

    if normalized_unit == "ppm":
        if is_co:
            return value * 1.145  # mg/m³
        if pollutant in factors_ug_per_ppb:
            return value * factors_ug_per_ppb[pollutant] * 1000
        raise ValueError(f"ppm is not a supported unit for {pollutant}")

    raise ValueError(
        f"Unsupported OpenAQ unit {unit!r} for {pollutant}; "
        "expected µg/m³, mg/m³, ppb or ppm as applicable."
    )


# ============================================================

# LATEST MEASUREMENTS

# ============================================================



def get_latest_measurements(

    location_id: int,

    location: dict | None = None,

) -> dict:



    # --------------------------------------------------------

    # IMPORTANT:

    # The station list is lightweight.

    # Fetch full station metadata here.

    # --------------------------------------------------------



    if (

        location is None

        or not location.get("sensors")

    ):



        location = get_location(

            location_id

        )





    mapping = _sensor_mapping(

        location

    )





    if not mapping:



        raise RuntimeError(

            "No usable sensors were found "

            f"for station {location_id}."

        )





    # --------------------------------------------------------

    # LATEST VALUES

    # --------------------------------------------------------



    data = _get(

        f"/locations/{location_id}/latest",

        params={

            "limit": 100,

        },

    )





    results = data.get(

        "results",

        []

    )





    pollutants = {}



    timestamps = []





    for item in results:



        sensor_id = item.get(

            "sensorsId"

        )



        if sensor_id not in mapping:

            continue





        pollutant, unit = mapping[

            sensor_id

        ]





        if pollutant not in {

            "pm25",

            "pm10",

            "no2",

            "so2",

            "o3",

            "co",

        }:

            continue





        value = item.get(

            "value"

        )



        if value is None:

            continue





        timestamp = _parse_datetime(

            (

                item.get("datetime")

                or {}

            ).get("utc")

        )





        if timestamp:

            timestamps.append(

                timestamp

            )





        try:
            normalized_value = _convert_value(
                pollutant,
                float(value),
                unit,
            )
        except (TypeError, ValueError):
            # Do not feed unknown units or invalid concentrations into AQI
            # breakpoints. Other valid pollutant observations can still be used.
            continue

        pollutants[pollutant] = normalized_value


    if not timestamps:



        raise RuntimeError(

            "No usable measurements "

            "found for this station."

        )





    latest_timestamp = max(

        timestamps

    )





    # --------------------------------------------------------

    # SAFE METADATA

    # --------------------------------------------------------



    provider = (

        location.get("provider")

        or {}

    )



    country = (

        location.get("country")

        or {}

    )



    coordinates = (

        location.get(

            "coordinates"

        )

        or {}

    )





    return {



        "location_id": location_id,



        "location": (

            location.get("name")

            or f"Station {location_id}"

        ),



        "locality": (

            location.get(

                "locality"

            )

            or ""

        ),



        "city": (

            location.get("city")

            or ""

        ),



        "state": (

            location.get("state")

            or ""

        ),



        "country": (

            country.get(

                "name",

                "India",

            )

        ),



        "provider": (

            provider.get(

                "name",

                "Unknown",

            )

        ),



        "latitude": coordinates.get(

            "latitude"

        ),



        "longitude": coordinates.get(

            "longitude"

        ),



        "timezone": (

            location.get(

                "timezone",

                "Asia/Kolkata",

            )

        ),



        "timestamp": latest_timestamp,



        "age_hours": _age_hours(

            latest_timestamp

        ),



        "pollutants": pollutants,

    }





# ============================================================
# TIME-AVERAGED LIVE AQI INPUTS
# ============================================================

_SENSOR_FETCH_WORKERS = 4


def _fetch_sensor_hours(sensor_ids, start, end, history_days):
    """Return {sensor_id: response dict or Exception}, fetched concurrently."""
    from concurrent.futures import ThreadPoolExecutor

    def fetch(sensor_id):
        try:
            return _get(
                f"/sensors/{sensor_id}/hours",
                params={
                    "datetime_from": start.isoformat(),
                    "datetime_to": end.isoformat(),
                    "limit": 1000 if history_days > 1 else 100,
                    "page": 1,
                },
            )
        except Exception as exc:  # reported per sensor by the caller
            return exc

    ids = list(sensor_ids)
    if len(ids) <= 1:
        return {sid: fetch(sid) for sid in ids}
    workers = max(1, min(_SENSOR_FETCH_WORKERS, len(ids)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(ids, pool.map(fetch, ids)))



def get_cpcb_averaged_air_quality(
    location_id: int,
    location: dict | None = None,
    *,
    now: datetime | None = None,
    history_days: int = 1,
) -> dict:
    """Fetch full-location hourly sensor data and assess AQI data coverage.

    Always refresh the canonical location detail so a shortened station object
    from the station selector cannot silently omit pollutant sensors.
    Existing live snapshot and forecast paths are not changed.
    """
    from cpcb_live_aqi import aggregate_hourly_observations

    # The station selector can hold a reduced location object. The detail
    # endpoint is the authoritative source for the complete sensor inventory.
    try:
        full_location = get_location(location_id)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the complete sensor inventory for station "
            f"{location_id}: {exc}"
        ) from exc

    mapping = _sensor_mapping(full_location)
    end = now or datetime.now(timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    end = end.astimezone(timezone.utc)
    # The optional longer window is used by the rotating training-history
    # collector. The returned AQI coverage assessment remains a rolling 24h
    # assessment; only the raw hourly_observations list spans history_days.
    history_days = max(1, min(int(history_days), 40))
    start = end - timedelta(days=history_days)

    # Fetch every sensor's hourly series concurrently. A station can have a
    # dozen sensors and each request used to wait for the previous one, so a
    # station switch took minutes when OpenAQ was slow. Results are keyed by
    # sensor and consumed in the original order, so output is unchanged.
    sensor_responses = _fetch_sensor_hours(
        [
            sensor_id
            for sensor_id, (mapped, _unit) in mapping.items()
            if mapped in ("pm25", "pm10", "no2", "so2", "o3", "co")
        ],
        start,
        end,
        history_days,
    )

    observations: dict[str, list[dict[str, Any]]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    for pollutant in ("pm25", "pm10", "no2", "so2", "o3", "co"):
        sensors = [
            (sensor_id, unit)
            for sensor_id, (mapped_pollutant, unit) in mapping.items()
            if mapped_pollutant == pollutant
        ]
        diagnostic: dict[str, Any] = {
            "sensor_count": len(sensors),
            "sensor_ids": [sensor_id for sensor_id, _ in sensors],
            "requests_succeeded": 0,
            "hourly_records_returned": 0,
            "valid_records_parsed": 0,
            "errors": [],
        }
        for sensor_id, unit in sensors:
            try:
                response = sensor_responses[sensor_id]
                if isinstance(response, Exception):
                    raise response
                diagnostic["requests_succeeded"] += 1
                records = response.get("results", [])
                diagnostic["hourly_records_returned"] += len(records)
                for item in records:
                    stamp_data = item.get("datetimeFrom") or {}
                    if not stamp_data:
                        stamp_data = (
                            (item.get("period") or {}).get("datetimeFrom") or {}
                        )
                    timestamp = _parse_datetime(
                        stamp_data.get("utc")
                        or stamp_data.get("local")
                        or (item.get("datetime") or {}).get("utc")
                    )
                    value = item.get("value")
                    if timestamp is None or value is None:
                        continue
                    try:
                        normalized = _convert_value(
                            pollutant, float(value), unit
                        )
                    except (TypeError, ValueError, OverflowError):
                        continue
                    observations.setdefault(pollutant, []).append(
                        {
                            "timestamp": timestamp,
                            "value": normalized,
                            "sensor_id": int(sensor_id),
                        }
                    )
                    diagnostic["valid_records_parsed"] += 1
            except Exception as exc:
                diagnostic["errors"].append(
                    f"sensor {sensor_id}: {str(exc)[:200]}"
                )
        diagnostics[pollutant] = diagnostic

    result = aggregate_hourly_observations(observations, now=end)
    result["location_id"] = location_id
    result["location"] = (
        full_location.get("name") or f"Station {location_id}"
    )
    result["source"] = "OpenAQ hourly sensor averages"
    result["sensor_diagnostics"] = diagnostics
    result["hourly_observations"] = [
        {
            "pollutant": pollutant,
            "timestamp": item["timestamp"].astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "value": float(item["value"]),
            "sensor_id": int(item["sensor_id"]),
        }
        for pollutant, values in observations.items()
        for item in values
    ]
    for pollutant, metadata in result["coverage"].items():
        diagnostic = diagnostics[pollutant]
        if diagnostic["sensor_count"] == 0:
            result["rejected_pollutants"][pollutant] = (
                "station metadata contains no sensor for this pollutant"
            )
        elif diagnostic["hourly_records_returned"] == 0:
            if diagnostic["errors"]:
                result["rejected_pollutants"][pollutant] = (
                    "hourly request returned no records; see sensor diagnostics"
                )
            else:
                result["rejected_pollutants"][pollutant] = (
                    "station has sensor metadata but no hourly records in the selected window"
                )
    return result


# ============================================================

# PUBLIC AIR QUALITY FUNCTION

# ============================================================



def get_live_air_quality(

    location_id: int,

    location: dict | None = None,

) -> dict:



    return get_latest_measurements(

        location_id,

        location,

    )





# ============================================================

# FRESHNESS

# ============================================================



def get_freshness_label(

    age_hours: float,

) -> str:



    if age_hours <= 6:

        return "Recent"



    if age_hours <= 24:

        return "Delayed"



    return "Stale"





# ============================================================

# AQI SUB-INDEX

# ============================================================



def calculate_subindex(

    pollutant: str,

    concentration: float,

) -> float | None:



    breakpoints = CPCB_BREAKPOINTS.get(

        pollutant

    )



    if not breakpoints:

        return None





    for (

        c_low,

        c_high,

        i_low,

        i_high,

    ) in breakpoints:



        if (

            c_low

            <= concentration

            <= c_high

        ):



            if c_high == float(

                "inf"

            ):

                return float(

                    i_low

                )



            return (

                i_low

                + (

                    (

                        concentration

                        - c_low

                    )

                    * (

                        i_high

                        - i_low

                    )

                    / (

                        c_high

                        - c_low

                    )

                )

            )





    return None





# ============================================================

# ESTIMATED CPCB-STYLE AQI

# ============================================================



def estimate_cpcb_style_aqi(

    pollutants: dict,

) -> dict:



    subindices = {}





    for pollutant, value in pollutants.items():



        if value is None:

            continue





        index = calculate_subindex(

            pollutant,

            float(value),

        )





        if index is not None:



            subindices[pollutant] = round(

                index,

                1,

            )





    if not subindices:



        return {

            "aqi": None,

            "subindices": {},

            "normalized": {},

        }





    # Highest available pollutant sub-index.

    aqi = max(

        subindices.values()

    )





    return {

        "aqi": round(aqi),

        "subindices": subindices,

        "normalized": pollutants,

    }





# ============================================================

# AQI CATEGORY

# ============================================================



def get_aqi_category(

    aqi: float | int | None,

) -> str:



    if aqi is None:

        return "Unavailable"



    if aqi <= 50:

        return "Good"



    if aqi <= 100:

        return "Satisfactory"



    if aqi <= 200:

        return "Moderate"



    if aqi <= 300:

        return "Poor"



    if aqi <= 400:

        return "Very Poor"



    return "Severe"





# ============================================================

# TEST

# ============================================================



if __name__ == "__main__":



    print("=" * 60)

    print("AIR AWARE INDIA")

    print("OpenAQ Indian Station Discovery Test")

    print("=" * 60)



    print(

        "\nDiscovering recent Indian "

        "monitoring stations..."

    )



    try:



        stations = get_available_locations()



        print(

            f"\nFound {len(stations)} "

            "usable recent stations."

        )



        if not stations:



            print(

                "\nNo recent stations found."

            )



        else:



            print(

                "\nTop available stations:"

            )



            for station in stations[:10]:



                print(

                    f"- {station['name']}"

                    f" | {station['locality']}"

                    f" | ID: {station['id']}"

                )





            station = stations[0]



            print(

                "\nTesting first station:"

            )



            print(

                f"  {station['name']}"

            )





            data = get_live_air_quality(

                station["id"],

                station,

            )





            aqi_result = (

                estimate_cpcb_style_aqi(

                    data["pollutants"]

                )

            )





            print(

                f"\nLocation: "

                f"{data['location']}"

            )



            print(

                f"Latest: "

                f"{data['timestamp']}"

            )



            print(

                f"Age: "

                f"{data['age_hours']:.1f} hours"

            )



            print(

                f"AQI: "

                f"{aqi_result['aqi']}"

            )



            print(

                "Category: "

                f"{get_aqi_category(aqi_result['aqi'])}"

            )





            print("\nPollutants:")



            for key, value in (

                data["pollutants"].items()

            ):



                print(

                    f"  {key}: {value}"

                )





            print("\nSub-indices:")



            for key, value in (

                aqi_result["subindices"].items()

            ):



                print(

                    f"  {key}: {value}"

                )





    except Exception as error:



        print("\nERROR:")



        print(str(error))
