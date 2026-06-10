from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


DEFAULT_BASIN_LIST = Path("examples/06-Finetuning/531_basin_list.txt")
DEFAULT_CAMELS_ATTRS = Path("data/camels_attributes_v2.0")
DEFAULT_OUTPUT_DIR = Path(
    "experiments/results/rating_curve_uncertainty/usgs_rating_curve_availability"
)
DEFAULT_CACHE_DIR = Path("data/external/usgs_rating_curve_availability")
DEFAULT_FIGURE_DIR = Path(
    "experiments/figures/rating_curve_uncertainty/usgs_rating_curve_availability"
)

RATING_FILE_TYPES = ("base", "exsa", "corr")
FIELD_MEASUREMENT_PARAMETER_CODES = ("00060", "00065")
FIELD_MEASUREMENT_PROPERTIES = "field_visit_id,parameter_code,monitoring_location_id,value,time"
ENDPOINT_TYPES = ("rating", "timeseries_metadata", "field_measurement")
STATUS_OK = "OK"
STATUS_PARTIAL = "PARTIAL_query_failed"
STATUS_ERROR = "ERROR_query_failed"
STATUS_MISSING = "MISSING"
OUTPUT_COLUMNS = [
    "basin_id",
    "usgs_site_id",
    "huc_02",
    "gauge_lat",
    "gauge_lon",
    "has_rating_any",
    "has_rating_base",
    "has_rating_exsa",
    "has_rating_corr",
    "n_rating_items",
    "has_discharge_00060_metadata",
    "discharge_period_begin",
    "discharge_period_end",
    "has_stage_00065_metadata",
    "stage_period_begin",
    "stage_period_end",
    "has_field_measurements",
    "n_field_measurements_total",
    "n_field_measurements_with_discharge",
    "n_field_measurements_with_gage_height",
    "field_measurement_begin_date",
    "field_measurement_end_date",
    "current_rating_diagnostic_candidate",
    "field_measurement_uncertainty_candidate",
    "high_flow_uncertainty_candidate",
    "historical_reconstruction_candidate",
    "feasibility_class",
    "rating_query_status",
    "timeseries_metadata_query_status",
    "field_measurement_query_status",
    "query_status",
    "error_message",
]


@dataclass
class HttpResult:
    url: str
    status_code: int | None
    text: str
    from_cache: bool
    error: str = ""
    retry_count: int = 0
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status_code is not None and 200 <= self.status_code < 300 and not self.error


class CachedHttpClient:
    def __init__(
        self,
        cache_dir: Path,
        timeout_seconds: float,
        resume: bool,
        max_retries: int,
        backoff_seconds: float,
        api_key: str = "",
        rate_limit_min_remaining: int = 25,
        rate_limit_cooldown_seconds: float = 300,
    ):
        self.cache_dir = cache_dir
        self.timeout_seconds = timeout_seconds
        self.resume = resume
        self.max_retries = max(0, max_retries)
        self.backoff_seconds = max(0.1, backoff_seconds)
        self.api_key = api_key
        self.rate_limit_min_remaining = max(0, rate_limit_min_remaining)
        self.rate_limit_cooldown_seconds = max(0.0, rate_limit_cooldown_seconds)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, url: str, cache_key: str) -> HttpResult:
        cache_path = self.cache_dir / f"{cache_key}_{_stable_hash(url)}.json"
        if self.resume and cache_path.exists():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                cached = HttpResult(
                    url=payload["url"],
                    status_code=payload["status_code"],
                    text=payload.get("text", ""),
                    from_cache=True,
                    error=payload.get("error", ""),
                    retry_count=int(payload.get("retry_count", 0) or 0),
                    headers=payload.get("headers", {}),
                )
                if cached.ok:
                    return cached
            except (json.JSONDecodeError, OSError, ValueError):
                pass

        result = self._get_with_retries(url)
        payload = {
            "url": url,
            "status_code": result.status_code,
            "text": result.text,
            "error": result.error,
            "retry_count": result.retry_count,
            "headers": {
                key: value
                for key, value in result.headers.items()
                if key.lower().startswith("x-ratelimit")
            },
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return result

    def _get_with_retries(self, url: str) -> HttpResult:
        last_result: HttpResult | None = None
        for attempt_index in range(self.max_retries + 1):
            result = self._get_once(url)
            result.retry_count = attempt_index
            last_result = result
            self._apply_rate_limit_cooldown(result)
            if result.ok or not _should_retry_http_result(result):
                return result
            if attempt_index < self.max_retries:
                time.sleep(self.backoff_seconds * (2**attempt_index))
        assert last_result is not None
        return last_result

    def _get_once(self, url: str) -> HttpResult:
        headers = {"User-Agent": "nh-usgs-rating-availability-audit/1.0"}
        if self.api_key and _is_usgs_ogc_url(url):
            headers["X-Api-Key"] = self.api_key
        request = Request(url, headers=headers)
        status_code: int | None = None
        text = ""
        error = ""
        response_headers: dict[str, str] = {}
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                status_code = response.getcode()
                response_headers = dict(response.headers.items())
                raw = response.read()
                text = raw.decode("utf-8", errors="replace")
                if _is_usgs_ogc_url(url):
                    error = _ogc_error_message(text)
        except HTTPError as exc:
            status_code = exc.code
            response_headers = dict(exc.headers.items()) if exc.headers else {}
            try:
                text = exc.read().decode("utf-8", errors="replace")
            except Exception:
                text = ""
            error = f"HTTP {exc.code}: {exc.reason}"
        except URLError as exc:
            error = f"URL error: {exc.reason}"
        except TimeoutError as exc:
            error = f"Timeout: {exc}"
        except OSError as exc:
            error = f"OS error: {exc}"

        return HttpResult(
            url=url,
            status_code=status_code,
            text=text,
            from_cache=False,
            error=error,
            headers=response_headers,
        )

    def _apply_rate_limit_cooldown(self, result: HttpResult) -> None:
        if result.from_cache or self.rate_limit_cooldown_seconds <= 0:
            return
        remaining = _rate_limit_header_int(result.headers, "x-ratelimit-remaining")
        if remaining is None or remaining > self.rate_limit_min_remaining:
            return
        limit = _rate_limit_header_int(result.headers, "x-ratelimit-limit")
        limit_text = f" of {limit}" if limit is not None else ""
        print(
            "USGS rate-limit remaining "
            f"{remaining}{limit_text}; sleeping {self.rate_limit_cooldown_seconds:g}s"
        )
        time.sleep(self.rate_limit_cooldown_seconds)


def _should_retry_http_result(result: HttpResult) -> bool:
    if result.status_code is None:
        return bool(result.error)
    if result.error.startswith("OGC error OVER_RATE_LIMIT"):
        return True
    return result.status_code in {408, 425, 429} or result.status_code >= 500


def _ogc_error_message(text: str) -> str:
    stripped = text.lstrip()
    if not stripped.startswith("{") or '"error"' not in stripped[:200]:
        return ""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return ""
    error = payload.get("error")
    if not isinstance(error, dict):
        return ""
    code = error.get("code", "UNKNOWN")
    message = error.get("message", "")
    return f"OGC error {code}: {message}".strip()


def _is_usgs_ogc_url(url: str) -> bool:
    return url.startswith("https://api.waterdata.usgs.gov/ogcapi/")


def _rate_limit_header_int(headers: dict[str, str], name: str) -> int | None:
    for key, value in headers.items():
        if key.lower() != name.lower():
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    return None


def _stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _value_to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _normalize_site_id(value: str) -> str:
    digits = re.sub(r"\D", "", str(value))
    if not digits:
        return ""
    return digits.zfill(8)


def _read_basin_list(path: Path) -> list[str]:
    basins: list[str] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            value = line.strip()
            if value and not value.startswith("#"):
                basins.append(_normalize_site_id(value))
    return basins


def _read_camels_attrs(attr_dir: Path) -> pd.DataFrame:
    name_path = attr_dir / "camels_name.txt"
    topo_path = attr_dir / "camels_topo.txt"
    attrs = pd.DataFrame({"gauge_id": []})

    if name_path.exists():
        name_df = pd.read_csv(name_path, sep=";", dtype=str)
        attrs = name_df
    if topo_path.exists():
        topo_df = pd.read_csv(topo_path, sep=";", dtype=str)
        attrs = attrs.merge(topo_df, on="gauge_id", how="outer") if not attrs.empty else topo_df

    if attrs.empty:
        return pd.DataFrame(columns=["gauge_id", "huc_02", "gauge_lat", "gauge_lon"])

    attrs["gauge_id"] = attrs["gauge_id"].map(_normalize_site_id)
    for column in ("huc_02", "gauge_lat", "gauge_lon"):
        if column not in attrs.columns:
            attrs[column] = ""
    return attrs[["gauge_id", "huc_02", "gauge_lat", "gauge_lon"]].drop_duplicates("gauge_id")


def _read_existing_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path, dtype=str).fillna("")
    if "usgs_site_id" not in frame.columns or "query_status" not in frame.columns:
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for record in frame.to_dict(orient="records"):
        if record.get("query_status") != "ERROR_query_failed":
            rows[_normalize_site_id(record.get("usgs_site_id", ""))] = record
    return rows


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return pd.read_csv(path, dtype=str).fillna("").to_dict(orient="records")


def _endpoint_status_field(endpoint_type: str) -> str:
    return f"{endpoint_type}_query_status"


def _endpoint_type_for_query(query_type: str) -> str:
    if query_type.startswith("rating"):
        return "rating"
    if query_type.endswith("_metadata"):
        return "timeseries_metadata"
    if query_type.startswith("field_measurements"):
        return "field_measurement"
    return "unknown"


def _group_failures_by_site(failed_queries: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for failure in failed_queries:
        site_id = _normalize_site_id(
            failure.get("usgs_site_id", "") or failure.get("site_id", "") or failure.get("basin_id", "")
        )
        if site_id:
            grouped.setdefault(site_id, []).append(failure)
    return grouped


def _endpoint_status_from_failures(failures: list[dict[str, Any]], any_success: bool) -> str:
    if not failures:
        return STATUS_OK
    return STATUS_PARTIAL if any_success else STATUS_ERROR


def _coerce_existing_row_statuses(
    row: dict[str, Any], site_failures: list[dict[str, Any]]
) -> dict[str, Any]:
    row = dict(row)
    failures_by_endpoint = {
        endpoint: [
            failure
            for failure in site_failures
            if _endpoint_type_for_query(str(failure.get("query_type", ""))) == endpoint
        ]
        for endpoint in ENDPOINT_TYPES
    }
    for endpoint in ENDPOINT_TYPES:
        field = _endpoint_status_field(endpoint)
        if row.get(field):
            continue
        row[field] = STATUS_PARTIAL if failures_by_endpoint[endpoint] else STATUS_OK
    return row


def _endpoints_to_query(
    existing_row: dict[str, Any] | None,
    site_failures: list[dict[str, Any]],
    resume: bool,
) -> set[str]:
    if not resume or existing_row is None:
        return set(ENDPOINT_TYPES)
    row = _coerce_existing_row_statuses(existing_row, site_failures)
    return {
        endpoint
        for endpoint in ENDPOINT_TYPES
        if row.get(_endpoint_status_field(endpoint), STATUS_MISSING) != STATUS_OK
    }


def _failure_retry_count(failure: dict[str, Any]) -> int:
    try:
        return int(failure.get("retry_count", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _field_endpoint_failed_sites(failed_endpoint_rows: list[dict[str, Any]]) -> set[str]:
    failed_sites: set[str] = set()
    for row in failed_endpoint_rows:
        if str(row.get("endpoint_type", "")) != "field_measurement":
            continue
        if str(row.get("status", "")) == STATUS_OK:
            continue
        site_id = _normalize_site_id(row.get("site_id", ""))
        if site_id:
            failed_sites.add(site_id)
    return failed_sites


def _field_measurement_needs_retry(
    row: dict[str, Any] | None,
    site_id: str,
    failed_field_endpoint_sites: set[str],
    force_field_measurements: bool,
) -> bool:
    if force_field_measurements:
        return True
    if site_id in failed_field_endpoint_sites:
        return True
    if row is None:
        return True

    status = str(row.get("field_measurement_query_status", "")).strip()
    if not status or status != STATUS_OK:
        return True

    has_field_measurements = str(row.get("has_field_measurements", "")).strip()
    return has_field_measurements == "" and status != STATUS_OK


def _collect_field_measurement_sites_to_retry(
    rows_by_site: dict[str, dict[str, Any]],
    failed_endpoint_rows: list[dict[str, Any]],
    candidate_site_ids: list[str],
    force_field_measurements: bool,
) -> list[str]:
    failed_field_endpoint_sites = _field_endpoint_failed_sites(failed_endpoint_rows)
    seen: set[str] = set()
    ordered_sites: list[str] = []
    for site_id in candidate_site_ids:
        normalized = _normalize_site_id(site_id)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        if _field_measurement_needs_retry(
            rows_by_site.get(normalized),
            normalized,
            failed_field_endpoint_sites,
            force_field_measurements,
        ):
            ordered_sites.append(normalized)
    return ordered_sites


def _status_counts(rows: list[dict[str, Any]] | dict[str, dict[str, Any]], field_name: str) -> dict[str, int]:
    values = rows.values() if isinstance(rows, dict) else rows
    counts: dict[str, int] = {}
    for row in values:
        status = str(row.get(field_name, "")).strip() or STATUS_MISSING
        counts[status] = counts.get(status, 0) + 1
    return dict(sorted(counts.items()))


def _query_url(base_url: str, params: dict[str, str]) -> str:
    return f"{base_url}?{urlencode(params)}"


def _parse_rdb(text: str) -> list[dict[str, str]]:
    lines = [line.rstrip("\n") for line in text.splitlines()]
    data_lines = [line for line in lines if line.strip() and not line.startswith("#")]
    if not data_lines:
        return []

    header = data_lines[0].split("\t")
    rows = data_lines[1:]
    if rows and all(re.fullmatch(r"\d+[a-zA-Z]", token.strip()) for token in rows[0].split("\t")):
        rows = rows[1:]

    records: list[dict[str, str]] = []
    for line in rows:
        values = line.split("\t")
        if len(values) < len(header):
            values.extend([""] * (len(header) - len(values)))
        records.append(dict(zip(header, values[: len(header)])))
    return records


def _numeric(value: Any) -> float | None:
    if value is None:
        return None
    value_text = str(value).strip()
    if not value_text:
        return None
    try:
        return float(value_text)
    except ValueError:
        return None


def _min_date(values: list[str]) -> str:
    cleaned = sorted(value for value in values if value)
    return cleaned[0] if cleaned else ""


def _max_date(values: list[str]) -> str:
    cleaned = sorted(value for value in values if value)
    return cleaned[-1] if cleaned else ""


def _rating_url(site_id: str, file_type: str) -> str:
    return _query_url(
        "https://waterdata.usgs.gov/nwisweb/get_ratings",
        {"site_no": site_id, "file_type": file_type},
    )


def _metadata_url(site_id: str, parameter_cd: str) -> str:
    return _query_url(
        "https://waterservices.usgs.gov/nwis/site/",
        {
            "format": "rdb",
            "sites": site_id,
            "siteStatus": "all",
            "seriesCatalogOutput": "true",
            "parameterCd": parameter_cd,
        },
    )


def _measurements_url(site_id: str, parameter_cd: str, cursor: str = "") -> str:
    return _measurements_batch_url([site_id], parameter_cd, cursor=cursor)


def _measurements_batch_url(site_ids: list[str], parameter_cd: str, cursor: str = "") -> str:
    params = {
        "f": "json",
        "limit": "10000",
        "monitoring_location_id": ",".join(f"USGS-{site_id}" for site_id in site_ids),
        "parameter_code": parameter_cd,
        "properties": FIELD_MEASUREMENT_PROPERTIES,
        "skipGeometry": "true",
    }
    if cursor:
        params["cursor"] = cursor
    return _query_url(
        "https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/items",
        params,
    )


def _looks_like_missing_response(text: str) -> bool:
    lowered = text.lower()
    missing_markers = [
        "no ratings are available",
        "no sites/data found",
        "no data available",
        "data is not available",
        "site number is invalid",
        "not found",
        "there are no measurements",
    ]
    return any(marker in lowered for marker in missing_markers)


def _count_rating_items(text: str) -> int:
    count = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.match(r"^[+-]?\d+(\.\d+)?([ \t,;]+[+-]?\d+(\.\d+)?){1,}", stripped):
            count += 1
    return count


def _query_rating_availability(
    client: CachedHttpClient,
    site_id: str,
    download_dir: Path,
    download_rating_files: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], str]:
    data: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    n_rating_items = 0
    any_success = False

    for file_type in RATING_FILE_TYPES:
        url = _rating_url(site_id, file_type)
        result = client.get(url, f"rating_{site_id}_{file_type}")
        any_success = any_success or result.ok
        n_items = _count_rating_items(result.text) if result.ok else 0
        has_rating = bool(result.ok and n_items > 0 and not _looks_like_missing_response(result.text))
        n_rating_items += n_items
        data[f"has_rating_{file_type}"] = has_rating

        saved_path = ""
        if has_rating and download_rating_files:
            download_dir.mkdir(parents=True, exist_ok=True)
            target = download_dir / f"{site_id}_{file_type}.txt"
            target.write_text(result.text, encoding="utf-8")
            saved_path = str(target)

        manifest_rows.append(
            {
                "usgs_site_id": site_id,
                "file_type": file_type,
                "url": result.url,
                "status_code": result.status_code or "",
                "has_rating": _bool_text(has_rating),
                "n_rating_items": n_items,
                "saved_path": saved_path,
                "downloaded_rating_file": _bool_text(bool(saved_path)),
                "from_cache": _bool_text(result.from_cache),
                "error_message": result.error,
                "retry_count": result.retry_count,
            }
        )
        if not result.ok and (result.error or result.status_code is not None):
            failures.append(
                {
                    "query_type": f"rating_{file_type}",
                    "url": result.url,
                    "status_code": str(result.status_code or ""),
                    "error_message": result.error or f"HTTP {result.status_code}",
                    "retry_count": result.retry_count,
                }
            )

    data["has_rating_any"] = any(bool(data[f"has_rating_{item}"]) for item in RATING_FILE_TYPES)
    data["n_rating_items"] = n_rating_items
    data["rating_query_status"] = _endpoint_status_from_failures(failures, any_success)
    return data, manifest_rows, failures, data["rating_query_status"]


def _query_parameter_metadata(
    client: CachedHttpClient, site_id: str, parameter_cd: str, label: str
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    url = _metadata_url(site_id, parameter_cd)
    result = client.get(url, f"metadata_{site_id}_{parameter_cd}")
    failures: list[dict[str, Any]] = []

    records = _parse_rdb(result.text) if result.ok else []
    parameter_records = [
        record
        for record in records
        if record.get("parm_cd") == parameter_cd or record.get("parameter_cd") == parameter_cd
    ]
    begin_values = [
        record.get("begin_date", "")
        or record.get("begin_dt", "")
        or record.get("period_begin_date", "")
        for record in parameter_records
    ]
    end_values = [
        record.get("end_date", "") or record.get("end_dt", "") or record.get("period_end_date", "")
        for record in parameter_records
    ]

    if not result.ok and (result.error or result.status_code is not None):
        failures.append(
            {
                "query_type": f"{label}_metadata",
                "url": result.url,
                "status_code": str(result.status_code or ""),
                "error_message": result.error or f"HTTP {result.status_code}",
                "retry_count": result.retry_count,
            }
        )

    return (
        {
            f"has_{label}_{parameter_cd}_metadata": bool(parameter_records),
            f"{label}_period_begin": _min_date(begin_values),
            f"{label}_period_end": _max_date(end_values),
        },
        failures,
        result.ok,
    )


def _next_cursor(payload: dict[str, Any]) -> str:
    for link in payload.get("links", []):
        if link.get("rel") != "next":
            continue
        href = link.get("href", "")
        match = re.search(r"[?&]cursor=([^&]+)", href)
        if match:
            return match.group(1)
    return ""


def _query_field_measurement_features(
    client: CachedHttpClient, site_id: str, parameter_cd: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    features: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    cursor = ""
    any_success = False

    for page_index in range(1, 21):
        url = _measurements_url(site_id, parameter_cd, cursor=cursor)
        result = client.get(url, f"measurements_{site_id}_{parameter_cd}_p{page_index}")
        if not result.ok and (result.error or result.status_code is not None):
            failures.append(
                {
                    "query_type": f"field_measurements_{parameter_cd}",
                    "url": result.url,
                    "status_code": str(result.status_code or ""),
                    "error_message": result.error or f"HTTP {result.status_code}",
                    "retry_count": result.retry_count,
                }
            )
            break
        any_success = any_success or result.ok

        try:
            payload = json.loads(result.text)
        except json.JSONDecodeError as exc:
            failures.append(
                {
                    "query_type": f"field_measurements_{parameter_cd}",
                    "url": result.url,
                    "status_code": str(result.status_code or ""),
                    "error_message": f"Invalid JSON: {exc}",
                    "retry_count": result.retry_count,
                }
            )
            break

        features.extend(payload.get("features", []))
        cursor = _next_cursor(payload)
        if not cursor:
            break
    else:
        failures.append(
            {
                "query_type": f"field_measurements_{parameter_cd}",
                "url": _measurements_url(site_id, parameter_cd, cursor=cursor),
                "status_code": "",
                "error_message": "Stopped after 20 OGC API pages",
                "retry_count": 0,
            }
        )

    return features, failures, any_success


def _query_field_measurements(
    client: CachedHttpClient, site_id: str
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    failures: list[dict[str, Any]] = []
    discharge_features, discharge_failures, discharge_success = _query_field_measurement_features(
        client, site_id, "00060"
    )
    gage_features, gage_failures, gage_success = _query_field_measurement_features(client, site_id, "00065")
    failures.extend(discharge_failures)
    failures.extend(gage_failures)
    any_success = discharge_success or gage_success

    all_features = discharge_features + gage_features
    visit_ids = {
        feature.get("properties", {}).get("field_visit_id") or feature.get("id")
        for feature in all_features
        if feature.get("properties", {}).get("field_visit_id") or feature.get("id")
    }
    dates = [
        str(feature.get("properties", {}).get("time", ""))[:10]
        for feature in all_features
        if feature.get("properties", {}).get("time")
    ]
    discharge_count = sum(
        1
        for feature in discharge_features
        if _numeric(feature.get("properties", {}).get("value")) is not None
    )
    gage_count = sum(
        1 for feature in gage_features if _numeric(feature.get("properties", {}).get("value")) is not None
    )

    return (
        {
            "has_field_measurements": bool(all_features),
            "n_field_measurements_total": len(visit_ids) if visit_ids else len(all_features),
            "n_field_measurements_with_discharge": discharge_count,
            "n_field_measurements_with_gage_height": gage_count,
            "field_measurement_begin_date": _min_date(dates),
            "field_measurement_end_date": _max_date(dates),
            "field_measurement_query_status": _endpoint_status_from_failures(
                failures, any_success
            ),
        },
        failures,
        _endpoint_status_from_failures(failures, any_success),
    )


def _empty_field_measurement_data(status: str = STATUS_MISSING) -> dict[str, Any]:
    return {
        "has_field_measurements": False,
        "n_field_measurements_total": 0,
        "n_field_measurements_with_discharge": 0,
        "n_field_measurements_with_gage_height": 0,
        "field_measurement_begin_date": "",
        "field_measurement_end_date": "",
        "field_measurement_query_status": status,
    }


def _field_query_summary(
    site_ids: list[str], parameter_cd: str, page_index: int, cursor: str
) -> str:
    first_site = site_ids[0] if site_ids else ""
    last_site = site_ids[-1] if site_ids else ""
    cursor_text = "present" if cursor else "none"
    return (
        "field-measurements OGC "
        f"parameter_code={parameter_cd}; n_sites={len(site_ids)}; "
        f"first_site={first_site}; last_site={last_site}; page={page_index}; cursor={cursor_text}; "
        f"properties={FIELD_MEASUREMENT_PROPERTIES}; skipGeometry=true"
    )


def _site_id_from_feature(feature: dict[str, Any]) -> str:
    monitoring_location = str(feature.get("properties", {}).get("monitoring_location_id", ""))
    return _normalize_site_id(monitoring_location)


def _record_field_feature(
    feature: dict[str, Any],
    site_accumulators: dict[str, dict[str, Any]],
    visit_ids_by_site: dict[str, set[str]],
) -> None:
    site_id = _site_id_from_feature(feature)
    if site_id not in site_accumulators:
        return
    props = feature.get("properties", {})
    parameter_cd = str(props.get("parameter_code", ""))
    value = _numeric(props.get("value"))
    if value is None:
        return

    site_accumulators[site_id]["has_field_measurements"] = True
    if parameter_cd == "00060":
        site_accumulators[site_id]["n_field_measurements_with_discharge"] += 1
    elif parameter_cd == "00065":
        site_accumulators[site_id]["n_field_measurements_with_gage_height"] += 1

    visit_id = str(props.get("field_visit_id") or feature.get("id") or "")
    if visit_id:
        visit_ids_by_site[site_id].add(visit_id)

    timestamp = str(props.get("time", ""))[:10]
    if timestamp:
        site_accumulators[site_id].setdefault("_dates", []).append(timestamp)


def _query_field_measurement_batch_parameter(
    client: CachedHttpClient,
    batch_index: int,
    site_ids: list[str],
    parameter_cd: str,
    sleep_seconds: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], bool]:
    features: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    cursor = ""
    any_success = False

    for page_index in range(1, 101):
        batch_id = f"{batch_index:04d}_{parameter_cd}_p{page_index:03d}"
        url = _measurements_batch_url(site_ids, parameter_cd, cursor=cursor)
        result = client.get(url, f"measurements_batch_{batch_id}")
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        query_summary = _field_query_summary(site_ids, parameter_cd, page_index, cursor)

        if not result.ok and (result.error or result.status_code is not None):
            error_message = result.error or f"HTTP {result.status_code}"
            failures.append(
                {
                    "query_type": f"field_measurements_batch_{parameter_cd}",
                    "url": result.url,
                    "status_code": str(result.status_code or ""),
                    "error_message": error_message,
                    "retry_count": result.retry_count,
                }
            )
            manifest_rows.append(
                {
                    "batch_id": batch_id,
                    "n_sites": len(site_ids),
                    "endpoint_url_or_query_summary": query_summary,
                    "status": STATUS_ERROR,
                    "n_features": 0,
                    "timestamp_utc": timestamp_utc,
                    "error_message": error_message,
                }
            )
            break

        try:
            payload = json.loads(result.text)
        except json.JSONDecodeError as exc:
            failures.append(
                {
                    "query_type": f"field_measurements_batch_{parameter_cd}",
                    "url": result.url,
                    "status_code": str(result.status_code or ""),
                    "error_message": f"Invalid JSON: {exc}",
                    "retry_count": result.retry_count,
                }
            )
            manifest_rows.append(
                {
                    "batch_id": batch_id,
                    "n_sites": len(site_ids),
                    "endpoint_url_or_query_summary": query_summary,
                    "status": STATUS_ERROR,
                    "n_features": 0,
                    "timestamp_utc": timestamp_utc,
                    "error_message": f"Invalid JSON: {exc}",
                }
            )
            break

        if isinstance(payload.get("error"), dict):
            error = payload["error"]
            error_message = f"OGC error {error.get('code', 'UNKNOWN')}: {error.get('message', '')}".strip()
            failures.append(
                {
                    "query_type": f"field_measurements_batch_{parameter_cd}",
                    "url": result.url,
                    "status_code": str(result.status_code or ""),
                    "error_message": error_message,
                    "retry_count": result.retry_count,
                }
            )
            manifest_rows.append(
                {
                    "batch_id": batch_id,
                    "n_sites": len(site_ids),
                    "endpoint_url_or_query_summary": query_summary,
                    "status": STATUS_ERROR,
                    "n_features": 0,
                    "timestamp_utc": timestamp_utc,
                    "error_message": error_message,
                }
            )
            break

        page_features = payload.get("features", [])
        features.extend(page_features)
        any_success = True
        cursor = _next_cursor(payload)
        manifest_rows.append(
            {
                "batch_id": batch_id,
                "n_sites": len(site_ids),
                "endpoint_url_or_query_summary": query_summary,
                "status": STATUS_OK,
                "n_features": len(page_features),
                "timestamp_utc": timestamp_utc,
                "error_message": "",
            }
        )
        if not cursor:
            break
        _sleep(sleep_seconds)
    else:
        failures.append(
            {
                "query_type": f"field_measurements_batch_{parameter_cd}",
                "url": _measurements_batch_url(site_ids, parameter_cd, cursor=cursor),
                "status_code": "",
                "error_message": "Stopped after 100 OGC API pages",
                "retry_count": 0,
            }
        )

    return features, failures, manifest_rows, any_success


def _query_field_measurement_batches(
    client: CachedHttpClient,
    site_ids: list[str],
    batch_size: int,
    sleep_seconds: float,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    clean_site_ids = [_normalize_site_id(site_id) for site_id in site_ids if _normalize_site_id(site_id)]
    site_accumulators = {
        site_id: _empty_field_measurement_data(status=STATUS_MISSING) for site_id in clean_site_ids
    }
    visit_ids_by_site = {site_id: set() for site_id in clean_site_ids}
    failures_by_site: dict[str, list[dict[str, Any]]] = {site_id: [] for site_id in clean_site_ids}
    success_by_site: dict[str, bool] = {site_id: False for site_id in clean_site_ids}
    manifest_rows: list[dict[str, Any]] = []
    all_failures: list[dict[str, Any]] = []
    batch_size = max(1, batch_size)
    total_batches = (len(clean_site_ids) + batch_size - 1) // batch_size

    for batch_index, start in enumerate(range(0, len(clean_site_ids), batch_size), start=1):
        batch_site_ids = clean_site_ids[start : start + batch_size]
        batch_failures: list[dict[str, Any]] = []
        batch_success = False
        batch_feature_count = 0
        batch_error_message = ""
        for parameter_cd in FIELD_MEASUREMENT_PARAMETER_CODES:
            features, parameter_failures, parameter_manifest, parameter_success = (
                _query_field_measurement_batch_parameter(
                    client, batch_index, batch_site_ids, parameter_cd, sleep_seconds
                )
            )
            batch_failures.extend(parameter_failures)
            if parameter_failures:
                batch_error_message = "; ".join(
                    str(failure.get("error_message", "")) for failure in parameter_failures
                )
            batch_feature_count += len(features)
            batch_success = batch_success or parameter_success
            if parameter_success:
                for site_id in batch_site_ids:
                    success_by_site[site_id] = True
            for feature in features:
                _record_field_feature(feature, site_accumulators, visit_ids_by_site)
            _sleep(sleep_seconds)

        for failure in batch_failures:
            for site_id in batch_site_ids:
                site_failure = dict(failure)
                site_failure["batch_site_count"] = len(batch_site_ids)
                failures_by_site[site_id].append(site_failure)
                all_failures.append({"site_id": site_id, **site_failure})

        for site_id in batch_site_ids:
            dates = site_accumulators[site_id].pop("_dates", [])
            site_accumulators[site_id]["n_field_measurements_total"] = len(
                visit_ids_by_site[site_id]
            )
            site_accumulators[site_id]["field_measurement_begin_date"] = _min_date(dates)
            site_accumulators[site_id]["field_measurement_end_date"] = _max_date(dates)
            site_accumulators[site_id]["field_measurement_query_status"] = (
                STATUS_PARTIAL if failures_by_site[site_id] else STATUS_OK
            )

        batch_status = STATUS_PARTIAL if batch_failures else STATUS_OK
        manifest_rows.append(
            {
                "batch_id": f"{batch_index:04d}",
                "n_sites": len(batch_site_ids),
                "endpoint_url_or_query_summary": (
                    "field-measurements OGC "
                    f"parameter_codes={','.join(FIELD_MEASUREMENT_PARAMETER_CODES)}; "
                    f"n_sites={len(batch_site_ids)}; first_site={batch_site_ids[0]}; "
                    f"last_site={batch_site_ids[-1]}; properties={FIELD_MEASUREMENT_PROPERTIES}; "
                    "skipGeometry=true"
                ),
                "status": batch_status,
                "n_features": batch_feature_count,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "error_message": batch_error_message,
            }
        )
        if batch_status == STATUS_OK:
            print(
                f"[field batch {batch_index}/{total_batches}] "
                f"n_sites={len(batch_site_ids)} status={STATUS_OK} n_features={batch_feature_count}"
            )
        else:
            print(
                f"[field batch {batch_index}/{total_batches}] "
                f"n_sites={len(batch_site_ids)} status={STATUS_PARTIAL} error={batch_error_message}"
            )

        if batch_failures:
            failed_batches = {
                str(row.get("batch_id", ""))
                for row in manifest_rows
                if row.get("status") != STATUS_OK and str(row.get("batch_id", "")).startswith(f"{batch_index:04d}_")
            }
            if not failed_batches:
                failed_batches = {f"{batch_index:04d}_unknown"}
            print(
                f"Field-measurement batch {batch_index} ended {STATUS_PARTIAL} for "
                f"{len(batch_site_ids)} sites"
            )

    return site_accumulators, all_failures, manifest_rows


def _classify(row: dict[str, Any], failures: list[dict[str, str]]) -> None:
    has_rating_any = _value_to_bool(row["has_rating_any"])
    has_discharge = _value_to_bool(row["has_discharge_00060_metadata"])
    has_stage = _value_to_bool(row["has_stage_00065_metadata"])
    has_measurements = _value_to_bool(row["has_field_measurements"])
    n_discharge_measurements = int(row["n_field_measurements_with_discharge"] or 0)
    n_gage_measurements = int(row["n_field_measurements_with_gage_height"] or 0)

    row["current_rating_diagnostic_candidate"] = has_rating_any and (has_discharge or has_stage)
    row["field_measurement_uncertainty_candidate"] = (
        n_discharge_measurements >= 10 and n_gage_measurements >= 10
    )
    row["high_flow_uncertainty_candidate"] = (
        n_discharge_measurements >= 50 and n_gage_measurements >= 50 and has_discharge
    )
    row["historical_reconstruction_candidate"] = (
        has_discharge and has_stage and has_measurements and (has_rating_any or n_gage_measurements >= 10)
    )

    endpoint_statuses = [
        row.get("rating_query_status", STATUS_MISSING),
        row.get("timeseries_metadata_query_status", STATUS_MISSING),
        row.get("field_measurement_query_status", STATUS_MISSING),
    ]
    if all(status == STATUS_OK for status in endpoint_statuses):
        query_status = STATUS_OK
    elif all(status == STATUS_ERROR for status in endpoint_statuses):
        query_status = STATUS_ERROR
    else:
        query_status = STATUS_PARTIAL

    if query_status == STATUS_ERROR and not any(
        [
            has_rating_any,
            has_discharge,
            has_stage,
            has_measurements,
            n_discharge_measurements,
            n_gage_measurements,
        ]
    ):
        feasibility_class = "ERROR_query_failed"
    elif has_rating_any:
        feasibility_class = "A_current_rating_available"
    elif row["field_measurement_uncertainty_candidate"]:
        feasibility_class = "B_field_measurement_fit_possible"
    elif has_discharge and has_stage and has_measurements:
        feasibility_class = "C_possible_historical_reconstruction"
    elif has_discharge or has_stage:
        feasibility_class = "D_metadata_only"
    else:
        feasibility_class = "E_not_enough_public_data"

    row["feasibility_class"] = feasibility_class
    row["query_status"] = query_status
    row["error_message"] = "; ".join(
        f"{failure['query_type']}: {failure['error_message']}" for failure in failures
    )


def _empty_row(basin_id: str, attrs: dict[str, Any]) -> dict[str, Any]:
    return {
        "basin_id": basin_id,
        "usgs_site_id": basin_id,
        "huc_02": attrs.get("huc_02", ""),
        "gauge_lat": attrs.get("gauge_lat", ""),
        "gauge_lon": attrs.get("gauge_lon", ""),
        "has_rating_any": False,
        "has_rating_base": False,
        "has_rating_exsa": False,
        "has_rating_corr": False,
        "n_rating_items": 0,
        "has_discharge_00060_metadata": False,
        "discharge_period_begin": "",
        "discharge_period_end": "",
        "has_stage_00065_metadata": False,
        "stage_period_begin": "",
        "stage_period_end": "",
        "has_field_measurements": False,
        "n_field_measurements_total": 0,
        "n_field_measurements_with_discharge": 0,
        "n_field_measurements_with_gage_height": 0,
        "field_measurement_begin_date": "",
        "field_measurement_end_date": "",
        "current_rating_diagnostic_candidate": False,
        "field_measurement_uncertainty_candidate": False,
        "high_flow_uncertainty_candidate": False,
        "historical_reconstruction_candidate": False,
        "feasibility_class": "E_not_enough_public_data",
        "rating_query_status": STATUS_MISSING,
        "timeseries_metadata_query_status": STATUS_MISSING,
        "field_measurement_query_status": STATUS_MISSING,
        "query_status": STATUS_MISSING,
        "error_message": "",
    }


def _audit_site(
    client: CachedHttpClient,
    basin_id: str,
    attrs: dict[str, Any],
    download_dir: Path,
    download_rating_files: bool,
    sleep_seconds: float,
    endpoints_to_query: set[str],
    existing_row: dict[str, Any] | None = None,
    existing_failures: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    row = _empty_row(basin_id, attrs)
    if existing_row is not None:
        row.update(_coerce_existing_row_statuses(existing_row, existing_failures or []))
        for key, value in _empty_row(basin_id, attrs).items():
            row.setdefault(key, value)
    failures: list[dict[str, Any]] = [
        failure
        for failure in (existing_failures or [])
        if _endpoint_type_for_query(str(failure.get("query_type", ""))) not in endpoints_to_query
    ]
    manifest_rows: list[dict[str, Any]] = []

    if "rating" in endpoints_to_query:
        rating_data, rating_manifest, rating_failures, _ = _query_rating_availability(
            client, basin_id, download_dir, download_rating_files
        )
        row.update(rating_data)
        manifest_rows.extend(rating_manifest)
        failures.extend(rating_failures)
        _sleep(sleep_seconds)

    if "timeseries_metadata" in endpoints_to_query:
        discharge_data, discharge_failures, discharge_success = _query_parameter_metadata(
            client, basin_id, "00060", "discharge"
        )
        row.update(discharge_data)
        failures.extend(discharge_failures)
        _sleep(sleep_seconds)

        stage_data, stage_failures, stage_success = _query_parameter_metadata(
            client, basin_id, "00065", "stage"
        )
        row.update(stage_data)
        failures.extend(stage_failures)
        row["timeseries_metadata_query_status"] = _endpoint_status_from_failures(
            discharge_failures + stage_failures, discharge_success or stage_success
        )
        _sleep(sleep_seconds)

    if "field_measurement" in endpoints_to_query:
        measurement_data, measurement_failures, _ = _query_field_measurements(client, basin_id)
        row.update(measurement_data)
        failures.extend(measurement_failures)

    _classify(row, failures)
    return row, manifest_rows, failures


def _sleep(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            serializable = {
                column: _bool_text(value) if isinstance(value, bool) else value
                for column, value in row.items()
            }
            writer.writerow(serializable)


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "usgs_site_id",
        "file_type",
        "url",
        "status_code",
        "has_rating",
        "n_rating_items",
        "saved_path",
        "downloaded_rating_file",
        "from_cache",
        "error_message",
        "retry_count",
    ]
    _write_csv(path, rows, columns)


def _write_failed_queries(path: Path, rows: list[dict[str, str]]) -> None:
    columns = [
        "basin_id",
        "usgs_site_id",
        "query_type",
        "url",
        "status_code",
        "error_message",
        "retry_count",
    ]
    _write_csv(path, rows, columns)


def _build_failed_endpoint_rows(
    rows: list[dict[str, Any]], failed_queries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    failures_by_site = _group_failures_by_site(failed_queries)
    endpoint_rows: list[dict[str, Any]] = []
    for row in rows:
        site_id = _normalize_site_id(row.get("usgs_site_id", "") or row.get("basin_id", ""))
        site_failures = failures_by_site.get(site_id, [])
        for endpoint in ENDPOINT_TYPES:
            status = row.get(_endpoint_status_field(endpoint), STATUS_MISSING)
            if status == STATUS_OK:
                continue
            endpoint_failures = [
                failure
                for failure in site_failures
                if _endpoint_type_for_query(str(failure.get("query_type", ""))) == endpoint
            ]
            endpoint_rows.append(
                {
                    "site_id": site_id,
                    "endpoint_type": endpoint,
                    "status": status,
                    "error_message": "; ".join(
                        str(failure.get("error_message", "")) for failure in endpoint_failures
                    )
                    or str(row.get("error_message", "")),
                    "retry_count": max(
                        [_failure_retry_count(failure) for failure in endpoint_failures] or [0]
                    ),
                }
            )
    return endpoint_rows


def _write_failed_endpoint_queries(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = ["site_id", "endpoint_type", "status", "error_message", "retry_count"]
    _write_csv(path, rows, columns)


def _write_field_measurement_batch_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "batch_id",
        "n_sites",
        "endpoint_url_or_query_summary",
        "status",
        "n_features",
        "timestamp_utc",
        "error_message",
    ]
    _write_csv(path, rows, columns)


def _to_bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def _summarize(
    rows: list[dict[str, Any]],
    failed_queries: list[dict[str, Any]],
    failed_endpoint_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {
            "n_sites": 0,
            "failed_query_count": len(failed_queries),
            "failed_endpoint_count": len(failed_endpoint_rows),
        }

    bool_columns = [
        "has_rating_any",
        "has_rating_base",
        "has_rating_exsa",
        "has_rating_corr",
        "has_discharge_00060_metadata",
        "has_stage_00065_metadata",
        "has_field_measurements",
        "current_rating_diagnostic_candidate",
        "field_measurement_uncertainty_candidate",
        "high_flow_uncertainty_candidate",
        "historical_reconstruction_candidate",
    ]
    for column in bool_columns:
        frame[column] = _to_bool_series(frame[column])

    query_status_counts = frame["query_status"].value_counts().sort_index().to_dict()
    feasibility_counts = frame["feasibility_class"].value_counts().sort_index().to_dict()
    endpoint_status_counts = {
        endpoint: frame[_endpoint_status_field(endpoint)].value_counts().sort_index().to_dict()
        for endpoint in ENDPOINT_TYPES
        if _endpoint_status_field(endpoint) in frame.columns
    }
    failed_by_type = (
        pd.DataFrame(failed_queries)["query_type"].value_counts().sort_index().to_dict()
        if failed_queries
        else {}
    )
    failed_endpoints_by_type = (
        pd.DataFrame(failed_endpoint_rows)["endpoint_type"].value_counts().sort_index().to_dict()
        if failed_endpoint_rows
        else {}
    )

    return {
        "n_sites": int(len(frame)),
        "n_rating_any": int(frame["has_rating_any"].sum()),
        "n_rating_base": int(frame["has_rating_base"].sum()),
        "n_rating_exsa": int(frame["has_rating_exsa"].sum()),
        "n_rating_corr": int(frame["has_rating_corr"].sum()),
        "n_discharge_metadata": int(frame["has_discharge_00060_metadata"].sum()),
        "n_stage_metadata": int(frame["has_stage_00065_metadata"].sum()),
        "n_field_measurements_any": int(frame["has_field_measurements"].sum()),
        "n_current_rating_diagnostic_candidates": int(
            frame["current_rating_diagnostic_candidate"].sum()
        ),
        "n_field_measurement_uncertainty_candidates": int(
            frame["field_measurement_uncertainty_candidate"].sum()
        ),
        "n_high_flow_uncertainty_candidates": int(frame["high_flow_uncertainty_candidate"].sum()),
        "n_historical_reconstruction_candidates": int(
            frame["historical_reconstruction_candidate"].sum()
        ),
        "query_status_counts": query_status_counts,
        "feasibility_class_counts": feasibility_counts,
        "endpoint_status_counts": endpoint_status_counts,
        "failed_query_count": int(len(failed_queries)),
        "failed_endpoint_count": int(len(failed_endpoint_rows)),
        "failed_query_counts_by_type": failed_by_type,
        "failed_endpoint_counts_by_type": failed_endpoints_by_type,
        "rating_api_queries_succeeded": not any(
            row["endpoint_type"] == "rating" for row in failed_endpoint_rows
        ),
        "field_measurement_queries_succeeded": not any(
            row["endpoint_type"] == "field_measurement" for row in failed_endpoint_rows
        ),
        "metadata_queries_succeeded": not any(
            row["endpoint_type"] == "timeseries_metadata" for row in failed_endpoint_rows
        ),
    }


def _write_summary_markdown(path: Path, summary: dict[str, Any], args: argparse.Namespace) -> None:
    lines = [
        "# CAMELS-US / USGS rating-curve availability audit",
        "",
        f"- Generated UTC: {datetime.now(timezone.utc).isoformat()}",
        f"- Basin list: `{args.basin_list}`",
        f"- CAMELS attributes: `{args.camels_attrs}`",
        f"- Output directory: `{args.output_dir}`",
        f"- Cache directory: `{args.cache_dir}`",
        f"- Mode: {'full' if args.full else f'pilot_count={args.pilot_count}'}",
        f"- Download rating files: {_bool_text(args.download_rating_files)}",
        f"- Retry failed only: {_bool_text(args.retry_failed_only)}",
        f"- Force field measurements: {_bool_text(args.force_field_measurements)}",
        f"- Max retries per endpoint request: {args.max_retries}",
        f"- Field-measurement batch size: {args.field_measurement_batch_size}",
        f"- API key env var: `{args.api_key_env}`",
        f"- API key present: {_bool_text(bool(getattr(args, 'api_key_present', False)))}",
        "",
        "## Counts",
        "",
        f"- Sites audited: {summary.get('n_sites', 0)}",
        f"- Any public rating table: {summary.get('n_rating_any', 0)}",
        f"- Base rating table: {summary.get('n_rating_base', 0)}",
        f"- Exsa rating table: {summary.get('n_rating_exsa', 0)}",
        f"- Corr rating table: {summary.get('n_rating_corr', 0)}",
        f"- Discharge 00060 metadata: {summary.get('n_discharge_metadata', 0)}",
        f"- Stage/gage-height 00065 metadata: {summary.get('n_stage_metadata', 0)}",
        f"- Field measurements available: {summary.get('n_field_measurements_any', 0)}",
        f"- Current-rating diagnostic candidates: {summary.get('n_current_rating_diagnostic_candidates', 0)}",
        f"- Field-measurement uncertainty candidates: {summary.get('n_field_measurement_uncertainty_candidates', 0)}",
        f"- High-flow follow-up candidates: {summary.get('n_high_flow_uncertainty_candidates', 0)}",
        f"- Historical reconstruction candidates: {summary.get('n_historical_reconstruction_candidates', 0)}",
        f"- Failed query count: {summary.get('failed_query_count', 0)}",
        f"- Failed endpoint count: {summary.get('failed_endpoint_count', 0)}",
        "",
        "Rating availability counts are computed from rating endpoint fields and are not suppressed by field-measurement failures.",
        "",
        "## Query health",
        "",
        f"- Rating API queries succeeded: {_bool_text(bool(summary.get('rating_api_queries_succeeded')))}",
        f"- Field measurement queries succeeded: {_bool_text(bool(summary.get('field_measurement_queries_succeeded')))}",
        f"- Stage/discharge metadata queries succeeded: {_bool_text(bool(summary.get('metadata_queries_succeeded')))}",
        "",
        "## Endpoint statuses",
        "",
    ]
    for endpoint, counts in summary.get("endpoint_status_counts", {}).items():
        counts_text = ", ".join(f"{status}: {count}" for status, count in counts.items())
        lines.append(f"- {endpoint}: {counts_text}")

    lines.extend(
        [
        "",
        "## Feasibility classes",
        "",
        ]
    )
    for name, count in summary.get("feasibility_class_counts", {}).items():
        lines.append(f"- {name}: {count}")

    lines.extend(
        [
            "",
            "## Scope notes",
            "",
            "- USGS rating tables are rating information, not uncertainty distributions.",
            "- A current/public rating table may not represent the historical rating used for each CAMELS daily discharge value.",
            "- True historical target uncertainty would require stage records, rating versions, shifts, direct measurements, and station-specific metadata.",
            "- Field measurements can support uncertainty fitting for selected basins, but a full CAMELS-wide reconstruction is a separate hydrometric data project.",
            "- This audit only determines feasibility and public-data availability.",
            "- High-flow candidates are screening flags based on measurement counts plus discharge metadata; they still require a later local-flow-percentile check.",
            "",
            "## Full-run command",
            "",
            "```powershell",
            r"R:\Code\Envs\nh_quantum\python.exe experiments\rating_curve_uncertainty\audit_usgs_rating_curve_availability.py --full --resume --retry-failed-only --sleep-seconds 1 --timeout-seconds 120 --max-retries 5",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_summary_json(path: Path, summary: dict[str, Any], args: argparse.Namespace) -> None:
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "args": {
            "basin_list": str(args.basin_list),
            "camels_attrs": str(args.camels_attrs),
            "output_dir": str(args.output_dir),
            "cache_dir": str(args.cache_dir),
            "full": bool(args.full),
            "pilot_count": int(args.pilot_count),
            "download_rating_files": bool(args.download_rating_files),
            "retry_failed_only": bool(args.retry_failed_only),
            "force_field_measurements": bool(args.force_field_measurements),
            "api_key_env": str(args.api_key_env),
            "api_key_present": bool(getattr(args, "api_key_present", False)),
            "rate_limit_min_remaining": int(args.rate_limit_min_remaining),
            "rate_limit_cooldown_seconds": float(args.rate_limit_cooldown_seconds),
            "field_measurement_batch_size": int(args.field_measurement_batch_size),
            "max_retries": int(args.max_retries),
        },
        "summary": summary,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _plot_qc_figures(rows: list[dict[str, Any]], figure_dir: Path) -> list[str]:
    if not rows:
        return []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping QC figures because matplotlib is unavailable: {exc}")
        return []

    figure_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    for column in ("has_rating_any", "has_rating_base", "has_rating_exsa", "has_rating_corr"):
        frame[column] = _to_bool_series(frame[column])
    written: list[str] = []

    rating_counts = {
        "any": int(frame["has_rating_any"].sum()),
        "base": int(frame["has_rating_base"].sum()),
        "exsa": int(frame["has_rating_exsa"].sum()),
        "corr": int(frame["has_rating_corr"].sum()),
    }
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.bar(rating_counts.keys(), rating_counts.values(), color=["#276fbf", "#4b8f29", "#9a5b12", "#8d3d55"])
    ax.set_ylabel("CAMELS basins")
    ax.set_title("USGS rating availability")
    _save_figure(fig, figure_dir / "rating_availability_counts", written)

    measurements = pd.to_numeric(frame["n_field_measurements_total"], errors="coerce").fillna(0)
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.hist(measurements, bins=min(20, max(5, int(len(measurements) ** 0.5))), color="#4b8f29")
    ax.set_xlabel("Field measurement count")
    ax.set_ylabel("CAMELS basins")
    ax.set_title("USGS field measurements")
    _save_figure(fig, figure_dir / "field_measurement_count_histogram", written)

    feasibility = frame["feasibility_class"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(feasibility.index, feasibility.values, color="#276fbf")
    ax.set_ylabel("CAMELS basins")
    ax.set_title("Feasibility classes")
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    fig.tight_layout()
    _save_figure(fig, figure_dir / "feasibility_class_counts", written)

    lon = pd.to_numeric(frame["gauge_lon"], errors="coerce")
    lat = pd.to_numeric(frame["gauge_lat"], errors="coerce")
    valid = lon.notna() & lat.notna()
    if valid.any():
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        colors = frame.loc[valid, "has_rating_any"].map({True: "#276fbf", False: "#9a5b12"})
        ax.scatter(lon[valid], lat[valid], c=colors, s=28, alpha=0.8, edgecolors="none")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("Rating availability by gauge location")
        _save_figure(fig, figure_dir / "map_rating_availability", written)

    return written


def _save_figure(fig: Any, stem: Path, written: list[str]) -> None:
    for suffix in (".png", ".pdf"):
        path = stem.with_suffix(suffix)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        written.append(str(path))
    fig.clf()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit public USGS rating-curve and measurement availability for CAMELS-US basins."
    )
    parser.add_argument("--basin-list", type=Path, default=DEFAULT_BASIN_LIST)
    parser.add_argument("--camels-attrs", type=Path, default=DEFAULT_CAMELS_ATTRS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--pilot-count", type=int, default=10)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed-only", action="store_true")
    parser.add_argument("--force-field-measurements", action="store_true")
    parser.add_argument("--api-key-env", default="USGS_API_KEY")
    parser.add_argument("--rate-limit-min-remaining", type=int, default=25)
    parser.add_argument("--rate-limit-cooldown-seconds", type=float, default=300)
    parser.add_argument("--field-measurement-batch-size", type=int, default=50)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--sleep-seconds", type=float, default=0.2)
    parser.add_argument("--timeout-seconds", type=float, default=30)
    parser.add_argument("--max-sites", type=int, default=None)
    parser.add_argument("--site-id", action="append", default=[])
    rating_group = parser.add_mutually_exclusive_group()
    rating_group.add_argument("--download-rating-files", action="store_true", dest="download_rating_files")
    rating_group.add_argument(
        "--no-download-rating-files", action="store_false", dest="download_rating_files"
    )
    parser.set_defaults(download_rating_files=False)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    api_key = os.environ.get(args.api_key_env, "").strip()
    args.api_key_present = bool(api_key)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    basin_ids = [_normalize_site_id(site_id) for site_id in args.site_id] if args.site_id else _read_basin_list(args.basin_list)
    basin_ids = [site_id for site_id in basin_ids if site_id]
    if not args.full and not args.site_id:
        basin_ids = basin_ids[: args.pilot_count]
    if args.max_sites is not None:
        basin_ids = basin_ids[: args.max_sites]

    attr_frame = _read_camels_attrs(args.camels_attrs)
    attr_lookup = {row["gauge_id"]: row for row in attr_frame.to_dict(orient="records")}

    csv_path = args.output_dir / "camels_rating_curve_availability.csv"
    summary_md_path = args.output_dir / "camels_rating_curve_availability_summary.md"
    summary_json_path = args.output_dir / "camels_rating_curve_availability_summary.json"
    failed_queries_path = args.output_dir / "failed_queries.csv"
    failed_endpoint_queries_path = args.output_dir / "failed_endpoint_queries.csv"
    field_batch_manifest_path = args.output_dir / "field_measurement_batch_manifest.csv"
    manifest_path = args.cache_dir / "download_manifest.csv"

    previous_failed_queries = _read_csv_records(failed_queries_path) if args.resume else []
    previous_failed_endpoint_rows = (
        _read_csv_records(failed_endpoint_queries_path) if args.resume else []
    )
    previous_failures_by_site = _group_failures_by_site(previous_failed_queries)
    existing_rows = _read_existing_rows(csv_path) if args.resume else {}
    field_status_counts_before = _status_counts(
        existing_rows, "field_measurement_query_status"
    )
    client = CachedHttpClient(
        args.cache_dir / "raw_api_cache",
        args.timeout_seconds,
        args.resume,
        args.max_retries,
        max(args.sleep_seconds, 0.5),
        api_key=api_key,
        rate_limit_min_remaining=args.rate_limit_min_remaining,
        rate_limit_cooldown_seconds=args.rate_limit_cooldown_seconds,
    )
    download_dir = args.cache_dir / "downloaded_rating_files"

    rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = _read_csv_records(manifest_path) if args.resume else []
    failed_queries: list[dict[str, Any]] = previous_failed_queries.copy()
    processed_site_ids: set[str] = set()
    rows_by_site: dict[str, dict[str, Any]] = {}
    field_retry_candidate_site_ids = list(basin_ids)
    if args.full and args.resume:
        field_retry_candidate_site_ids = list(
            dict.fromkeys(
                list(basin_ids)
                + list(existing_rows.keys())
                + [
                    _normalize_site_id(row.get("site_id", ""))
                    for row in previous_failed_endpoint_rows
                    if str(row.get("endpoint_type", "")) == "field_measurement"
                ]
            )
        )
    field_measurement_sites_to_retry = _collect_field_measurement_sites_to_retry(
        existing_rows,
        previous_failed_endpoint_rows,
        field_retry_candidate_site_ids,
        args.force_field_measurements,
    )

    for index, basin_id in enumerate(basin_ids, start=1):
        processed_site_ids.add(basin_id)
        existing_row = existing_rows.get(basin_id)
        site_failures = previous_failures_by_site.get(basin_id, [])
        endpoints_to_query = _endpoints_to_query(
            existing_row, site_failures, resume=args.resume
        )
        if existing_row is not None and not endpoints_to_query:
            row = _coerce_existing_row_statuses(existing_row, site_failures)
            _classify(row, site_failures)
            rows.append(row)
            rows_by_site[basin_id] = row
            print(f"[{index}/{len(basin_ids)}] {basin_id}: reused existing row")
            continue

        site_endpoints_to_query = set(endpoints_to_query)
        if "field_measurement" in site_endpoints_to_query:
            site_endpoints_to_query.remove("field_measurement")
        if existing_row is not None and not site_endpoints_to_query:
            row = _coerce_existing_row_statuses(existing_row, site_failures)
            _classify(row, site_failures)
            rows.append(row)
            rows_by_site[basin_id] = row
            print(
                f"[{index}/{len(basin_ids)}] {basin_id}: queued field-measurement batch retry"
            )
            continue

        manifest_rows = [
            row
            for row in manifest_rows
            if row.get("usgs_site_id") != basin_id or "rating" not in site_endpoints_to_query
        ]
        failed_queries = [
            row
            for row in failed_queries
            if not (
                (
                    _normalize_site_id(row.get("usgs_site_id", "") or row.get("basin_id", ""))
                    == basin_id
                )
                and _endpoint_type_for_query(str(row.get("query_type", ""))) in endpoints_to_query
            )
        ]
        attrs = attr_lookup.get(basin_id, {})
        row, site_manifest, site_failures = _audit_site(
            client=client,
            basin_id=basin_id,
            attrs=attrs,
            download_dir=download_dir,
            download_rating_files=args.download_rating_files,
            sleep_seconds=args.sleep_seconds,
            endpoints_to_query=site_endpoints_to_query,
            existing_row=existing_row,
            existing_failures=previous_failures_by_site.get(basin_id, []),
        )
        rows.append(row)
        rows_by_site[basin_id] = row
        manifest_rows.extend(site_manifest)
        for failure in site_failures:
            if _endpoint_type_for_query(str(failure.get("query_type", ""))) not in endpoints_to_query:
                continue
            failed_queries.append(
                {
                    "basin_id": basin_id,
                    "usgs_site_id": basin_id,
                    **failure,
                }
            )
        print(
            f"[{index}/{len(basin_ids)}] {basin_id}: "
            f"class={row['feasibility_class']} rating={_bool_text(_value_to_bool(row['has_rating_any']))} "
            f"measurements={row['n_field_measurements_total']} status={row['query_status']} "
            f"retried={','.join(sorted(endpoints_to_query))}"
        )
        _sleep(args.sleep_seconds)

    if args.resume:
        for site_id, existing_row in existing_rows.items():
            if site_id in processed_site_ids:
                continue
            site_failures = previous_failures_by_site.get(site_id, [])
            row = _coerce_existing_row_statuses(existing_row, site_failures)
            _classify(row, site_failures)
            rows.append(row)
            rows_by_site[site_id] = row

    field_batch_manifest_rows: list[dict[str, Any]] = []
    if not field_measurement_sites_to_retry:
        print("No field-measurement endpoints need retry.")

    if field_measurement_sites_to_retry:
        print(
            "Running batched field-measurement retry for "
            f"{len(field_measurement_sites_to_retry)} sites with batch size "
            f"{args.field_measurement_batch_size}"
        )
        retry_site_set = set(field_measurement_sites_to_retry)
        failed_queries = [
            row
            for row in failed_queries
            if not (
                _normalize_site_id(row.get("usgs_site_id", "") or row.get("basin_id", ""))
                in retry_site_set
                and _endpoint_type_for_query(str(row.get("query_type", ""))) == "field_measurement"
            )
        ]
        print(
            "Retrying field measurements in batches for "
            f"{len(field_measurement_sites_to_retry)} sites"
        )
        field_data_by_site, field_failures, field_batch_manifest_rows = (
            _query_field_measurement_batches(
                client=client,
                site_ids=field_measurement_sites_to_retry,
                batch_size=args.field_measurement_batch_size,
                sleep_seconds=args.sleep_seconds,
            )
        )
        for site_id in field_measurement_sites_to_retry:
            row = rows_by_site.get(site_id)
            if row is None:
                attrs = attr_lookup.get(site_id, {})
                row = _empty_row(site_id, attrs)
                rows_by_site[site_id] = row
            field_data = field_data_by_site.get(site_id)
            if field_data:
                status = field_data.get("field_measurement_query_status", STATUS_MISSING)
                if status == STATUS_OK:
                    row.update(field_data)
                else:
                    row["field_measurement_query_status"] = status
            site_failures = [
                failure
                for failure in failed_queries
                if _normalize_site_id(failure.get("usgs_site_id", "") or failure.get("basin_id", ""))
                == site_id
            ]
            _classify(row, site_failures)

        for failure in field_failures:
            site_id = _normalize_site_id(failure.get("site_id", ""))
            if not site_id:
                continue
            failed_queries.append(
                {
                    "basin_id": site_id,
                    "usgs_site_id": site_id,
                    "query_type": failure.get("query_type", ""),
                    "url": failure.get("url", ""),
                    "status_code": failure.get("status_code", ""),
                    "error_message": failure.get("error_message", ""),
                    "retry_count": failure.get("retry_count", 0),
                }
            )
        rows = list(rows_by_site.values())

    final_failures_by_site = _group_failures_by_site(failed_queries)
    for row in rows:
        site_id = _normalize_site_id(row.get("usgs_site_id", "") or row.get("basin_id", ""))
        _classify(row, final_failures_by_site.get(site_id, []))
    field_status_counts_after = _status_counts(rows, "field_measurement_query_status")
    batch_status_counts = _status_counts(field_batch_manifest_rows, "status")
    successful_batches = batch_status_counts.get(STATUS_OK, 0)
    failed_batches = sum(
        count for status, count in batch_status_counts.items() if status != STATUS_OK
    )

    _write_csv(csv_path, rows, OUTPUT_COLUMNS)
    _write_manifest(manifest_path, manifest_rows)
    _write_failed_queries(failed_queries_path, failed_queries)
    failed_endpoint_rows = _build_failed_endpoint_rows(rows, failed_queries)
    _write_failed_endpoint_queries(failed_endpoint_queries_path, failed_endpoint_rows)
    _write_field_measurement_batch_manifest(field_batch_manifest_path, field_batch_manifest_rows)

    summary = _summarize(rows, failed_queries, failed_endpoint_rows)
    _write_summary_json(summary_json_path, summary, args)
    _write_summary_markdown(summary_md_path, summary, args)
    figure_paths = _plot_qc_figures(rows, DEFAULT_FIGURE_DIR)

    print("")
    print(f"Wrote CSV: {csv_path}")
    print(f"Wrote summary: {summary_md_path}")
    print(f"Wrote failed queries: {failed_queries_path}")
    print(f"Wrote failed endpoint queries: {failed_endpoint_queries_path}")
    print(f"Wrote field measurement batch manifest: {field_batch_manifest_path}")
    print(f"Wrote manifest: {manifest_path}")
    if figure_paths:
        print(f"Wrote {len(figure_paths)} QC figure files under {DEFAULT_FIGURE_DIR}")
    print("")
    print("Field-measurement retry validation:")
    print(f"- selected_sites: {len(field_measurement_sites_to_retry)}")
    print(f"- batches_attempted: {len(field_batch_manifest_rows)}")
    print(f"- successful_batches: {successful_batches}")
    print(f"- failed_batches: {failed_batches}")
    print(f"- status_counts_before: {json.dumps(field_status_counts_before, sort_keys=True)}")
    print(f"- status_counts_after: {json.dumps(field_status_counts_after, sort_keys=True)}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
