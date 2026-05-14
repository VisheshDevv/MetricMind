"""
Data Loader Module
Loads KPI CSVs from a folder, user uploads, or a ZIP of CSVs.
"""

import io
import logging
import os
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# Internal keys used across the app (matches kpi_calculator / dashboard)
CSV_FILES: Dict[str, str] = {
    "cash_balance": "cash_balance.csv",
    "customer_churn": "customer_churn.csv",
    "revenue": "revenue.csv",
    "employee_attrition": "employee_attrition.csv",
    "customer_sentiment": "customer_sentiment.csv",
}

# Required columns after normalization (lowercase, stripped)
REQUIRED_COLUMNS: Dict[str, List[str]] = {
    "cash_balance": ["date", "cash_balance"],
    "customer_churn": ["date", "total_customers", "churned_customers"],
    "revenue": ["date", "revenue"],
    "employee_attrition": ["date", "total_employees", "employees_left"],
    "customer_sentiment": ["date", "sentiment_score"],
}

FILENAME_TO_KEY = {name.lower(): key for key, name in CSV_FILES.items()}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    return out


def _prepare_kpi_dataframe(df: pd.DataFrame, kpi_key: str) -> pd.DataFrame:
    """Validate columns, parse dates, sort. Raises ValueError on invalid data."""
    df = _normalize_columns(df)
    required = REQUIRED_COLUMNS[kpi_key]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing column(s) for {CSV_FILES[kpi_key]}: {missing}. "
            f"Expected: {required}"
        )
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        bad_dates = df["date"].isna().sum()
        if bad_dates:
            raise ValueError(f"{bad_dates} row(s) have invalid dates in 'date' column.")
        df = df.sort_values("date").reset_index(drop=True)
    return df


def _read_csv_from_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))


def load_single_csv_from_path(filepath: str, kpi_key: str) -> pd.DataFrame:
    """Load one CSV from disk and validate for a KPI type."""
    df = pd.read_csv(filepath)
    return _prepare_kpi_dataframe(df, kpi_key)


def load_kpi_data_from_folder(data_folder: str) -> Tuple[Dict[str, Optional[pd.DataFrame]], List[str]]:
    """
    Load all KPI CSVs from a folder. Missing files yield None for that key.
    """
    kpi_data: Dict[str, Optional[pd.DataFrame]] = {k: None for k in CSV_FILES}
    errors: List[str] = []

    if not os.path.isdir(data_folder):
        errors.append(f"Folder not found: {data_folder}")
        return kpi_data, errors

    for key, filename in CSV_FILES.items():
        filepath = os.path.join(data_folder, filename)
        if not os.path.isfile(filepath):
            errors.append(f"Missing file: {filepath}")
            continue
        try:
            df = pd.read_csv(filepath)
            kpi_data[key] = _prepare_kpi_dataframe(df, key)
        except Exception as e:
            errors.append(f"{filename}: {e}")
            kpi_data[key] = None

    return kpi_data, errors


def _dataframe_from_upload(file_obj: Any) -> pd.DataFrame:
    """Streamlit UploadedFile or file-like with read()."""
    if hasattr(file_obj, "getvalue"):
        return _read_csv_from_bytes(file_obj.getvalue())
    raw = file_obj.read()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return _read_csv_from_bytes(raw)


def map_filename_to_kpi_key(filename: str) -> Optional[str]:
    """Match uploaded name to KPI key (case-insensitive)."""
    base = os.path.basename(filename).strip().lower()
    return FILENAME_TO_KEY.get(base)


def load_kpi_data_from_zip_bytes(
    zip_bytes: bytes,
) -> Tuple[Dict[str, Optional[pd.DataFrame]], List[str]]:
    """Load KPI CSVs from a ZIP archive (filenames must match project names)."""
    kpi_data: Dict[str, Optional[pd.DataFrame]] = {k: None for k in CSV_FILES}
    errors: List[str] = []

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile:
        errors.append("Invalid ZIP file.")
        return kpi_data, errors

    names_lower = {os.path.basename(n).lower(): n for n in zf.namelist() if not n.endswith("/")}

    for key, expected_name in CSV_FILES.items():
        arcname = names_lower.get(expected_name.lower())
        if not arcname:
            errors.append(f"ZIP missing: {expected_name}")
            continue
        try:
            with zf.open(arcname) as f:
                raw = f.read()
            df = _read_csv_from_bytes(raw)
            kpi_data[key] = _prepare_kpi_dataframe(df, key)
        except Exception as e:
            errors.append(f"{expected_name} in ZIP: {e}")
            kpi_data[key] = None

    zf.close()
    return kpi_data, errors


def categorize_uploads(
    uploaded_files: Optional[List[Any]],
) -> Tuple[List[Tuple[str, Any]], List[Any]]:
    """
    Split uploads into auto-matched (kpi_key, file) and files that need manual KPI assignment.
    """
    auto: List[Tuple[str, Any]] = []
    manual: List[Any] = []
    if not uploaded_files:
        return auto, manual
    for uf in uploaded_files:
        name = getattr(uf, "name", "upload.csv")
        key = map_filename_to_kpi_key(name)
        if key is not None:
            auto.append((key, uf))
        else:
            manual.append(uf)
    return auto, manual


def load_kpi_data_from_assigned_pairs(
    pairs: List[Tuple[str, Any]],
) -> Tuple[Dict[str, Optional[pd.DataFrame]], List[str]]:
    """
    Load KPIs from explicit (kpi_key, uploaded_file) pairs. Later pairs override earlier for same key.
    """
    kpi_data: Dict[str, Optional[pd.DataFrame]] = {k: None for k in CSV_FILES}
    errors: List[str] = []

    for key, uf in pairs:
        name = getattr(uf, "name", "upload.csv")
        if key not in CSV_FILES:
            errors.append(f"Invalid KPI key for '{name}': {key}")
            continue
        try:
            df = _dataframe_from_upload(uf)
            kpi_data[key] = _prepare_kpi_dataframe(df, key)
        except Exception as e:
            errors.append(f"{name}: {e}")
            kpi_data[key] = None

    return kpi_data, errors


def load_kpi_data_from_uploads(
    uploaded_files: Optional[List[Any]],
    manual_map: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Optional[pd.DataFrame]], List[str]]:
    """
    Load KPIs from Streamlit-uploaded CSV files.

    - Filenames matching project CSV names are auto-assigned.
    - manual_map: optional {uploaded_filename: kpi_key} for files that did not match by name.
    """
    kpi_data: Dict[str, Optional[pd.DataFrame]] = {k: None for k in CSV_FILES}
    errors: List[str] = []

    if not uploaded_files:
        return kpi_data, errors

    manual_map = manual_map or {}

    for uf in uploaded_files:
        name = getattr(uf, "name", "upload.csv")
        key = map_filename_to_kpi_key(name)
        if key is None:
            key = manual_map.get(name)
        if key is None:
            errors.append(
                f"Could not map file '{name}' to a KPI. "
                f"Rename it to one of: {', '.join(CSV_FILES.values())} or assign below."
            )
            continue
        if key not in CSV_FILES:
            errors.append(f"Invalid KPI key for '{name}': {key}")
            continue
        try:
            df = _dataframe_from_upload(uf)
            kpi_data[key] = _prepare_kpi_dataframe(df, key)
        except Exception as e:
            errors.append(f"{name}: {e}")
            kpi_data[key] = None

    return kpi_data, errors


def merge_kpi_data(
    base: Dict[str, Optional[pd.DataFrame]],
    override: Dict[str, Optional[pd.DataFrame]],
) -> Dict[str, Optional[pd.DataFrame]]:
    """Override non-None entries from `override` into `base`."""
    out = dict(base)
    for k, v in override.items():
        if k in out and v is not None and not v.empty:
            out[k] = v
    return out


def load_kpi_data(
    data_folder: str = "data",
    upload_pairs: Optional[List[Tuple[str, Any]]] = None,
    uploaded_zip: Optional[Any] = None,
    use_folder: bool = True,
) -> Tuple[Dict[str, Optional[pd.DataFrame]], List[str]]:
    """
    Unified loader: optional folder baseline, then ZIP contents, then CSV upload pairs.

    Later steps override the same KPI keys (CSV uploads win last).
    """
    errors: List[str] = []

    if use_folder and data_folder and os.path.isdir(data_folder):
        kpi_data, ferr = load_kpi_data_from_folder(data_folder)
        errors.extend(ferr)
    else:
        kpi_data = {k: None for k in CSV_FILES}
        if use_folder and data_folder and not os.path.isdir(data_folder):
            errors.append(f"Folder not found (skipped): {data_folder}")

    if uploaded_zip is not None:
        zbytes = uploaded_zip.getvalue() if hasattr(uploaded_zip, "getvalue") else uploaded_zip.read()
        zip_data, zerr = load_kpi_data_from_zip_bytes(zbytes)
        errors.extend(zerr)
        kpi_data = merge_kpi_data(kpi_data, zip_data)

    if upload_pairs:
        up_data, uperr = load_kpi_data_from_assigned_pairs(upload_pairs)
        errors.extend(uperr)
        kpi_data = merge_kpi_data(kpi_data, up_data)

    return kpi_data, errors


def any_kpi_loaded(kpi_data: Dict[str, Optional[pd.DataFrame]]) -> bool:
    return any(v is not None and not v.empty for v in kpi_data.values())


def get_expected_csv_guide() -> str:
    lines = ["Each CSV must use these exact filenames and columns:\n"]
    for key, fname in CSV_FILES.items():
        cols = ", ".join(REQUIRED_COLUMNS[key])
        lines.append(f"- **{fname}** — columns: `{cols}`")
    return "\n".join(lines)
