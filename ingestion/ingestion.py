import difflib
import re
from logging import Logger
from typing import Optional

import numpy as np
import pandas as pd


def load_csv(
        path: Optional[str] = None,
        index_col: Optional[int] = None
) -> pd.DataFrame:
    if path is None:
        raise ValueError("Must provide path to csv.")
    df = pd.read_csv(
        filepath_or_buffer=path,
        index_col=index_col
    )
    df.reset_index(drop=True, inplace=True)
    return df


# Known junk prefixes/suffixes seen in messy categorical exports.
# Extend this list once --inspect-only shows you the real patterns.
CLEAN_PREFIXES = ["z_", "x_", "tmp_", "unk_", "_", "raw_"]
CLEAN_SUFFIXES = ["_z", "_x", "_tmp", "_unk", "_raw"]

# Regex-based cleanup rules applied to every categorical cell, in order.
# Each tuple is (pattern, replacement).
CLEAN_PATTERNS = [
    (r"\s+", " "),  # collapse repeated whitespace
    (r"^['\"]|['\"]$", ""),  # strip stray leading/trailing quotes
]

# Values that should be treated as missing, whatever their raw form.
NA_VALUES = ["", "na", "n/a", "nan", "none", "null", "?", "-", "unknown"]

FUZZY_MATCH_THRESHOLD = 0.82  # similarity ratio to auto-merge near-duplicates


def normalize_token(value: str) -> str | np.nan:
    """
        Lowercase, strip whitespace/quotes, and remove known junk affixes.
    """
    if pd.isna(value):
        return value
    v = str(value).strip()
    for pat, repl in CLEAN_PATTERNS:
        v = re.sub(pat, repl, v)
    v = v.strip()
    low = v.lower()
    for pre in CLEAN_PREFIXES:
        if low.startswith(pre):
            v = v[len(pre):]
            low = v.lower()
    for suf in CLEAN_SUFFIXES:
        if low.endswith(suf):
            v = v[: -len(suf)]
            low = v.lower()
    v = v.strip().strip("_").strip()
    return v if v != "" else np.nan


def fuzzy_merge_categories(
        series: pd.Series,
        threshold: float = FUZZY_MATCH_THRESHOLD,
        log: Optional[Logger] = None
) -> pd.Series:
    """
    Collapse near-duplicate category labels (after normalize_token) that are
    almost identical strings, e.g. "F" and "Fem" would NOT merge (too
    different), but "F" and "f" or "MALE" and "Male" already get merged by
    lowercasing in normalize_token. This step catches leftover near-dupes
    such as OCR/typo noise ("Fale" vs "Male") using a conservative ratio.
    Mappings are logged so nothing merges silently.
    """
    uniques = [u for u in series.dropna().unique()]
    if len(uniques) < 2:
        return series

    uniques_sorted = sorted(uniques, key=lambda x: -series.value_counts().get(x, 0))
    canonical = []
    mapping = {}
    for val in uniques_sorted:
        match = difflib.get_close_matches(val, canonical, n=1, cutoff=threshold)
        if match:
            mapping[val] = match[0]
        else:
            canonical.append(val)
            mapping[val] = val

    changed = {k: v for k, v in mapping.items() if k != v}
    if changed and log:
        log.info("  Fuzzy-merged categories: %s", changed)
    return series.map(lambda x: mapping.get(x, x) if pd.notna(x) else x)


def clean_categorical_columns(
        df: pd.DataFrame,
        cat_cols: list[str],
        log: Optional[Logger] = None
) -> pd.DataFrame:
    df = df.copy()
    for col in cat_cols:
        before_unique = df[col].astype(str).nunique()
        df[col] = df[col].apply(
            lambda v: np.nan if str(v).strip().lower() in NA_VALUES else v
        )
        df[col] = df[col].apply(normalize_token)
        df[col] = fuzzy_merge_categories(df[col])
        after_unique = df[col].nunique()
        if before_unique != after_unique and log is not None:
            log.info(
                "Cleaned column '%s': %d raw categories -> %d cleaned categories",
                col, before_unique, after_unique,
            )
    return df


def inspect_data(
        df: pd.DataFrame,
        name: str = "Dataset",
        log: Optional[Logger] = None
):
    """
    This function is for a first dataset analysis.
    It returns a list of all the columns with a `nan` value.

    :param df: dataframe to analyse
    :param name: name to show in the logger
    :param log: logger
    :return: list of columns with a `nan` value
    """
    if log:
        log.info("=== Inspecting %s ===", name)
    columns = list(df.columns)
    columns.sort()

    column_type = {}
    for col in columns:
        n_unique = df[col].nunique(dropna=False)
        dtype = df[col].dtype
        if log:
            if str(dtype) == "str":
                log.info("  [%s] dtype=%s n_unique=%d", col, dtype, n_unique)
            else:
                max = df[col].max()
                min = df[col].min()
                log.info("  [%s] dtype=%s n_unique=%d max=%d min=%d", col, dtype, n_unique, max, min)
        key = str(dtype).lower()
        if key not in column_type:
            column_type[key] = [col]
        else:
            column_type[key].append(col)

    if log:
        log.info("Division of the columns by type: %s", {key: len(value) for key, value in column_type.items()})
    n_missing = df.isna().sum()
    missing_cols = n_missing[n_missing > 0]
    if len(missing_cols) and log:
        log.info(
            "  Missing values:\n%s",
            missing_cols.to_string()
        )
