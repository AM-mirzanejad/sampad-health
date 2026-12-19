"""Shared utilities for high-dimensional analysis of Sampad Health dataset.

Strictly read-only on data/raw/Data Mental Health.sav.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_SAV = ROOT / "data" / "raw" / "Data Mental Health.sav"
OUT_DIR = ROOT / "data" / "processed" / "hd_analysis"
REPORT_DIR = ROOT / "docs" / "hd_reports"

OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTCOME_COLS = ["x11", "x12", "x13", "x14", "x15"]
EMPTY_COLS = ["x18"]
RAW_GHQ_COLS = [f"v0{i}" for i in range(72, 99)]  # v072..v098 (27 items)
X72_ITEMS = ["v030", "v031", "v032", "v110", "v111", "v112", "v127", "v128", "v129"]
REVERSE_LABEL_TRAP_COLS = ["v092", "v093", "v094", "v095", "v096", "v097", "v098"]


def load_raw() -> tuple[pd.DataFrame, pyreadstat.metadata_container]:
    df, meta = pyreadstat.read_sav(str(RAW_SAV))
    return df, meta


def classify_domain(col: str, idx: int, label: str) -> str:
    """Assign each of the 449 columns to a logical conceptual domain."""
    lbl = (label or "").strip()
    if col == "case":
        return "00_Identifier"
    if col == "filter_$":
        return "99_System_Filter"
    if col == "qv":
        return "09_Qualitative_Flag"
    if col.startswith("dv"):
        if col in {"dv01", "dv02", "dv03", "dv04", "dv23"}:
            return "01_Demo_Schooling"
        if col in {"dv05", "dv06", "dv07", "dv20"}:
            return "01_Demo_Personal"
        return "01_Demo_Family_SES"
    if col.startswith("x") or col.startswith("X"):
        if col in {"x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10"}:
            return "10_Comp_Family"
        if col in {"x11", "x12", "x13", "x14", "x15"}:
            return "11_Comp_MentalHealth_Outcome"
        if col in {"x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23.0", "x23.1", "x23.2", "x24", "x25", "x26", "x47", "x71"}:
            return "12_Comp_School_Peers"
        if col in {"x27", "x28", "x29", "x30"}:
            return "13_Comp_Society_Institutions"
        if col in {"x61", "x61.5", "x62", "x63", "x64", "x65", "x66", "x67", "x68", "x69", "x70", "x45", "x46"}:
            return "15_Comp_Moral_DoubleStandard"
        if col in {"x72", "x72.1"}:
            return "16_Comp_AcademicPressure"
        return "14_Comp_Individual_SocialCapital"

    # Raw items v*
    m = re.match(r"^v(\d+)", col)
    vnum = int(m.group(1)) if m else -1
    if 331 <= vnum <= 354 or "منش معلم" in lbl:
        return "04b_Raw_Teacher_Character"
    if 1 <= vnum <= 71:
        return "02_Raw_Family"
    if 72 <= vnum <= 98:
        return "03_Raw_MentalHealth_GHQ27"
    if 99 <= vnum <= 193:
        return "04_Raw_School_Teachers_Peers"
    if 194 <= vnum <= 231:
        return "05_Raw_Society_Justice_Trust"
    if 232 <= vnum <= 275:
        return "06_Raw_Individual_Values_Identity"
    if 276 <= vnum <= 330:
        return "07_Raw_SocialTrust_Honesty_DoubleStd"
    return "08_Raw_Other"


def infer_true_type(col: str, s: pd.Series, meta: pyreadstat.metadata_container) -> str:
    """Infer true statistical measurement type beyond raw software dtype."""
    if col == "case":
        return "identifier"
    non_null = s.dropna()
    nuniq = int(non_null.nunique())
    if nuniq == 0:
        return "empty_all_missing"
    if nuniq == 1:
        return "constant"
    if nuniq == 2:
        return "binary"
    if col in {"dv02", "dv03", "dv09", "dv13", "dv15", "dv19", "dv20", "dv21", "dv23"}:
        return "nominal_categorical"
    if col in {"dv05", "dv08", "dv11", "dv12", "dv14", "dv17", "dv18"}:
        return "continuous_numeric"
    if col in {"dv06", "dv07", "dv10", "dv16"}:
        return "discrete_ordinal_or_count"
    if col.startswith("x") or col.startswith("X"):
        return "continuous_composite"
    if col.startswith("v"):
        vals = set(non_null.unique())
        if vals.issubset({1.0, 2.0, 3.0, 4.0, 5.0}):
            return "ordinal_likert_4_or_5"
        if nuniq <= 7:
            return "ordinal_discrete"
        return "continuous_or_high_card"
    return "numeric"


def shannon_entropy_bits(s: pd.Series) -> float:
    vc = s.dropna().value_counts(normalize=True)
    if len(vc) <= 1:
        return 0.0
    return float(-(vc * np.log2(vc + 1e-15)).sum())


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment returning q-values aligned to input order."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if valid.sum() == 0:
        return q
    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / (np.arange(1, m + 1))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty_like(pv)
    out[order] = adj
    q[valid] = out
    return q


def cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    ct = pd.crosstab(x, y)
    n = int(ct.to_numpy().sum())
    if ct.shape[0] < 2 or ct.shape[1] < 2 or n == 0:
        return np.nan, np.nan, n
    chi2, p, _, _ = stats.chi2_contingency(ct)
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else np.nan
    return float(v), float(p), n


def save_json(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def cronbach_alpha(data: pd.DataFrame) -> tuple[float, int]:
    clean = data.dropna()
    k = clean.shape[1]
    if k < 2 or len(clean) < 3:
        return float("nan"), len(clean)
    item_vars = clean.var(axis=0, ddof=1).sum()
    total_var = clean.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return float("nan"), len(clean)
    return float((k / (k - 1)) * (1.0 - item_vars / total_var)), len(clean)


def bootstrap_corr_ci(x: np.ndarray, y: np.ndarray, method: str = "spearman", n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = len(xv)
    if n < 10:
        return np.nan, np.nan
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if method == "pearson":
            boots[b] = np.corrcoef(xv[idx], yv[idx])[0, 1]
        else:
            boots[b] = stats.spearmanr(xv[idx], yv[idx]).statistic
    return float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))
