"""Stage 1-3: Complete 449-column variable inventory, taxonomy, and data quality audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import (
    OUT_DIR,
    OUTCOME_COLS,
    RAW_GHQ_COLS,
    X72_ITEMS,
    classify_domain,
    infer_true_type,
    load_raw,
    save_json,
    shannon_entropy_bits,
)


def max_longstring(row: np.ndarray) -> int:
    best = cur = 0
    prev = object()
    for val in row:
        if pd.isna(val):
            cur = 0
            prev = object()
        elif val == prev:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
            prev = val
    return best


def main() -> None:
    df, meta = load_raw()
    cols = meta.column_names
    n_rows, n_cols = df.shape

    g_full = df[df["dv01"].isin([7, 9, 10])]
    g11 = df[df["dv01"] == 11]

    inv_rows = []
    for idx, col in enumerate(cols):
        s = df[col]
        lbl = (meta.column_names_to_labels.get(col, "") or "").strip()
        spss_meas = meta.variable_measure.get(col, "")
        vlabels = meta.variable_value_labels.get(col, {})
        domain = classify_domain(col, idx, lbl)
        true_type = infer_true_type(col, s, meta)

        valid = int(s.notna().sum())
        miss = int(s.isna().sum())
        miss_pct = round(100.0 * miss / n_rows, 2)
        miss_g7910 = int(g_full[col].isna().sum())
        miss_g11 = int(g11[col].isna().sum())
        nuniq = int(s.nunique(dropna=True))
        entropy = round(shannon_entropy_bits(s), 3)

        top_val = top_pct = np.nan
        if valid > 0:
            vc = s.value_counts(normalize=True)
            top_val = vc.index[0]
            top_pct = round(100.0 * float(vc.iloc[0]), 2)

        # Numeric stats
        mean = std = median = q1 = q3 = iqr = vmin = vmax = skew = kurt = np.nan
        n_iqr_out = 0
        if pd.api.types.is_numeric_dtype(s) and valid > 0:
            sn = s.dropna().astype(float)
            mean = round(float(sn.mean()), 4)
            std = round(float(sn.std(ddof=1)), 4) if valid > 1 else 0.0
            median = round(float(sn.median()), 4)
            q1 = round(float(sn.quantile(0.25)), 4)
            q3 = round(float(sn.quantile(0.75)), 4)
            iqr = round(q3 - q1, 4)
            vmin = round(float(sn.min()), 4)
            vmax = round(float(sn.max()), 4)
            if valid > 2 and std > 0:
                skew = round(float(stats.skew(sn)), 3)
                kurt = round(float(stats.kurtosis(sn)), 3)
            if iqr > 0:
                n_iqr_out = int(((sn < q1 - 1.5 * iqr) | (sn > q3 + 1.5 * iqr)).sum())

        # Initial Spearman with x11 & x15
        rho_x11 = p_x11 = rho_x15 = p_x15 = np.nan
        if col not in {"case", "filter_$"} and true_type not in {"empty_all_missing", "constant"} and pd.api.types.is_numeric_dtype(s):
            for target, is_11 in [("x11", True), ("x15", False)]:
                if col == target:
                    continue
                sub = df[[col, target]].dropna()
                if len(sub) >= 15 and sub[col].nunique() > 1:
                    r, p = stats.spearmanr(sub[col], sub[target])
                    if is_11:
                        rho_x11, p_x11 = round(float(r), 4), float(p)
                    else:
                        rho_x15, p_x15 = round(float(r), 4), float(p)

        # Quality flags
        flags = []
        if miss == n_rows:
            flags.append("ALL_MISSING")
        elif miss_g11 == 40 and miss_g7910 <= 5:
            flags.append("PLANNED_MISS_G11")
        elif miss > 0.20 * n_rows:
            flags.append("HIGH_MISS_GT20PCT")
        if nuniq == 1:
            flags.append("CONSTANT")
        elif valid > 0 and top_pct >= 90.0:
            flags.append("NEAR_CONSTANT_GT90PCT")
        if col in {"v092", "v093", "v094", "v095", "v096", "v097", "v098"}:
            flags.append("LABEL_DIRECTION_TRAP")
        if col in {"x72", "x72.1"}:
            flags.append("PARTIAL_MEAN_G11_BUG")
        if col == "dv12" and vmax > 24:
            flags.append("INVALID_OUTLIER_GT24H")
        if col in {"dv04", "dv20", "dv22", "dv23"}:
            flags.append("MISSING_VAL_LABELS")
        if n_iqr_out >= 10:
            flags.append("MANY_IQR_OUTLIERS")

        # Recommended role
        if col == "case":
            role = "id_exclude"
        elif col in {"filter_$", "x18"} or nuniq <= 1:
            role = "exclude"
        elif col in OUTCOME_COLS:
            role = "outcome"
        elif col.startswith("x"):
            role = "predictor_composite_n174" if miss_g11 == 0 else "predictor_composite_n134"
        elif col.startswith("dv"):
            role = "covariate_demographic"
        elif col == "qv":
            role = "metadata_flag"
        else:
            role = "raw_item_n174" if miss_g11 == 0 else "raw_item_n134"

        inv_rows.append(
            {
                "index": idx,
                "name": col,
                "domain": domain,
                "spss_measure": spss_meas,
                "true_type": true_type,
                "label": lbl,
                "valid_n": valid,
                "missing_n": miss,
                "missing_pct": miss_pct,
                "missing_g7910": miss_g7910,
                "missing_g11": miss_g11,
                "nunique": nuniq,
                "entropy_bits": entropy,
                "top_val": top_val,
                "top_val_pct": top_pct,
                "mean": mean,
                "std": std,
                "median": median,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "min": vmin,
                "max": vmax,
                "skew": skew,
                "kurtosis": kurt,
                "iqr_outliers_n": n_iqr_out,
                "rho_x11": rho_x11,
                "p_x11": p_x11,
                "rho_x15": rho_x15,
                "p_x15": p_x15,
                "has_val_labels": bool(vlabels),
                "val_labels": "; ".join(f"{k}={v}" for k, v in vlabels.items()) if vlabels else "",
                "quality_flags": "|".join(flags),
                "recommended_role": role,
            }
        )

    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(OUT_DIR / "complete_variable_inventory.csv", index=False, encoding="utf-8-sig")

    # Domain taxonomy summary
    tax = (
        inv_df.groupby("domain")
        .agg(
            n_cols=("name", "count"),
            mean_miss_pct=("missing_pct", "mean"),
            max_miss_pct=("missing_pct", "max"),
            n_all_missing=("valid_n", lambda s: int((s == 0).sum())),
            n_constant=("nunique", lambda s: int((s == 1).sum())),
            mean_entropy=("entropy_bits", "mean"),
        )
        .round(2)
        .reset_index()
    )
    tax.to_csv(OUT_DIR / "variable_taxonomy_summary.csv", index=False, encoding="utf-8-sig")

    # Row-level quality & response-style metrics
    raw_cols = [c for c in cols if c.startswith("v")]
    fam_cols = [c for c in raw_cols if c in {f"v{i:03d}" for i in range(1, 72)}]
    row_rows = []
    for i, r in df.iterrows():
        raw_vals = r[raw_cols].to_numpy(dtype=float)
        fam_vals = r[fam_cols].to_numpy(dtype=float)
        ghq_vals = r[RAW_GHQ_COLS].to_numpy(dtype=float)
        valid_raw = raw_vals[np.isfinite(raw_vals)]
        valid_fam = fam_vals[np.isfinite(fam_vals)]
        valid_ghq = ghq_vals[np.isfinite(ghq_vals)]

        row_rows.append(
            {
                "case": r["case"],
                "grade": int(r["dv01"]),
                "age": r["dv05"],
                "raw_valid_n": int(len(valid_raw)),
                "raw_missing_n": int(len(raw_cols) - len(valid_raw)),
                "raw_missing_pct": round(100.0 * (len(raw_cols) - len(valid_raw)) / len(raw_cols), 2),
                "fam_sd": round(float(np.std(valid_fam, ddof=1)), 3) if len(valid_fam) > 1 else np.nan,
                "ghq_sd": round(float(np.std(valid_ghq, ddof=1)), 3) if len(valid_ghq) > 1 else np.nan,
                "raw_sd": round(float(np.std(valid_raw, ddof=1)), 3) if len(valid_raw) > 1 else np.nan,
                "raw_max_longstring": max_longstring(raw_vals),
                "ghq_max_longstring": max_longstring(ghq_vals),
                "extreme_pct_raw": round(100.0 * float(np.mean((valid_raw == 1) | (valid_raw == 5))), 2) if len(valid_raw) else np.nan,
                "x11": round(float(r["x11"]), 4),
                "x15": round(float(r["x15"]), 4),
                "x72_items_answered": int(r[X72_ITEMS].notna().sum()),
            }
        )
    row_df = pd.DataFrame(row_rows)
    row_df.to_csv(OUT_DIR / "row_quality_metrics.csv", index=False, encoding="utf-8-sig")

    # Summary JSON for reporting
    # Logical inconsistencies
    inconsistencies = []
    # dv12 < dv11 or dv12 > 24
    bad_father_time = df[(df["dv12"] > 24) | ((df["dv11"] > 0) & (df["dv12"] > 0) & (df["dv12"] < df["dv11"]))]
    for _, r in bad_father_time.iterrows():
        inconsistencies.append(
            {"case": int(r["case"]), "grade": int(r["dv01"]), "check": "dv12_vs_dv11", "values": f"dv11={r['dv11']}, dv12={r['dv12']}"}
        )
    # dv18 < dv17 or dv18 > 24
    bad_mother_time = df[(df["dv18"] > 24) | ((df["dv17"] > 0) & (df["dv18"] > 0) & (df["dv18"] < df["dv17"]))]
    for _, r in bad_mother_time.iterrows():
        inconsistencies.append(
            {"case": int(r["case"]), "grade": int(r["dv01"]), "check": "dv18_vs_dv17", "values": f"dv17={r['dv17']}, dv18={r['dv18']}"}
        )
    # parent age vs student age (< 15 yrs diff)
    bad_father_age = df[(df["dv08"] - df["dv05"]) < 15]
    for _, r in bad_father_age.iterrows():
        inconsistencies.append(
            {"case": int(r["case"]), "grade": int(r["dv01"]), "check": "father_age_diff_lt15", "values": f"dv08={r['dv08']}, dv05={r['dv05']}"}
        )
    bad_mother_age = df[(df["dv14"] - df["dv05"]) < 15]
    for _, r in bad_mother_age.iterrows():
        inconsistencies.append(
            {"case": int(r["case"]), "grade": int(r["dv01"]), "check": "mother_age_diff_lt15", "values": f"dv14={r['dv14']}, dv05={r['dv05']}"}
        )

    # MCAR/MAR/MNAR diagnostic: correlation of total missingness with grade, age, x11, x15
    miss_corrs = {}
    for var in ["dv01", "dv05", "x11", "x12", "x13", "x14", "x15"]:
        sub = pd.DataFrame({"miss": row_df["raw_missing_n"], "v": df[var]}).dropna()
        r, p = stats.spearmanr(sub["miss"], sub["v"])
        miss_corrs[var] = {"spearman_r": round(float(r), 4), "p": float(p)}

    # Same check WITHIN Grades 7, 9, 10 (excluding planned G11 missingness)
    miss_corrs_g7910 = {}
    sub_row = row_df[row_df["grade"].isin([7, 9, 10])]
    sub_df = df.loc[sub_row.index]
    for var in ["dv01", "dv05", "x11", "x15"]:
        tmp = pd.DataFrame({"miss": sub_row["raw_missing_n"], "v": sub_df[var]}).dropna()
        r, p = stats.spearmanr(tmp["miss"], tmp["v"])
        miss_corrs_g7910[var] = {"spearman_r": round(float(r), 4), "p": float(p)}

    # Response style summary
    straightliners = row_df[row_df["raw_max_longstring"] >= 20][["case", "grade", "raw_max_longstring", "ghq_max_longstring", "raw_sd", "x11", "x15"]].to_dict("records")
    ghq_flat = row_df[row_df["ghq_sd"] < 0.30][["case", "grade", "ghq_sd", "ghq_max_longstring", "x11", "x15"]].to_dict("records")

    summary = {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "exact_duplicates": int(df.duplicated().sum()),
        "duplicate_case_ids": int(df["case"].duplicated().sum()),
        "all_missing_cols": inv_df[inv_df["valid_n"] == 0]["name"].tolist(),
        "constant_cols": inv_df[inv_df["nunique"] == 1]["name"].tolist(),
        "near_constant_cols_gt90": inv_df[inv_df["top_val_pct"] >= 90.0][["name", "top_val", "top_val_pct", "label"]].to_dict("records"),
        "type_counts": inv_df["true_type"].value_counts().to_dict(),
        "role_counts": inv_df["recommended_role"].value_counts().to_dict(),
        "flag_counts": inv_df["quality_flags"].str.split("|").explode().replace("", np.nan).dropna().value_counts().to_dict(),
        "logical_inconsistencies": inconsistencies,
        "missingness_vs_vars_all": miss_corrs,
        "missingness_vs_vars_g7910": miss_corrs_g7910,
        "straightliners_raw_ge20": straightliners,
        "ghq_low_variance_lt030": ghq_flat,
        "missingness_by_grade": row_df.groupby("grade")["raw_missing_n"].agg(["count", "min", "median", "mean", "max"]).round(2).to_dict("index"),
        "x72_items_by_grade": row_df.groupby("grade")["x72_items_answered"].agg(["min", "median", "max"]).to_dict("index"),
    }
    save_json(summary, OUT_DIR / "audit_summary.json")

    print("=== STAGE 1-3 AUDIT COMPLETE ===")
    print(f"Total cols audited: {len(inv_df)} | Total rows: {n_rows}")
    print("True types:", summary["type_counts"])
    print("Quality flags:", summary["flag_counts"])
    print(f"Logical inconsistencies found: {len(inconsistencies)}")
    for inc in inconsistencies:
        print(" ", inc)
    print(f"Raw straightliners (max longstring >= 20): {len(straightliners)}")
    for st in straightliners[:10]:
        print(" ", st)
    print(f"GHQ low-variance rows (sd < 0.30): {len(ghq_flat)}")


if __name__ == "__main__":
    main()
