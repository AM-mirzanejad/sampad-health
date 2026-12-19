"""Stage 4-5: Redundancy, algebraic dependencies, VIF, and exhaustive pairwise analysis.

Computes:
1. Exact/near-exact correlations across all 68 valid x* composites & demographics
2. VIF (Variance Inflation Factor) on core non-redundant x* domain predictors (n=134 & n=174)
3. ALL pairs among valid x* composites + key demographics (BH-FDR corrected)
4. ALL 354 x 5 raw-item-to-outcome Spearman pairs (BH-FDR corrected)
5. ALL C(354, 2) = 62,478 raw-item-to-raw-item Spearman pairs (vectorized, BH-FDR corrected!)
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from common import (
    OUT_DIR,
    OUTCOME_COLS,
    bh_fdr,
    bootstrap_corr_ci,
    classify_domain,
    cramers_v,
    load_raw,
    save_json,
)


def compute_vif(df_num: pd.DataFrame) -> pd.DataFrame:
    """Compute VIF using complete-case standardized matrix pseudoinverse fallback."""
    clean = df_num.dropna()
    X = clean.to_numpy(dtype=float)
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0, ddof=0) == 0, 1.0, X.std(axis=0, ddof=0))
    corr = np.corrcoef(X, rowvar=False)
    try:
        inv_corr = np.linalg.inv(corr)
        vifs = np.diag(inv_corr)
    except np.linalg.LinAlgError:
        inv_corr = np.linalg.pinv(corr)
        vifs = np.diag(inv_corr)
    return pd.DataFrame({"variable": clean.columns, "vif": np.round(vifs, 2), "n_complete": len(clean)}).sort_values(
        "vif", ascending=False
    )


def vectorized_pairwise_spearman(df_sub: pd.DataFrame, min_n: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise Spearman rho, p-value, and n for all column pairs handling NaNs."""
    cols = df_sub.columns.tolist()
    p = len(cols)
    # Rank each column individually (average ties, keep NaN)
    ranks = df_sub.rank(axis=0, method="average", na_option="keep").to_numpy(dtype=float)
    valid = np.isfinite(ranks)

    # Fast path: use scipy per pair? For 354 cols = 62,478 pairs, fast numpy loop on centered masked ranks
    rho_mat = np.full((p, p), np.nan)
    n_mat = np.zeros((p, p), dtype=int)
    r_zero = np.where(valid, ranks, 0.0)
    # Count matrix
    n_mat = valid.astype(np.int32).T @ valid.astype(np.int32)

    # Exact Pearson on pairwise complete ranks using sufficient statistics:
    # For each pair (i,j): sum_x, sum_y, sum_xx, sum_yy, sum_xy over jointly valid entries
    vf = valid.astype(np.float64)
    r2 = r_zero ** 2
    sum_x = r_zero.T @ vf
    sum_xx = r2.T @ vf
    sum_xy = r_zero.T @ r_zero
    n_f = n_mat.astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sum_xy - (sum_x * sum_x.T) / n_f
        var_x = sum_xx - (sum_x ** 2) / n_f
        var_y = sum_xx.T - (sum_x.T ** 2) / n_f
        denom = np.sqrt(var_x * var_y)
        rho_mat = np.where((n_f >= min_n) & (denom > 1e-12), cov / denom, np.nan)
        rho_mat = np.clip(rho_mat, -1.0, 1.0)
        np.fill_diagonal(rho_mat, 1.0)

        # t-approximation for Spearman p-values (accurate for n >= 30)
        df_deg = n_f - 2.0
        t_stat = rho_mat * np.sqrt(df_deg / np.maximum(1.0 - rho_mat ** 2, 1e-15))
        p_mat = np.where(np.isfinite(rho_mat) & (n_f >= min_n), 2.0 * stats.t.sf(np.abs(t_stat), df_deg), np.nan)
        np.fill_diagonal(p_mat, 0.0)

    return rho_mat, p_mat, n_mat


def main() -> None:
    df, meta = load_raw()
    cols = meta.column_names
    labels = {c: (meta.column_names_to_labels.get(c, "") or "").strip() for c in cols}
    domains = {c: classify_domain(c, i, labels[c]) for i, c in enumerate(cols)}

    # Identify variable sets
    raw_cols = [c for c in cols if c.startswith("v")]
    x_cols = [c for c in cols if c.startswith("x") and c != "x18"]
    dv_num = ["dv01", "dv04", "dv05", "dv06", "dv07", "dv08", "dv10", "dv11", "dv12", "dv14", "dv16", "dv17", "dv18", "dv22"]
    dv_cat = ["dv03", "dv09", "dv13", "dv15", "dv19", "dv20", "dv21", "dv23"]

    df_full = df[df["dv01"].isin([7, 9, 10])].copy()

    # 1. Exact check of raw item scales (detect 0-100 percentage items mixed with Likert)
    scale_rows = []
    for c in raw_cols:
        sn = df[c].dropna()
        if len(sn) == 0:
            continue
        scale_rows.append(
            {
                "name": c,
                "label": labels[c],
                "min": float(sn.min()),
                "max": float(sn.max()),
                "mean": round(float(sn.mean()), 2),
                "std": round(float(sn.std()), 2),
                "domain": domains[c],
            }
        )
    scale_df = pd.DataFrame(scale_rows)
    non_likert_raw = scale_df[scale_df["max"] > 5.0]
    non_likert_raw.to_csv(OUT_DIR / "non_likert_raw_items.csv", index=False, encoding="utf-8-sig")

    # 2. Algebraic & deterministic checks on x* composites
    alg_checks = []
    # x1..x5 check: x5 should be strongly redundant with x1..x4
    for comp, parts in [
        ("x5", ["x1", "x2", "x3", "x4"]),
        ("x20", ["x16", "x17", "x19"]),
        ("x11", ["x12", "x13", "x14", "x15"]),
        ("x61.5", ["x61"]),
        ("x72", ["x72.1"]),
    ]:
        sub = df[[comp] + parts].dropna()
        if len(sub) >= 30:
            X = sub[parts].to_numpy(dtype=float)
            X_aug = np.column_stack([np.ones(len(X)), X])
            y = sub[comp].to_numpy(dtype=float)
            beta, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
            yhat = X_aug @ beta
            ss_res = float(np.sum((y - yhat) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
            alg_checks.append(
                {"target": comp, "predictors": "+".join(parts), "n": len(sub), "R2": round(r2, 5), "max_abs_resid": round(float(np.max(np.abs(y - yhat))), 5)}
            )
    pd.DataFrame(alg_checks).to_csv(OUT_DIR / "algebraic_dependencies.csv", index=False, encoding="utf-8-sig")

    # 3. VIF on core composites (exclude redundant parent sums x5, x20, x11-x15, x23.0, x23.2, x61, x72.1)
    vif_cols_n174 = ["x1", "x2", "x3", "x4", "x6", "x7", "x8", "x9", "x10", "dv01", "dv05"]
    vif_174 = compute_vif(df[vif_cols_n174])
    vif_174["sample"] = "n174_family"

    vif_cols_n134 = [
        "x1", "x2", "x3", "x4", "x6", "x7", "x8", "x9", "x10",
        "x16", "x17", "x19", "x21", "x22", "x23.1", "x24", "x25", "x26",
        "x27", "x28", "x29", "x30", "x31", "x32", "x33", "x34", "x35",
        "x36", "x37", "x38", "x39", "x40", "x41", "x42", "x43", "x44",
        "x47", "x48", "x49", "x50", "x51", "x52", "x53", "x68", "x71", "x72",
    ]
    vif_134 = compute_vif(df_full[vif_cols_n134])
    vif_134["sample"] = "n134_full"
    vif_all = pd.concat([vif_174, vif_134], ignore_index=True)
    vif_all.to_csv(OUT_DIR / "vif_multicollinearity.csv", index=False, encoding="utf-8-sig")

    # 4. ALL pairwise among x* composites + numeric demographics (n=134 for full fairness; note n for each pair)
    comp_vars = x_cols + dv_num
    pair_rows = []
    for a, b in itertools.combinations(comp_vars, 2):
        # Use df_full if either variable involves x72/x72.1 or has G11 planned missingness
        use_full = (a in {"x72", "x72.1"}) or (b in {"x72", "x72.1"})
        src = df_full if use_full else df
        sub = src[[a, b]].dropna()
        n = len(sub)
        if n < 30 or sub[a].nunique() < 2 or sub[b].nunique() < 2:
            continue
        rho, p_s = stats.spearmanr(sub[a], sub[b])
        pr, p_p = stats.pearsonr(sub[a], sub[b])
        pair_rows.append(
            {
                "var1": a,
                "var2": b,
                "domain1": domains[a],
                "domain2": domains[b],
                "cross_domain": domains[a] != domains[b],
                "sample_used": "g7910_only" if use_full else "all_valid",
                "n": n,
                "spearman_r": round(float(rho), 4),
                "spearman_p": float(p_s),
                "pearson_r": round(float(pr), 4),
                "pearson_p": float(p_p),
                "nonlin_gap": round(float(abs(rho) - abs(pr)), 4),
            }
        )
    comp_pairs = pd.DataFrame(pair_rows)
    comp_pairs["q_fdr_spearman"] = bh_fdr(comp_pairs["spearman_p"].to_numpy())
    comp_pairs["abs_rho"] = comp_pairs["spearman_r"].abs()
    comp_pairs = comp_pairs.sort_values("abs_rho", ascending=False)
    comp_pairs.to_csv(OUT_DIR / "pairwise_all_composites.csv", index=False, encoding="utf-8-sig")

    # Save redundancy pairs (|r| >= 0.70 among x* excluding outcome-parent triviality)
    red_pairs = comp_pairs[(comp_pairs["abs_rho"] >= 0.70) & comp_pairs["var1"].str.startswith("x") & comp_pairs["var2"].str.startswith("x")].copy()
    red_pairs.to_csv(OUT_DIR / "redundancy_pairs_x.csv", index=False, encoding="utf-8-sig")

    # Categorical demographics vs outcomes (Kruskal-Wallis + epsilon-squared effect size)
    cat_out_rows = []
    for c in dv_cat + ["dv01", "qv"]:
        for y in OUTCOME_COLS:
            sub = df[[c, y]].dropna()
            groups = [g[y].to_numpy() for _, g in sub.groupby(c) if len(g) >= 3]
            if len(groups) < 2:
                continue
            stat_h, p_kw = stats.kruskal(*groups)
            n_g = sum(len(g) for g in groups)
            k_g = len(groups)
            eps2 = max(0.0, (stat_h - k_g + 1) / (n_g - k_g)) if n_g > k_g else np.nan
            cat_out_rows.append(
                {
                    "cat_var": c,
                    "label": labels[c],
                    "outcome": y,
                    "n_used": n_g,
                    "n_groups_ge3": k_g,
                    "kruskal_H": round(float(stat_h), 3),
                    "p_value": float(p_kw),
                    "epsilon_sq": round(float(eps2), 4),
                }
            )
    cat_out_df = pd.DataFrame(cat_out_rows)
    cat_out_df["q_fdr"] = bh_fdr(cat_out_df["p_value"].to_numpy())
    cat_out_df.sort_values("epsilon_sq", ascending=False).to_csv(OUT_DIR / "categorical_vs_outcomes.csv", index=False, encoding="utf-8-sig")

    # Categorical vs Categorical (Cramer's V)
    cc_rows = []
    all_cat = ["dv01", "qv"] + dv_cat
    for a, b in itertools.combinations(all_cat, 2):
        v, p, n = cramers_v(df[a], df[b])
        if np.isfinite(v):
            cc_rows.append({"var1": a, "var2": b, "n": n, "cramers_v": round(v, 4), "p_value": p})
    cc_df = pd.DataFrame(cc_rows)
    cc_df["q_fdr"] = bh_fdr(cc_df["p_value"].to_numpy())
    cc_df.sort_values("cramers_v", ascending=False).to_csv(OUT_DIR / "categorical_pairwise_cramersv.csv", index=False, encoding="utf-8-sig")

    # 5. ALL 354 raw v* items vs 5 outcomes (1,770 tests, BH-FDR)
    ro_rows = []
    for c in raw_cols:
        for y in OUTCOME_COLS:
            sub = df[[c, y]].dropna()
            n = len(sub)
            if n < 30 or sub[c].nunique() < 2:
                continue
            rho, p_s = stats.spearmanr(sub[c], sub[y])
            ro_rows.append(
                {
                    "raw_item": c,
                    "domain": domains[c],
                    "label": labels[c],
                    "outcome": y,
                    "n": n,
                    "spearman_r": round(float(rho), 4),
                    "p_value": float(p_s),
                }
            )
    ro_df = pd.DataFrame(ro_rows)
    ro_df["q_fdr"] = bh_fdr(ro_df["p_value"].to_numpy())
    ro_df["abs_rho"] = ro_df["spearman_r"].abs()
    ro_df = ro_df.sort_values("abs_rho", ascending=False)
    ro_df.to_csv(OUT_DIR / "pairwise_all_raw_to_outcomes.csv", index=False, encoding="utf-8-sig")

    # Add bootstrap 95% CI for top 20 non-GHQ raw items predicting x11
    non_ghq_top = ro_df[(ro_df["outcome"] == "x11") & (ro_df["domain"] != "03_Raw_MentalHealth_GHQ27")].head(20).copy()
    ci_lo, ci_hi = [], []
    for _, row in non_ghq_top.iterrows():
        lo, hi = bootstrap_corr_ci(df[row["raw_item"]].to_numpy(dtype=float), df["x11"].to_numpy(dtype=float), n_boot=600)
        ci_lo.append(round(lo, 3))
        ci_hi.append(round(hi, 3))
    non_ghq_top["ci95_lo"] = ci_lo
    non_ghq_top["ci95_hi"] = ci_hi
    non_ghq_top.to_csv(OUT_DIR / "top20_non_ghq_items_vs_x11.csv", index=False, encoding="utf-8-sig")

    # 6. Exhaustive C(354, 2) = 62,478 raw-item pairwise Spearman correlations (vectorized!)
    rho_mat, p_mat, n_mat = vectorized_pairwise_spearman(df[raw_cols], min_n=30)
    tri_i, tri_j = np.triu_indices(len(raw_cols), k=1)
    r_vals = rho_mat[tri_i, tri_j]
    p_vals = p_mat[tri_i, tri_j]
    n_vals = n_mat[tri_i, tri_j]
    valid_mask = np.isfinite(r_vals)
    q_vals = bh_fdr(p_vals)

    # Extract top strongest raw-raw pairs & top CROSS-DOMAIN raw-raw pairs
    v_doms = [domains[c] for c in raw_cols]
    is_cross = np.array([v_doms[i] != v_doms[j] for i, j in zip(tri_i, tri_j)])

    # Raw-raw redundancy (|r| >= 0.70)
    red_raw_idx = np.where(valid_mask & (np.abs(r_vals) >= 0.70))[0]
    red_raw_rows = [
        {
            "item1": raw_cols[tri_i[k]],
            "item2": raw_cols[tri_j[k]],
            "domain1": v_doms[tri_i[k]],
            "domain2": v_doms[tri_j[k]],
            "cross_domain": bool(is_cross[k]),
            "n": int(n_vals[k]),
            "spearman_r": round(float(r_vals[k]), 4),
            "q_fdr": float(q_vals[k]),
            "label1": labels[raw_cols[tri_i[k]]][:60],
            "label2": labels[raw_cols[tri_j[k]]][:60],
        }
        for k in red_raw_idx
    ]
    red_raw_df = pd.DataFrame(red_raw_rows).sort_values("spearman_r", key=np.abs, ascending=False)
    red_raw_df.to_csv(OUT_DIR / "redundancy_pairs_raw_ge070.csv", index=False, encoding="utf-8-sig")

    # Top 150 cross-domain raw-raw pairs (excluding GHQ-to-GHQ within same block, keep Family<->GHQ, School<->GHQ, Moral<->Society etc.)
    cross_valid_idx = np.where(valid_mask & is_cross & (np.abs(r_vals) >= 0.45))[0]
    cross_order = cross_valid_idx[np.argsort(-np.abs(r_vals[cross_valid_idx]))][:200]
    cross_rows = [
        {
            "item1": raw_cols[tri_i[k]],
            "item2": raw_cols[tri_j[k]],
            "domain1": v_doms[tri_i[k]],
            "domain2": v_doms[tri_j[k]],
            "n": int(n_vals[k]),
            "spearman_r": round(float(r_vals[k]), 4),
            "q_fdr": float(q_vals[k]),
            "label1": labels[raw_cols[tri_i[k]]][:60],
            "label2": labels[raw_cols[tri_j[k]]][:60],
        }
        for k in cross_order
    ]
    pd.DataFrame(cross_rows).to_csv(OUT_DIR / "top_cross_domain_raw_pairs.csv", index=False, encoding="utf-8-sig")

    # Cross-domain non-GHQ surprise pairs (e.g., Family <-> Society, School <-> Moral, Teacher <-> Individual)
    surprise_idx = [
        k for k in cross_valid_idx
        if v_doms[tri_i[k]] != "03_Raw_MentalHealth_GHQ27" and v_doms[tri_j[k]] != "03_Raw_MentalHealth_GHQ27"
    ]
    surprise_idx = sorted(surprise_idx, key=lambda k: -abs(r_vals[k]))[:100]
    surprise_rows = [
        {
            "item1": raw_cols[tri_i[k]],
            "item2": raw_cols[tri_j[k]],
            "domain1": v_doms[tri_i[k]],
            "domain2": v_doms[tri_j[k]],
            "n": int(n_vals[k]),
            "spearman_r": round(float(r_vals[k]), 4),
            "q_fdr": float(q_vals[k]),
            "label1": labels[raw_cols[tri_i[k]]][:60],
            "label2": labels[raw_cols[tri_j[k]]][:60],
        }
        for k in surprise_idx
    ]
    pd.DataFrame(surprise_rows).to_csv(OUT_DIR / "top_cross_domain_non_ghq_raw_pairs.csv", index=False, encoding="utf-8-sig")

    summary = {
        "total_raw_cols": len(raw_cols),
        "non_likert_raw_count": len(non_likert_raw),
        "composite_pairs_tested": len(comp_pairs),
        "composite_pairs_fdr_q05": int((comp_pairs["q_fdr_spearman"] < 0.05).sum()),
        "composite_pairs_fdr_q01": int((comp_pairs["q_fdr_spearman"] < 0.01).sum()),
        "composite_pairs_ge070_x": len(red_pairs),
        "composite_nonlin_gap_gt010": int((comp_pairs["nonlin_gap"].abs() > 0.10).sum()),
        "raw_to_outcome_pairs_tested": len(ro_df),
        "raw_to_outcome_fdr_q05": int((ro_df["q_fdr"] < 0.05).sum()),
        "raw_raw_total_possible": int(len(tri_i)),
        "raw_raw_tested_min_n30": int(valid_mask.sum()),
        "raw_raw_skipped_low_n": int((~valid_mask).sum()),
        "raw_raw_fdr_q05": int(np.sum(q_vals[valid_mask] < 0.05)),
        "raw_raw_fdr_q01": int(np.sum(q_vals[valid_mask] < 0.01)),
        "raw_raw_abs_r_ge050": int(np.sum(valid_mask & (np.abs(r_vals) >= 0.50))),
        "raw_raw_abs_r_ge070": int(len(red_raw_df)),
        "raw_raw_cross_domain_ge045": int(len(cross_valid_idx)),
        "top_vif_n174": vif_174.head(5).to_dict("records"),
        "top_vif_n134": vif_134.head(8).to_dict("records"),
    }
    save_json(summary, OUT_DIR / "pairwise_full_matrix_summary.json")

    print("=== STAGE 4-5 DEPENDENCY & EXHAUSTIVE PAIRWISE COMPLETE ===")
    for k, v in summary.items():
        if not isinstance(v, list):
            print(f"  {k}: {v}")
    print(f"Top 5 VIF (n=134): {[(d['variable'], d['vif']) for d in summary['top_vif_n134'][:5]]}")
    print(f"Top 5 cross-domain non-GHQ raw pairs:")
    for r in surprise_rows[:5]:
        print(f"  {r['item1']} <-> {r['item2']} (n={r['n']}, rho={r['spearman_r']:+.3f}): {r['label1']} | {r['label2']}")


if __name__ == "__main__":
    main()
