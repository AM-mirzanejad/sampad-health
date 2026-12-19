"""Non-destructive in-memory reversal check for Grade 11 Family Module (v001-v071, x1-x10).

NEVER modifies data/raw/Data Mental Health.sav.
Produces before-vs-after proof comparing raw vs harmonized Grade 11 family scores.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT_DIR, bh_fdr, load_raw, save_json

warnings.filterwarnings("ignore")


def make_models():
    return {
        "Ridge": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", RidgeCV(alphas=np.logspace(-2, 4, 25)))]),
        "Lasso": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", LassoCV(cv=5, random_state=42, max_iter=5000))]),
        "ElasticNet": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], cv=5, random_state=42, max_iter=5000))]),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=8, random_state=42, n_jobs=1))]),
    }


def ols_interaction(df_sub, x1, x2, y):
    sub = df_sub[[x1, x2, y]].dropna()
    z1 = (sub[x1] - sub[x1].mean()) / sub[x1].std()
    z2 = (sub[x2] - sub[x2].mean()) / sub[x2].std()
    zy = (sub[y] - sub[y].mean()) / sub[y].std()
    X = np.column_stack([np.ones(len(sub)), z1, z2, z1 * z2])
    yv = zy.to_numpy()
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    n, k = X.shape
    se = np.sqrt(np.diag((np.sum(resid ** 2) / (n - k)) * np.linalg.inv(X.T @ X)))
    t_int = beta[3] / se[3]
    p_int = 2.0 * stats.t.sf(abs(t_int), n - k)
    return {"x1": x1, "x2": x2, "y": y, "n": n, "b_int": round(float(beta[3]), 3), "p_int": float(p_int)}


def ols_quad(df_sub, x, y):
    sub = df_sub[[x, y]].dropna()
    z = (sub[x] - sub[x].mean()) / sub[x].std()
    zy = (sub[y] - sub[y].mean()) / sub[y].std()
    X = np.column_stack([np.ones(len(sub)), z, z ** 2])
    yv = zy.to_numpy()
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    n, k = X.shape
    se = np.sqrt(np.diag((np.sum(resid ** 2) / (n - k)) * np.linalg.inv(X.T @ X)))
    t_q = beta[2] / se[2]
    p_q = 2.0 * stats.t.sf(abs(t_q), n - k)
    return {"x": x, "y": y, "n": n, "b_lin": round(float(beta[1]), 3), "b_quad": round(float(beta[2]), 3), "p_quad": float(p_q)}


def main():
    df, meta = load_raw()
    fam_v = [f"v{i:03d}" for i in range(1, 72)]
    fam_x = [f"x{i}" for i in range(1, 11)]

    # Harmonized IN-MEMORY copy (6 - val for Grade 11 family module ONLY)
    df_fix = df.copy()
    g11_mask = df_fix["dv01"] == 11
    for c in fam_v + fam_x:
        df_fix.loc[g11_mask, c] = 6.0 - df_fix.loc[g11_mask, c]

    # Compare family correlations before vs after fix on n=174
    corr_comp = []
    for c in fam_x:
        r_raw = float(df[c].corr(df["x11"]))
        r_fix = float(df_fix[c].corr(df_fix["x11"]))
        r_g11_raw = float(df.loc[g11_mask, c].corr(df.loc[g11_mask, "x11"]))
        r_g11_fix = float(df_fix.loc[g11_mask, c].corr(df_fix.loc[g11_mask, "x11"]))
        corr_comp.append({
            "var": c,
            "m_g10": round(float(df.loc[df["dv01"] == 10, c].mean()), 2),
            "m_g11_raw": round(float(df.loc[g11_mask, c].mean()), 2),
            "m_g11_fixed": round(float(df_fix.loc[g11_mask, c].mean()), 2),
            "r_n174_raw": round(r_raw, 3),
            "r_n174_fixed": round(r_fix, 3),
            "r_g11_raw": round(r_g11_raw, 3),
            "r_g11_fixed": round(r_g11_fix, 3),
        })
    pd.DataFrame(corr_comp).to_csv(OUT_DIR / "g11_fix_corr_comparison.csv", index=False, encoding="utf-8-sig")

    # Compare Nested CV & LOGO R2 on n=174 BEFORE vs AFTER fix
    preds = ["x1", "x2", "x3", "x4", "x6", "x7", "x8", "x9", "x10", "dv01", "dv05", "dv06", "dv07", "dv10", "dv16"]
    outer = KFold(n_splits=5, shuffle=True, random_state=42)
    logo = LeaveOneGroupOut()
    cv_comp = []
    for target in ["x11", "x15"]:
        for state, dsrc in [("raw_unfixed", df), ("g11_harmonized_6minus", df_fix)]:
            X = dsrc[preds]
            y = dsrc[target].to_numpy()
            groups = dsrc["dv01"].to_numpy()
            for mname, pipe in make_models().items():
                r2 = cross_val_score(pipe, X, y, cv=outer, scoring="r2")
                lr2 = cross_val_score(pipe, X, y, groups=groups, cv=logo, scoring="r2")
                cv_comp.append({
                    "state": state, "target": target, "model": mname,
                    "cv_r2_mean": round(float(r2.mean()), 3), "cv_r2_std": round(float(r2.std()), 3),
                    "logo_r2_mean": round(float(lr2.mean()), 3),
                })
    cv_comp_df = pd.DataFrame(cv_comp)
    cv_comp_df.to_csv(OUT_DIR / "g11_fix_nested_cv_comparison.csv", index=False, encoding="utf-8-sig")

    # Check whether quadratics & interactions in family x* survive AFTER Grade 11 fix!
    q_after = [ols_quad(df_fix, x, y) for x in ["x5", "x6", "x7", "x8", "x9", "x10"] for y in ["x11", "x15"]]
    q_df = pd.DataFrame(q_after)
    q_df["q_fdr"] = bh_fdr(q_df["p_quad"].to_numpy())
    q_df.to_csv(OUT_DIR / "g11_fix_quadratics_family.csv", index=False, encoding="utf-8-sig")

    i_after = [ols_interaction(df_fix, a, b, y) for a, b, y in [
        ("x7", "dv01", "x11"), ("x7", "dv01", "x15"), ("x5", "x7", "x11"), ("x6", "x7", "x11"),
    ]]
    i_df = pd.DataFrame(i_after)
    i_df["q_fdr"] = bh_fdr(i_df["p_int"].to_numpy())
    i_df.to_csv(OUT_DIR / "g11_fix_interactions_family.csv", index=False, encoding="utf-8-sig")

    # Also check v099 and v100 in Grade 11
    v99_100 = {c: {"m10": round(float(df.loc[df["dv01"]==10, c].mean()), 2), "m11": round(float(df.loc[g11_mask, c].mean()), 2), "label": meta.column_names_to_labels.get(c, "")} for c in ["v099", "v100"]}

    summary = {
        "n174_corr_comparison": corr_comp,
        "cv_best_x11_raw": cv_comp_df[(cv_comp_df["state"]=="raw_unfixed") & (cv_comp_df["target"]=="x11")].sort_values("cv_r2_mean", ascending=False).iloc[0].to_dict(),
        "cv_best_x11_fixed": cv_comp_df[(cv_comp_df["state"]=="g11_harmonized_6minus") & (cv_comp_df["target"]=="x11")].sort_values("cv_r2_mean", ascending=False).iloc[0].to_dict(),
        "cv_best_x15_raw": cv_comp_df[(cv_comp_df["state"]=="raw_unfixed") & (cv_comp_df["target"]=="x15")].sort_values("cv_r2_mean", ascending=False).iloc[0].to_dict(),
        "cv_best_x15_fixed": cv_comp_df[(cv_comp_df["state"]=="g11_harmonized_6minus") & (cv_comp_df["target"]=="x15")].sort_values("cv_r2_mean", ascending=False).iloc[0].to_dict(),
        "n_family_quads_fdr05_after_fix": int((q_df["q_fdr"] < 0.05).sum()),
        "n_family_ints_fdr05_after_fix": int((i_df["q_fdr"] < 0.05).sum()),
        "v099_v100_check": v99_100,
    }
    save_json(summary, OUT_DIR / "g11_fix_summary.json")

    print("=== GRADE 11 HARMONIZATION CHECK (6 - v for v001..v071, x1..x10) ===")
    print(pd.DataFrame(corr_comp).to_string(index=False))
    print("\n=== NESTED CV BEFORE vs AFTER (n=174) ===")
    print(cv_comp_df.to_string(index=False))
    print("\nFamily quadratics FDR<0.05 AFTER fix:", summary["n_family_quads_fdr05_after_fix"])
    print("Family interactions FDR<0.05 AFTER fix:", summary["n_family_ints_fdr05_after_fix"])
    print("v099/v100 check:", v99_100)


if __name__ == "__main__":
    main()
