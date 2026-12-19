"""Stage 6, 8 & 11: Nested CV, Stability Selection, Nonlinear/Interaction/Mediation, Validation & Stress-Tests."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (
    OUT_DIR,
    bh_fdr,
    bootstrap_corr_ci,
    load_raw,
    save_json,
)

warnings.filterwarnings("ignore")


def make_models() -> dict[str, Pipeline]:
    return {
        "DummyMean": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DummyRegressor(strategy="mean"))]),
        "Ridge": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", RidgeCV(alphas=np.logspace(-2, 4, 25))),
            ]
        ),
        "Lasso": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", LassoCV(cv=5, random_state=42, max_iter=5000)),
            ]
        ),
        "ElasticNet": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9], cv=5, random_state=42, max_iter=5000)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("m", RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=8, random_state=42, n_jobs=1)),
            ]
        ),
    }


def eval_nested_cv(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None, tag: str, target: str) -> list[dict]:
    outer = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, pipe in make_models().items():
        r2 = cross_val_score(pipe, X, y, cv=outer, scoring="r2")
        rmse = -cross_val_score(pipe, X, y, cv=outer, scoring="neg_root_mean_squared_error")
        row = {
            "dataset": tag,
            "target": target,
            "n": len(y),
            "p": X.shape[1],
            "p_over_n": round(X.shape[1] / len(y), 3),
            "model": name,
            "cv_r2_mean": round(float(r2.mean()), 3),
            "cv_r2_std": round(float(r2.std()), 3),
            "cv_rmse_mean": round(float(rmse.mean()), 3),
            "logo_r2_mean": np.nan,
        }
        if groups is not None and len(np.unique(groups)) >= 3:
            logo = LeaveOneGroupOut()
            logo_r2 = cross_val_score(pipe, X, y, groups=groups, cv=logo, scoring="r2")
            row["logo_r2_mean"] = round(float(logo_r2.mean()), 3)
        rows.append(row)
    return rows


def stability_selection_lasso(X: pd.DataFrame, y: np.ndarray, n_boot: int = 150, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    cols = X.columns.tolist()
    n, p = X_imp.shape
    selected = np.zeros(p)
    coefs = np.zeros((n_boot, p))
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        Xs = StandardScaler().fit_transform(X_imp[idx])
        m = LassoCV(cv=5, random_state=seed + b, max_iter=4000).fit(Xs, y[idx])
        selected += (np.abs(m.coef_) > 1e-6).astype(float)
        coefs[b] = m.coef_
    return pd.DataFrame(
        {
            "variable": cols,
            "selection_prob": np.round(selected / n_boot, 3),
            "mean_std_coef": np.round(coefs.mean(axis=0), 4),
            "sd_std_coef": np.round(coefs.std(axis=0), 4),
        }
    ).sort_values(["selection_prob", "mean_std_coef"], ascending=[False, False])


def bootstrap_mediation(df_sub: pd.DataFrame, x: str, m: str, y: str, n_boot: int = 1000, seed: int = 42) -> dict:
    sub = df_sub[[x, m, y]].dropna()
    xv = (sub[x] - sub[x].mean()) / sub[x].std()
    mv = (sub[m] - sub[m].mean()) / sub[m].std()
    yv = (sub[y] - sub[y].mean()) / sub[y].std()
    X, M, Y = xv.to_numpy(), mv.to_numpy(), yv.to_numpy()
    n = len(X)

    def fit_paths(xa, ma, ya):
        a = np.cov(xa, ma, ddof=1)[0, 1] / np.var(xa, ddof=1)
        # Y ~ X + M
        design = np.column_stack([np.ones(len(xa)), xa, ma])
        beta, *_ = np.linalg.lstsq(design, ya, rcond=None)
        c_prime, b = beta[1], beta[2]
        c_tot = np.cov(xa, ya, ddof=1)[0, 1] / np.var(xa, ddof=1)
        return a, b, a * b, c_prime, c_tot

    a, b, ind, cp, ctot = fit_paths(X, M, Y)
    rng = np.random.default_rng(seed)
    boot_ind = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_ind[i] = fit_paths(X[idx], M[idx], Y[idx])[2]
    lo, hi = np.percentile(boot_ind, [2.5, 97.5])
    return {
        "X": x,
        "M": m,
        "Y": y,
        "n": n,
        "path_a": round(float(a), 3),
        "path_b": round(float(b), 3),
        "indirect_ab": round(float(ind), 3),
        "ci95_lo": round(float(lo), 3),
        "ci95_hi": round(float(hi), 3),
        "direct_c_prime": round(float(cp), 3),
        "total_c": round(float(ctot), 3),
        "pct_mediated": round(100.0 * float(ind / ctot), 1) if abs(ctot) > 1e-6 else np.nan,
        "significant_ci": bool(lo > 0 or hi < 0),
    }


def ols_interaction_test(df_sub: pd.DataFrame, x1: str, x2: str, y: str) -> dict:
    sub = df_sub[[x1, x2, y]].dropna()
    z1 = (sub[x1] - sub[x1].mean()) / sub[x1].std()
    z2 = (sub[x2] - sub[x2].mean()) / sub[x2].std()
    zy = (sub[y] - sub[y].mean()) / sub[y].std()
    zint = z1 * z2
    X = np.column_stack([np.ones(len(sub)), z1.to_numpy(), z2.to_numpy(), zint.to_numpy()])
    yv = zy.to_numpy()
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    n, k = X.shape
    s2 = np.sum(resid ** 2) / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_int = beta[3] / se[3]
    p_int = 2.0 * stats.t.sf(abs(t_int), n - k)
    return {
        "x1": x1,
        "x2": x2,
        "y": y,
        "n": n,
        "b_x1": round(float(beta[1]), 3),
        "b_x2": round(float(beta[2]), 3),
        "b_interaction": round(float(beta[3]), 3),
        "t_int": round(float(t_int), 3),
        "p_int": float(p_int),
    }


def ols_quadratic_test(df_sub: pd.DataFrame, x: str, y: str) -> dict:
    sub = df_sub[[x, y]].dropna()
    z = (sub[x] - sub[x].mean()) / sub[x].std()
    zy = (sub[y] - sub[y].mean()) / sub[y].std()
    X = np.column_stack([np.ones(len(sub)), z.to_numpy(), (z ** 2).to_numpy()])
    yv = zy.to_numpy()
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    n, k = X.shape
    s2 = np.sum(resid ** 2) / (n - k)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_q = beta[2] / se[2]
    p_q = 2.0 * stats.t.sf(abs(t_q), n - k)
    return {"x": x, "y": y, "n": n, "b_lin": round(float(beta[1]), 3), "b_quad": round(float(beta[2]), 3), "p_quad": float(p_q)}


def main() -> None:
    df, meta = load_raw()
    labels = {c: (meta.column_names_to_labels.get(c, "") or "").strip() for c in meta.column_names}
    df_full = df[df["dv01"].isin([7, 9, 10])].copy()

    # Non-redundant predictor sets (excluding collinear parent sums x5, x20, x40, x11-x15, x18)
    preds_n174_fam = ["x1", "x2", "x3", "x4", "x6", "x7", "x8", "x9", "x10", "dv01", "dv05", "dv06", "dv07", "dv10", "dv16"]
    raw_fam_n174 = [f"v{i:03d}" for i in range(1, 72)] + ["dv01"]
    preds_n134_clean = [
        "x1", "x2", "x3", "x4", "x6", "x7", "x8", "x9", "x10",
        "x16", "x17", "x19", "x21", "x22", "x23.1", "x24", "x25", "x26",
        "x27", "x28", "x29", "x30",
        "x31", "x32", "x33", "x34", "x35", "x36", "x37", "x38", "x39",
        "x41", "x42", "x43", "x44", "x45", "x46", "x47", "x48", "x49", "x50", "x51", "x52", "x53",
        "x61.5", "x68", "x69", "x70", "x71", "x72",
        "dv01", "dv05", "dv10", "dv16", "dv22",
    ]

    # 1. Nested CV model comparison (zero leakage!)
    cv_rows = []
    for target in ["x11", "x15"]:
        cv_rows.extend(eval_nested_cv(df[preds_n174_fam], df[target].to_numpy(), df["dv01"].to_numpy(), "n174_family_comp", target))
        cv_rows.extend(eval_nested_cv(df[raw_fam_n174], df[target].to_numpy(), df["dv01"].to_numpy(), "n174_family_raw72", target))
        cv_rows.extend(eval_nested_cv(df_full[preds_n134_clean], df_full[target].to_numpy(), df_full["dv01"].to_numpy(), "n134_all_clean_comp", target))
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(OUT_DIR / "nested_cv_results.csv", index=False, encoding="utf-8-sig")

    # 2. Stability Selection (LASSO bootstrap 150x)
    stab_174 = stability_selection_lasso(df[preds_n174_fam], df["x11"].to_numpy(), n_boot=150)
    stab_174["label"] = stab_174["variable"].map(lambda c: labels[c][:45])
    stab_174.to_csv(OUT_DIR / "stability_selection_n174_x11.csv", index=False, encoding="utf-8-sig")

    stab_134_x11 = stability_selection_lasso(df_full[preds_n134_clean], df_full["x11"].to_numpy(), n_boot=150)
    stab_134_x11["label"] = stab_134_x11["variable"].map(lambda c: labels[c][:45])
    stab_134_x11.to_csv(OUT_DIR / "stability_selection_n134_x11.csv", index=False, encoding="utf-8-sig")

    stab_134_x15 = stability_selection_lasso(df_full[preds_n134_clean], df_full["x15"].to_numpy(), n_boot=150)
    stab_134_x15["label"] = stab_134_x15["variable"].map(lambda c: labels[c][:45])
    stab_134_x15.to_csv(OUT_DIR / "stability_selection_n134_x15.csv", index=False, encoding="utf-8-sig")

    # 3. Quadratic (nonlinear) tests on key predictors (FDR corrected)
    quad_preds = ["x5", "x6", "x7", "x8", "x9", "x10", "x21", "x22", "x23.1", "x25", "x26", "x27", "x28", "x29", "x30", "x36", "x41", "x45", "x46", "x48", "x49", "x52", "x61.5", "x68", "x72"]
    quad_rows = []
    for p in quad_preds:
        src = df if p in {"x5", "x6", "x7", "x8", "x9", "x10"} else df_full
        for y in ["x11", "x15"]:
            quad_rows.append(ols_quadratic_test(src, p, y))
    quad_df = pd.DataFrame(quad_rows)
    quad_df["q_fdr"] = bh_fdr(quad_df["p_quad"].to_numpy())
    quad_df.sort_values("p_quad").to_csv(OUT_DIR / "nonlinear_quadratic_tests.csv", index=False, encoding="utf-8-sig")

    # 4. Theoretically motivated interaction / moderation tests (FDR corrected)
    int_specs = [
        (df, "x7", "dv01", "x11"),
        (df, "x7", "dv01", "x15"),
        (df, "x5", "x7", "x11"),
        (df, "x6", "x7", "x11"),
        (df_full, "x7", "x72", "x11"),
        (df_full, "x7", "x72", "x15"),
        (df_full, "x36", "x23.1", "x11"),
        (df_full, "x36", "x23.1", "x15"),
        (df_full, "x21", "x72", "x11"),
        (df_full, "x25", "x72", "x13"),
        (df_full, "x45", "x36", "x11"),
        (df_full, "x46", "x36", "x11"),
        (df_full, "x48", "x49", "x11"),
        (df_full, "x48", "x49", "x15"),
        (df_full, "x52", "x72", "x11"),
        (df_full, "x61.5", "x36", "x15"),
    ]
    int_rows = [ols_interaction_test(src, a, b, y) for src, a, b, y in int_specs]
    int_df = pd.DataFrame(int_rows)
    int_df["q_fdr"] = bh_fdr(int_df["p_int"].to_numpy())
    int_df.sort_values("p_int").to_csv(OUT_DIR / "interaction_moderation_tests.csv", index=False, encoding="utf-8-sig")

    # 5. Bootstrap Mediation tests
    med_specs = [
        (df_full, "x7", "x36", "x11"),
        (df_full, "x5", "x36", "x11"),
        (df_full, "x6", "x36", "x11"),
        (df, "x7", "x10", "x11"),
        (df_full, "x7", "x36", "x15"),
        (df_full, "x21", "x25", "x11"),
        (df_full, "x72", "x36", "x11"),
        (df_full, "x45", "x36", "x15"),
    ]
    med_rows = [bootstrap_mediation(src, x, m, y, n_boot=1000) for src, x, m, y in med_specs]
    med_df = pd.DataFrame(med_rows)
    med_df.to_csv(OUT_DIR / "mediation_bootstrap.csv", index=False, encoding="utf-8-sig")

    # 6. Simpson's Paradox & Grade-Consistency Stress Test
    key_vars = ["x5", "x6", "x7", "x8", "x9", "x10", "x21", "x25", "x26", "x27", "x29", "x36", "x41", "x45", "x46", "x48", "x49", "x52", "x72"]
    simp_rows = []
    for v in key_vars:
        is_fam = v in {"x5", "x6", "x7", "x8", "x9", "x10"}
        src = df if is_fam else df_full
        sub = src[[v, "dv01", "x11"]].dropna()
        r_pool, p_pool = stats.spearmanr(sub[v], sub["x11"])
        ci_lo, ci_hi = bootstrap_corr_ci(sub[v].to_numpy(), sub["x11"].to_numpy(), n_boot=600)
        g_corrs = {}
        for g in sorted(sub["dv01"].unique()):
            sg = sub[sub["dv01"] == g]
            if len(sg) >= 15 and sg[v].nunique() > 1:
                g_corrs[f"r_g{int(g)}"] = round(float(stats.spearmanr(sg[v], sg["x11"]).statistic), 3)
        signs = [np.sign(val) for val in g_corrs.values() if abs(val) > 0.05]
        consistent_sign = len(set(signs)) <= 1
        # Partial correlation controlling for grade dummies
        dummies = pd.get_dummies(sub["dv01"], drop_first=True, dtype=float).to_numpy()
        X_g = np.column_stack([np.ones(len(sub)), dummies])
        rx = sub[v].to_numpy() - X_g @ np.linalg.lstsq(X_g, sub[v].to_numpy(), rcond=None)[0]
        ry = sub["x11"].to_numpy() - X_g @ np.linalg.lstsq(X_g, sub["x11"].to_numpy(), rcond=None)[0]
        r_within = float(np.corrcoef(rx, ry)[0, 1])
        simp_rows.append(
            {
                "variable": v,
                "label": labels[v][:35],
                "n": len(sub),
                "pooled_rho": round(float(r_pool), 3),
                "ci95": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
                "within_grade_r": round(r_within, 3),
                "gap_pool_vs_within": round(float(abs(r_pool) - abs(r_within)), 3),
                "same_sign_all_grades": consistent_sign,
                **g_corrs,
            }
        )
    simp_df = pd.DataFrame(simp_rows)
    simp_df.to_csv(OUT_DIR / "simpsons_paradox_and_grade_stability.csv", index=False, encoding="utf-8-sig")

    # 7. Sensitivity check: raw outliers & straightliners (case 733 + longstring>=20)
    row_q = pd.read_csv(OUT_DIR / "row_quality_metrics.csv")
    sl_cases = set(row_q[row_q["raw_max_longstring"] >= 20]["case"].tolist())
    sens_rows = []
    for subset_name, mask in [
        ("all_174", pd.Series(True, index=df.index)),
        ("excl_case733", df["case"] != 733),
        ("excl_straightliners_ge20", ~df["case"].isin(sl_cases)),
    ]:
        s = df[mask]
        for v in ["x7", "x5", "x6", "x10", "x36", "x45", "x46"]:
            sub = s[[v, "x11"]].dropna()
            r, p = stats.spearmanr(sub[v], sub["x11"])
            sens_rows.append({"sensitivity_set": subset_name, "variable": v, "n": len(sub), "spearman_r": round(float(r), 3), "p_value": float(p)})
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "sensitivity_checks.csv", index=False, encoding="utf-8-sig")

    # 8. Stress-test top unexpected cross-domain raw pairs (e.g., v021 <-> v178) & key paradoxical findings
    # Suppression check: compare pooled r vs Ridge standardized beta on n=134
    ridge_pipe = make_models()["Ridge"].fit(df_full[preds_n134_clean], df_full["x11"].to_numpy())
    ridge_coefs = dict(zip(preds_n134_clean, ridge_pipe.named_steps["m"].coef_))
    supp_rows = []
    for c in preds_n134_clean:
        sub = df_full[[c, "x11"]].dropna()
        r_biv = float(sub[c].corr(sub["x11"]))
        b_mult = float(ridge_coefs[c])
        if abs(r_biv) >= 0.15 and np.sign(r_biv) != np.sign(b_mult) and abs(b_mult) >= 0.015:
            supp_rows.append({"variable": c, "label": labels[c][:45], "bivariate_r": round(r_biv, 3), "ridge_beta": round(b_mult, 3)})
    pd.DataFrame(supp_rows).to_csv(OUT_DIR / "suppression_candidates_n134.csv", index=False, encoding="utf-8-sig")

    # Save concise summary JSON
    summary = {
        "best_models": cv_df.sort_values("cv_r2_mean", ascending=False).groupby(["dataset", "target"]).first().reset_index().to_dict("records"),
        "top_stable_n174_x11": stab_174.head(6).to_dict("records"),
        "top_stable_n134_x11": stab_134_x11.head(8).to_dict("records"),
        "top_stable_n134_x15": stab_134_x15.head(8).to_dict("records"),
        "significant_quadratics_fdr05": quad_df[quad_df["q_fdr"] < 0.05].to_dict("records"),
        "significant_interactions_p05": int_df[int_df["p_int"] < 0.05].to_dict("records"),
        "significant_interactions_fdr05": int_df[int_df["q_fdr"] < 0.05].to_dict("records"),
        "significant_mediations": med_df[med_df["significant_ci"]].to_dict("records"),
        "n_suppression_candidates": len(supp_rows),
        "n_simpson_sign_flips": int((~simp_df["same_sign_all_grades"]).sum()),
        "simpson_flips": simp_df[~simp_df["same_sign_all_grades"]][["variable", "label", "pooled_rho", "within_grade_r"]].to_dict("records"),
    }
    save_json(summary, OUT_DIR / "multivariate_summary.json")

    print("=== STAGE 6, 8, 11 MULTIVARIATE & VALIDATION COMPLETE ===")
    print("Best Nested CV models:")
    for m in summary["best_models"]:
        print(f"  {m['dataset']:20s} | {m['target']} | {m['model']:12s} | CV R2={m['cv_r2_mean']:.3f} ± {m['cv_r2_std']:.3f} | LOGO R2={m['logo_r2_mean']}")
    print("Top stable LASSO predictors (n=134 -> x11):")
    for r in summary["top_stable_n134_x11"][:6]:
        print(f"  {r['variable']:6s} prob={r['selection_prob']:.3f} coef={r['mean_std_coef']:+.3f} | {r['label']}")
    print(f"Significant quadratics (FDR<0.05): {len(summary['significant_quadratics_fdr05'])}")
    print(f"Interactions (unadj p<0.05 / FDR<0.05): {len(summary['significant_interactions_p05'])} / {len(summary['significant_interactions_fdr05'])}")
    print(f"Significant mediations (95% boot CI): {len(summary['significant_mediations'])}")
    print(f"Suppression candidates: {len(supp_rows)} | Sign-inconsistent across grades: {summary['n_simpson_sign_flips']}")


if __name__ == "__main__":
    main()
