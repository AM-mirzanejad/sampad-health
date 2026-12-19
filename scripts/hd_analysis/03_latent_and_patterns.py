"""Stage 7 & 9-10: Latent structure, Horn's parallel analysis, psychometrics, network, clustering, anomalies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.covariance import GraphicalLassoCV, LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text

from common import (
    OUT_DIR,
    OUTCOME_COLS,
    RAW_GHQ_COLS,
    cronbach_alpha,
    load_raw,
    save_json,
)


def horns_parallel_analysis(X: np.ndarray, n_iter: int = 100, seed: int = 42) -> tuple[np.ndarray, np.ndarray, int]:
    """Compare observed PCA eigenvalues against 95th percentile of random Gaussian eigenvalues."""
    rng = np.random.default_rng(seed)
    n, p = X.shape
    Xs = StandardScaler().fit_transform(X)
    obs = PCA().fit(Xs).explained_variance_
    rand_eigs = np.empty((n_iter, min(n, p)))
    for i in range(n_iter):
        Xr = rng.standard_normal((n, p))
        Xr = StandardScaler().fit_transform(Xr)
        rand_eigs[i] = PCA().fit(Xr).explained_variance_
    p95 = np.percentile(rand_eigs, 95, axis=0)
    n_retain = int(np.sum(obs[: len(p95)] > p95))
    return obs, p95, n_retain


def main() -> None:
    df, meta = load_raw()
    labels = {c: (meta.column_names_to_labels.get(c, "") or "").strip() for c in meta.column_names}
    df_full = df[df["dv01"].isin([7, 9, 10])].copy()

    # ---------------------------------------------------------
    # 1. Horn's Parallel Analysis & PCA effective dimensionality
    # ---------------------------------------------------------
    core_x_n134 = [
        "x1", "x2", "x3", "x4", "x6", "x7", "x8", "x9", "x10",
        "x12", "x13", "x14", "x15",
        "x16", "x17", "x19", "x21", "x22", "x23.1", "x24", "x25", "x26",
        "x27", "x28", "x29", "x30",
        "x31", "x32", "x33", "x34", "x35", "x36", "x37", "x38", "x39", "x40",
        "x41", "x42", "x43", "x44", "x45", "x46", "x47", "x48", "x49", "x50", "x51", "x52", "x53",
        "x68", "x71", "x72",
    ]
    X134_df = df_full[core_x_n134].copy()
    # Median impute minimal missing (1-2 values) purely for PCA/network
    X134_imp = X134_df.fillna(X134_df.median())
    obs_eigs, p95_eigs, n_retain_x = horns_parallel_analysis(X134_imp.to_numpy(), n_iter=80)
    Xs = StandardScaler().fit_transform(X134_imp.to_numpy())
    pca = PCA().fit(Xs)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n_var80 = int(np.searchsorted(cum_var, 0.80) + 1)
    n_var90 = int(np.searchsorted(cum_var, 0.90) + 1)

    # Save PCA loadings for top 5 components
    load_df = pd.DataFrame(
        pca.components_[:5].T,
        index=core_x_n134,
        columns=[f"PC{i+1}" for i in range(5)],
    )
    load_df["label"] = [labels[c][:55] for c in core_x_n134]
    load_df.round(3).to_csv(OUT_DIR / "pca_loadings_composites_n134.csv", encoding="utf-8-sig")

    # Horn's parallel analysis on RAW GHQ-27 (n=174, median imputed 1-5 missing)
    ghq_imp = df[RAW_GHQ_COLS].fillna(df[RAW_GHQ_COLS].median())
    obs_ghq, p95_ghq, n_retain_ghq = horns_parallel_analysis(ghq_imp.to_numpy(), n_iter=100)

    # Horn's parallel analysis on RAW non-teacher items (exclude v331-v354 high missingness) on n=134
    raw_n134_cols = [c for c in meta.column_names if c.startswith("v") and df_full[c].notna().mean() >= 0.90]
    raw_n134_imp = df_full[raw_n134_cols].fillna(df_full[raw_n134_cols].median())
    obs_raw, p95_raw, n_retain_raw = horns_parallel_analysis(raw_n134_imp.to_numpy(), n_iter=50)
    pca_raw = PCA().fit(StandardScaler().fit_transform(raw_n134_imp.to_numpy()))
    cum_raw = np.cumsum(pca_raw.explained_variance_ratio_)

    # ---------------------------------------------------------
    # 2. GHQ-27 Psychometrics & item-total diagnostics
    # ---------------------------------------------------------
    ghq_subscales = {
        "GHQ_Total_27": RAW_GHQ_COLS,
        "Somatic_6_x12": [f"v0{i}" for i in range(72, 78)],
        "Anxiety_7_x13": [f"v0{i}" for i in range(78, 85)],
        "Social_6_x14": ["v085", "v087", "v088", "v089", "v090", "v091"],
        "Depression_7_with_v094": [f"v0{i}" for i in range(92, 99)],
        "Depression_6_x15_excl_v094": ["v092", "v093", "v095", "v096", "v097", "v098"],
    }
    psy_rows = []
    for name, items in ghq_subscales.items():
        a, n_lw = cronbach_alpha(df[items])
        # Corrected item-total min/max and alpha-if-deleted for weakest item
        clean = df[items].dropna()
        tot = clean.sum(axis=1)
        citc = {}
        a_del = {}
        for it in items:
            citc[it] = float(clean[it].corr(tot - clean[it]))
            a_d, _ = cronbach_alpha(clean.drop(columns=[it]))
            a_del[it] = a_d
        weakest = min(citc, key=citc.get)
        psy_rows.append(
            {
                "scale": name,
                "k_items": len(items),
                "listwise_n": n_lw,
                "cronbach_alpha": round(a, 3),
                "min_citc": round(citc[weakest], 3),
                "weakest_item": weakest,
                "alpha_if_weakest_deleted": round(a_del[weakest], 3),
            }
        )
    # Detailed item diagnostic for GHQ-27
    ghq_clean = df[RAW_GHQ_COLS].dropna()
    ghq_tot = ghq_clean.sum(axis=1)
    ghq_item_rows = []
    for it in RAW_GHQ_COLS:
        citc = float(ghq_clean[it].corr(ghq_tot - ghq_clean[it]))
        a_d, _ = cronbach_alpha(ghq_clean.drop(columns=[it]))
        ghq_item_rows.append(
            {
                "item": it,
                "label": labels[it],
                "mean": round(float(df[it].mean()), 3),
                "std": round(float(df[it].std()), 3),
                "citc_ghq27": round(citc, 3),
                "alpha_if_deleted": round(a_d, 3),
            }
        )
    pd.DataFrame(ghq_item_rows).to_csv(OUT_DIR / "ghq27_item_diagnostics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(psy_rows).to_csv(OUT_DIR / "ghq27_reliability_summary.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------
    # 3. Regularized Partial Correlation Network (n=134)
    # ---------------------------------------------------------
    net_vars = [
        "x1", "x2", "x3", "x4", "x6", "x7", "x8", "x9", "x10",
        "x12", "x13", "x14", "x15",
        "x16", "x17", "x19", "x21", "x22", "x23.1", "x25", "x26",
        "x27", "x28", "x29", "x30",
        "x36", "x40", "x41", "x45", "x46", "x48", "x49", "x50", "x51", "x52", "x72",
    ]
    X_net = df_full[net_vars].fillna(df_full[net_vars].median())
    X_net_s = StandardScaler().fit_transform(X_net.to_numpy())
    # GraphicalLassoCV sparse precision matrix
    gl = GraphicalLassoCV(cv=5, max_iter=300, n_jobs=1).fit(X_net_s)
    prec = gl.precision_
    d = np.sqrt(np.diag(prec))
    pcor = -prec / np.outer(d, d)
    np.fill_diagonal(pcor, 0.0)

    # Bootstrap edge stability (100 resamples using fixed alpha from gl.alpha_)
    from sklearn.covariance import GraphicalLasso
    rng = np.random.default_rng(42)
    n_boot = 100
    p_n = len(net_vars)
    nonzero_counts = np.zeros((p_n, p_n))
    for _ in range(n_boot):
        idx = rng.integers(0, len(X_net_s), size=len(X_net_s))
        try:
            glb = GraphicalLasso(alpha=gl.alpha_, max_iter=200).fit(X_net_s[idx])
            pb = glb.precision_
            db = np.sqrt(np.diag(pb))
            pcb = -pb / np.outer(db, db)
            np.fill_diagonal(pcb, 0.0)
            nonzero_counts += (np.abs(pcb) > 1e-3).astype(float)
        except Exception:
            continue
    edge_stability = nonzero_counts / n_boot

    edges = []
    for i in range(p_n):
        for j in range(i + 1, p_n):
            if abs(pcor[i, j]) > 1e-3:
                edges.append(
                    {
                        "node1": net_vars[i],
                        "node2": net_vars[j],
                        "label1": labels[net_vars[i]][:35],
                        "label2": labels[net_vars[j]][:35],
                        "partial_corr": round(float(pcor[i, j]), 4),
                        "boot_inclusion_prob": round(float(edge_stability[i, j]), 2),
                    }
                )
    edges_df = pd.DataFrame(edges).sort_values("partial_corr", key=np.abs, ascending=False)
    edges_df.to_csv(OUT_DIR / "network_edges_glasso.csv", index=False, encoding="utf-8-sig")

    strength = np.sum(np.abs(pcor), axis=1)
    cent_df = pd.DataFrame(
        {
            "node": net_vars,
            "label": [labels[c][:45] for c in net_vars],
            "strength": np.round(strength, 3),
            "degree": np.sum(np.abs(pcor) > 1e-3, axis=1),
        }
    ).sort_values("strength", ascending=False)
    cent_df.to_csv(OUT_DIR / "network_centrality.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------
    # 4. Person-Centered Clustering (GMM/LPA) on GHQ 4 dims (n=174)
    # ---------------------------------------------------------
    ghq4 = ["x12", "x13", "x14", "x15"]
    X_g = StandardScaler().fit_transform(df[ghq4].to_numpy())
    gmm_rows = []
    best_bic = float("inf")
    best_k = 2
    best_labels = None
    best_gmm = None
    for k in range(2, 7):
        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=20, random_state=42).fit(X_g)
        lbls = gmm.predict(X_g)
        probs = gmm.predict_proba(X_g)
        # Normalized entropy (closer to 1 = sharper class separation)
        eps = 1e-12
        ent = -np.sum(probs * np.log(probs + eps)) / (len(X_g) * np.log(k))
        norm_ent = 1.0 - ent
        sil = silhouette_score(X_g, lbls)
        gmm_rows.append(
            {
                "k": k,
                "bic": round(float(gmm.bic(X_g)), 2),
                "aic": round(float(gmm.aic(X_g)), 2),
                "silhouette": round(float(sil), 3),
                "entropy": round(float(norm_ent), 3),
                "min_cluster_n": int(np.bincount(lbls).min()),
            }
        )
        if gmm.bic(X_g) < best_bic:
            best_bic = gmm.bic(X_g)
            best_k = k
            best_labels = lbls
            best_gmm = gmm
    pd.DataFrame(gmm_rows).to_csv(OUT_DIR / "gmm_lpa_model_selection.csv", index=False, encoding="utf-8-sig")

    # Also compare best_k GMM vs k=3 interpretable Ward hierarchical clustering
    ward_Z = linkage(X_g, method="ward")
    ward_lbls = fcluster(ward_Z, t=best_k, criterion="maxclust") - 1
    ari_gmm_ward = float(adjusted_rand_score(best_labels, ward_lbls))

    # Build profile table for k=3 (always interpretable) AND best_k
    for tag, k_use in [("k3", 3), (f"best_k{best_k}", best_k)]:
        gmm_u = GaussianMixture(n_components=k_use, covariance_type="full", n_init=20, random_state=42).fit(X_g)
        lu = gmm_u.predict(X_g)
        prof = df[["dv01", "dv05", "x11", "x12", "x13", "x14", "x15", "x5", "x6", "x7", "x10", "x36"]].copy()
        prof["cluster"] = lu
        # Sort clusters from highest x11 (healthiest) to lowest x11 (highest risk)
        order = prof.groupby("cluster")["x11"].mean().sort_values(ascending=False).index.tolist()
        remap = {old: new for new, old in enumerate(order)}
        prof["cluster"] = prof["cluster"].map(remap)
        summary_prof = prof.groupby("cluster").agg(
            n=("x11", "count"),
            x11_mean=("x11", "mean"),
            x12_somatic=("x12", "mean"),
            x13_anxiety=("x13", "mean"),
            x14_social=("x14", "mean"),
            x15_notdep=("x15", "mean"),
            x7_fairness=("x7", "mean"),
            x5_order=("x5", "mean"),
            x6_honesty=("x6", "mean"),
            x36_selfesteem=("x36", "mean"),
            pct_g7=("dv01", lambda s: 100 * (s == 7).mean()),
            pct_g9=("dv01", lambda s: 100 * (s == 9).mean()),
            pct_g10=("dv01", lambda s: 100 * (s == 10).mean()),
            pct_g11=("dv01", lambda s: 100 * (s == 11).mean()),
        ).round(2)
        summary_prof.to_csv(OUT_DIR / f"lpa_profiles_{tag}.csv", encoding="utf-8-sig")

    # ---------------------------------------------------------
    # 5. Anomaly Detection (IsolationForest) on composite space (n=134)
    # ---------------------------------------------------------
    anom_vars = ["x5", "x6", "x7", "x10", "x11", "x12", "x13", "x14", "x15", "x21", "x25", "x36", "x45", "x46", "x48", "x49", "x72"]
    X_a = StandardScaler().fit_transform(df_full[anom_vars].fillna(df_full[anom_vars].median()))
    iso = IsolationForest(contamination=0.05, random_state=42).fit(X_a)
    scores = iso.decision_function(X_a)
    flags = iso.predict(X_a) == -1
    anom_df = df_full.loc[flags, ["case", "dv01", "dv05", "x11", "x15", "x7", "x5", "x36", "x45", "x46", "x72"]].copy()
    anom_df["iso_score"] = np.round(scores[flags], 4)
    anom_df.sort_values("iso_score").to_csv(OUT_DIR / "anomaly_students_n134.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------
    # 6. Interpretable Decision Tree Rules for x11 (n=134)
    # ---------------------------------------------------------
    rule_vars = ["x1", "x2", "x3", "x4", "x6", "x7", "x8", "x9", "x10", "x16", "x17", "x19", "x21", "x22", "x23.1", "x25", "x26", "x36", "x40", "x41", "x45", "x46", "x48", "x49", "x52", "x72", "dv01"]
    Xr = df_full[rule_vars].fillna(df_full[rule_vars].median())
    yr = df_full["x11"].to_numpy()
    dt = DecisionTreeRegressor(max_depth=3, min_samples_leaf=12, random_state=42).fit(Xr, yr)
    tree_txt = export_text(dt, feature_names=rule_vars, decimals=2)
    (OUT_DIR / "decision_tree_rules_x11.txt").write_text(tree_txt, encoding="utf-8")

    summary = {
        "horns_pa_composites_n134": {
            "n_vars": len(core_x_n134),
            "n_retain_factors": n_retain_x,
            "n_pcs_80pct_var": n_var80,
            "n_pcs_90pct_var": n_var90,
            "top5_explained_var_pct": [round(100 * float(v), 2) for v in pca.explained_variance_ratio_[:5]],
        },
        "horns_pa_ghq27_n174": {
            "n_vars": len(RAW_GHQ_COLS),
            "n_retain_factors": n_retain_ghq,
            "top6_obs_eigs": [round(float(v), 2) for v in obs_ghq[:6]],
            "top6_p95_eigs": [round(float(v), 2) for v in p95_ghq[:6]],
        },
        "horns_pa_raw_n134": {
            "n_vars": len(raw_n134_cols),
            "n_retain_factors": n_retain_raw,
            "n_pcs_80pct_var": int(np.searchsorted(cum_raw, 0.80) + 1),
            "top5_explained_var_pct": [round(100 * float(v), 2) for v in pca_raw.explained_variance_ratio_[:5]],
        },
        "network_glasso": {
            "n_nodes": p_n,
            "n_edges_nonzero": len(edges_df),
            "alpha_cv": round(float(gl.alpha_), 4),
            "n_edges_boot_ge070": int((edges_df["boot_inclusion_prob"] >= 0.70).sum()),
            "top5_central_nodes": cent_df.head(5)[["node", "strength", "degree"]].to_dict("records"),
        },
        "gmm_lpa": {
            "best_k_by_bic": best_k,
            "ari_gmm_vs_ward_best_k": round(ari_gmm_ward, 3),
            "models": gmm_rows,
        },
        "n_anomalies_flagged_5pct": int(flags.sum()),
    }
    save_json(summary, OUT_DIR / "latent_summary.json")

    print("=== STAGE 7-10 LATENT & PATTERN DISCOVERY COMPLETE ===")
    print("Parallel analysis (composites n=134):", summary["horns_pa_composites_n134"])
    print("Parallel analysis (GHQ-27 n=174):", summary["horns_pa_ghq27_n174"])
    print("Parallel analysis (raw n=134):", summary["horns_pa_raw_n134"])
    print("Network GLasso:", summary["network_glasso"])
    print("GMM/LPA best k:", best_k, "| ARI vs Ward:", round(ari_gmm_ward, 3))
    print("Decision Tree (depth=3) rules for x11:\n" + tree_txt)


if __name__ == "__main__":
    main()
