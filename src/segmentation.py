"""Core Unsupervised Customer Segmentation ML pipeline.

Implements:
1. IQR-based outlier detection and removal
2. Feature standardization (StandardScaler)
3. Elbow Method & Silhouette validation for optimal cluster count (k)
4. K-Means Clustering & Hierarchical (Agglomerative Ward) Clustering
5. Cluster profiling, business persona labeling, and inference helpers
6. Reusable visualization generators
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


sns.set_theme(style="whitegrid", palette="Set2")


@dataclass
class OutlierRemovalResult:
    """Container for IQR outlier detection outputs."""

    cleaned_df: pd.DataFrame
    outliers_df: pd.DataFrame
    summary_df: pd.DataFrame
    raw_count: int
    cleaned_count: int
    removed_count: int


@dataclass
class ElbowAnalysisResult:
    """Container for Elbow Method and Silhouette sweep results."""

    metrics_df: pd.DataFrame
    optimal_k_elbow: int
    optimal_k_silhouette: int


@dataclass
class ClusteringResult:
    """Container for trained K-Means and Hierarchical clustering models."""

    kmeans_model: KMeans
    hierarchical_model: AgglomerativeClustering
    linkage_matrix: np.ndarray
    kmeans_labels: np.ndarray
    hierarchical_labels: np.ndarray
    hierarchical_centroids_scaled: np.ndarray
    metrics: dict[str, float]


def detect_and_remove_outliers_iqr(
    df: pd.DataFrame,
    features: list[str],
    multiplier: float = 1.5,
) -> OutlierRemovalResult:
    """Detect and remove outliers using the Interquartile Range (IQR) rule.

    A row is flagged as an outlier if any selected feature falls outside
    [Q1 - multiplier * IQR, Q3 + multiplier * IQR].
    """
    if not features:
        raise ValueError("At least one numeric feature is required for IQR detection.")

    combined_outlier_mask = pd.Series(False, index=df.index)
    summary_rows: list[dict[str, Any]] = []

    for col in features:
        series = df[col].astype(float)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr

        col_mask = (series < lower) | (series > upper)
        combined_outlier_mask |= col_mask

        summary_rows.append(
            {
                "Feature": col,
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "IQR": round(iqr, 2),
                "Lower_Bound": round(lower, 2),
                "Upper_Bound": round(upper, 2),
                "Outliers_Count": int(col_mask.sum()),
            }
        )

    cleaned_df = df.loc[~combined_outlier_mask].reset_index(drop=True)
    outliers_df = df.loc[combined_outlier_mask].reset_index(drop=True)
    summary_df = pd.DataFrame(summary_rows)

    return OutlierRemovalResult(
        cleaned_df=cleaned_df,
        outliers_df=outliers_df,
        summary_df=summary_df,
        raw_count=len(df),
        cleaned_count=len(cleaned_df),
        removed_count=int(combined_outlier_mask.sum()),
    )


def scale_features(
    df: pd.DataFrame,
    features: list[str],
) -> tuple[np.ndarray, StandardScaler]:
    """Standardize selected features to zero mean and unit variance."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[features].to_numpy(dtype=float))
    return scaled, scaler


def _find_elbow_k(k_values: list[int], wcss_values: list[float]) -> int:
    """Find elbow point using max perpendicular distance to the chord line (for k >= 2)."""
    pairs = [(k, w) for k, w in zip(k_values, wcss_values) if k >= 2]
    if len(pairs) < 3:
        return pairs[0][0] if pairs else k_values[0]

    x = np.array([p[0] for p in pairs], dtype=float)
    y = np.array([p[1] for p in pairs], dtype=float)

    # Normalize coordinates to [0, 1] so x and WCSS scales are comparable
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-12)

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    if line_len < 1e-12:
        return int(x[0])

    distances = [
        abs(line_vec[0] * (yi - p1[1]) - line_vec[1] * (xi - p1[0])) / line_len
        for xi, yi in zip(x_norm, y_norm)
    ]
    best_idx = int(np.argmax(distances))
    return int(x[best_idx])


def compute_elbow_and_silhouette(
    X_scaled: np.ndarray,
    k_min: int = 1,
    k_max: int = 10,
    random_state: int = 42,
) -> ElbowAnalysisResult:
    """Sweep k from k_min to k_max and compute WCSS (Elbow) and Silhouette scores."""
    max_feasible = min(k_max, len(X_scaled) - 1)
    rows: list[dict[str, Any]] = []

    for k in range(k_min, max_feasible + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        wcss = float(km.inertia_)
        sil = float(silhouette_score(X_scaled, labels)) if k >= 2 else np.nan
        rows.append({"k": k, "WCSS": wcss, "Silhouette_Score": sil})

    metrics_df = pd.DataFrame(rows)
    optimal_k_elbow = _find_elbow_k(
        metrics_df["k"].tolist(), metrics_df["WCSS"].tolist()
    )

    valid_sil = metrics_df.dropna(subset=["Silhouette_Score"])
    optimal_k_sil = (
        int(valid_sil.loc[valid_sil["Silhouette_Score"].idxmax(), "k"])
        if not valid_sil.empty
        else optimal_k_elbow
    )

    return ElbowAnalysisResult(
        metrics_df=metrics_df,
        optimal_k_elbow=optimal_k_elbow,
        optimal_k_silhouette=optimal_k_sil,
    )


def fit_clustering_models(
    X_scaled: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> ClusteringResult:
    """Fit K-Means and Hierarchical (Ward) clustering models and evaluate both."""
    kmeans_model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=random_state,
    )
    kmeans_labels = kmeans_model.fit_predict(X_scaled)

    hierarchical_model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="euclidean",
        linkage="ward",
    )
    hierarchical_labels = hierarchical_model.fit_predict(X_scaled)
    linkage_matrix = linkage(X_scaled, method="ward")

    # Compute Hierarchical centroids in scaled space for out-of-sample inference
    hierarchical_centroids_scaled = np.vstack(
        [
            X_scaled[hierarchical_labels == c].mean(axis=0)
            for c in range(n_clusters)
        ]
    )

    metrics = {
        "kmeans_inertia": float(kmeans_model.inertia_),
        "kmeans_silhouette": float(silhouette_score(X_scaled, kmeans_labels)),
        "kmeans_calinski_harabasz": float(calinski_harabasz_score(X_scaled, kmeans_labels)),
        "kmeans_davies_bouldin": float(davies_bouldin_score(X_scaled, kmeans_labels)),
        "hierarchical_silhouette": float(silhouette_score(X_scaled, hierarchical_labels)),
        "hierarchical_calinski_harabasz": float(
            calinski_harabasz_score(X_scaled, hierarchical_labels)
        ),
        "hierarchical_davies_bouldin": float(
            davies_bouldin_score(X_scaled, hierarchical_labels)
        ),
        "kmeans_vs_hierarchical_ari": float(
            adjusted_rand_score(kmeans_labels, hierarchical_labels)
        ),
    }

    return ClusteringResult(
        kmeans_model=kmeans_model,
        hierarchical_model=hierarchical_model,
        linkage_matrix=linkage_matrix,
        kmeans_labels=kmeans_labels,
        hierarchical_labels=hierarchical_labels,
        hierarchical_centroids_scaled=hierarchical_centroids_scaled,
        metrics=metrics,
    )


def _infer_persona(row: pd.Series, global_means: pd.Series) -> tuple[str, str]:
    """Derive a descriptive persona name and marketing action from cluster means."""
    inc = row.get("Annual_Income_k", 0.0)
    spend = row.get("Spending_Score", 0.0)
    age = row.get("Age", 0.0)
    inc_mean = global_means.get("Annual_Income_k", inc)
    spend_mean = global_means.get("Spending_Score", spend)
    age_mean = global_means.get("Age", age)

    if "Annual_Income_k" in row and "Spending_Score" in row:
        if inc >= inc_mean * 1.15 and spend >= spend_mean * 1.15:
            return (
                "VIP High-Value Loyalists",
                "Offer exclusive loyalty perks, early access, and premium bundles.",
            )
        if inc >= inc_mean * 1.15 and spend <= spend_mean * 0.85:
            return (
                "Affluent Careful Spenders",
                "Target with quality-focused messaging, ROI value, and personalized recommendations.",
            )
        if inc <= inc_mean * 0.85 and spend >= spend_mean * 1.15:
            return (
                "Young Trendsetters",
                "Engage via social campaigns, flash sales, and flexible payment options.",
            )
        if inc <= inc_mean * 0.85 and spend <= spend_mean * 0.85:
            return (
                "Budget-Conscious Shoppers",
                "Promote discount vouchers, seasonal deals, and value packs.",
            )
        if age < age_mean * 0.85:
            return (
                "Rising Young Professionals",
                "Nurture with membership tiers and cross-sell lifestyle upgrades.",
            )
        return (
            "Balanced Mainstream Shoppers",
            "Maintain retention via periodic promotions and tailored product digests.",
        )

    return (
        f"Segment {int(row.name)}",
        "Analyze top differentiating features for targeted campaigns.",
    )


def profile_clusters(
    df_clean: pd.DataFrame,
    labels: np.ndarray,
    features: list[str],
    cluster_col: str = "Cluster",
) -> tuple[pd.DataFrame, dict[int, dict[str, str]]]:
    """Compute per-cluster summary statistics and assign business personas."""
    tagged = df_clean.copy()
    tagged[cluster_col] = labels

    global_means = df_clean[features].mean()
    profile = tagged.groupby(cluster_col)[features].mean().round(2)
    counts = tagged[cluster_col].value_counts().sort_index()
    profile.insert(0, "Customer_Count", counts)
    profile.insert(1, "Share_Pct", (counts / len(tagged) * 100).round(1))

    personas: dict[int, dict[str, str]] = {}
    persona_names: list[str] = []
    strategies: list[str] = []

    used_names: dict[str, int] = {}
    for cid, row in profile.iterrows():
        name, strategy = _infer_persona(row, global_means)
        if name in used_names:
            used_names[name] += 1
            name = f"{name} ({used_names[name]})"
        else:
            used_names[name] = 1
        personas[int(cid)] = {"persona": name, "strategy": strategy}
        persona_names.append(name)
        strategies.append(strategy)

    profile.insert(2, "Persona", persona_names)
    profile["Marketing_Strategy"] = strategies
    return profile.reset_index(), personas


def predict_customer_segment(
    customer_input: dict[str, float],
    features: list[str],
    scaler: StandardScaler,
    kmeans_model: KMeans,
    hierarchical_centroids_scaled: np.ndarray,
    personas: dict[int, dict[str, str]],
) -> dict[str, Any]:
    """Predict K-Means and nearest Hierarchical cluster for a single customer."""
    vector = np.array([[float(customer_input[f]) for f in features]], dtype=float)
    vector_scaled = scaler.transform(vector)

    km_cluster = int(kmeans_model.predict(vector_scaled)[0])
    km_dist = float(np.linalg.norm(vector_scaled[0] - kmeans_model.cluster_centers_[km_cluster]))

    h_dists = np.linalg.norm(hierarchical_centroids_scaled - vector_scaled[0], axis=1)
    h_cluster = int(np.argmin(h_dists))

    persona_info = personas.get(km_cluster, {"persona": f"Cluster {km_cluster}", "strategy": ""})
    return {
        "kmeans_cluster": km_cluster,
        "kmeans_distance_scaled": round(km_dist, 4),
        "hierarchical_cluster": h_cluster,
        "hierarchical_distance_scaled": round(float(h_dists[h_cluster]), 4),
        "persona": persona_info["persona"],
        "marketing_strategy": persona_info["strategy"],
    }


def save_artifacts(
    models_dir: str | Path,
    scaler: StandardScaler,
    clustering_result: ClusteringResult,
    features: list[str],
    personas: dict[int, dict[str, str]],
    elbow_result: ElbowAnalysisResult,
    outlier_result: OutlierRemovalResult,
) -> Path:
    """Persist trained models, scaler, centroids, and metadata to disk."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(scaler, out_dir / "scaler.joblib")
    joblib.dump(clustering_result.kmeans_model, out_dir / "kmeans_model.joblib")
    joblib.dump(
        clustering_result.hierarchical_centroids_scaled,
        out_dir / "hierarchical_centroids.joblib",
    )

    metadata = {
        "features": features,
        "n_clusters": int(clustering_result.kmeans_model.n_clusters),
        "optimal_k_elbow": int(elbow_result.optimal_k_elbow),
        "optimal_k_silhouette": int(elbow_result.optimal_k_silhouette),
        "raw_rows": outlier_result.raw_count,
        "cleaned_rows": outlier_result.cleaned_count,
        "removed_outliers": outlier_result.removed_count,
        "metrics": clustering_result.metrics,
        "personas": {str(k): v for k, v in personas.items()},
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return meta_path


def load_artifacts(models_dir: str | Path) -> dict[str, Any]:
    """Load persisted scaler, models, centroids, and metadata."""
    base = Path(models_dir)
    metadata = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    metadata["personas"] = {int(k): v for k, v in metadata["personas"].items()}
    return {
        "scaler": joblib.load(base / "scaler.joblib"),
        "kmeans_model": joblib.load(base / "kmeans_model.joblib"),
        "hierarchical_centroids": joblib.load(base / "hierarchical_centroids.joblib"),
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Visualization helpers (shared between offline training and Streamlit UI)
# ---------------------------------------------------------------------------

def plot_outlier_boxplots(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    features: list[str],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot side-by-side boxplots comparing feature distributions before & after IQR."""
    n = len(features)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 7.2))
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for idx, feat in enumerate(features):
        sns.boxplot(y=raw_df[feat], ax=axes[0, idx], color="#e07a5f")
        axes[0, idx].set_title(f"{feat}\n(Before IQR)", fontsize=10, fontweight="bold")
        axes[0, idx].set_ylabel("")

        sns.boxplot(y=clean_df[feat], ax=axes[1, idx], color="#3d9970")
        axes[1, idx].set_title(f"{feat}\n(After IQR)", fontsize=10, fontweight="bold")
        axes[1, idx].set_ylabel("")

    fig.suptitle("Outlier Detection & Removal via IQR (1.5 × IQR Rule)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_elbow_and_silhouette(
    elbow_result: ElbowAnalysisResult,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot the Elbow curve (WCSS vs k) and Silhouette score curve."""
    df_m = elbow_result.metrics_df
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    ax1.plot(df_m["k"], df_m["WCSS"], marker="o", linewidth=2.4, color="#1f77b4")
    ax1.axvline(
        elbow_result.optimal_k_elbow,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Elbow Optimal k = {elbow_result.optimal_k_elbow}",
    )
    ax1.set_title("Elbow Method (WCSS vs Number of Clusters)", fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax1.set_xticks(df_m["k"])
    ax1.legend()

    sil_df = df_m.dropna(subset=["Silhouette_Score"])
    ax2.plot(
        sil_df["k"],
        sil_df["Silhouette_Score"],
        marker="s",
        linewidth=2.4,
        color="#2ca02c",
    )
    ax2.axvline(
        elbow_result.optimal_k_silhouette,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Peak Silhouette k = {elbow_result.optimal_k_silhouette}",
    )
    ax2.set_title("Silhouette Score Validation", fontweight="bold")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_xticks(sil_df["k"])
    ax2.legend()

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    n_clusters: int,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a truncated Ward-linkage dendrogram with the cluster cut threshold."""
    fig, ax = plt.subplots(figsize=(12, 5.2))
    # Cut height halfway between the (n_clusters-1)-th and n_clusters-th last merges
    if len(linkage_matrix) >= n_clusters and n_clusters >= 2:
        cut_height = float(
            0.5 * (linkage_matrix[-n_clusters, 2] + linkage_matrix[-(n_clusters - 1), 2])
        )
    else:
        cut_height = float(linkage_matrix[-1, 2]) * 0.5

    dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=45.0,
        leaf_font_size=9.0,
        color_threshold=cut_height,
        ax=ax,
    )
    ax.axhline(
        y=cut_height,
        color="#d62728",
        linestyle="--",
        linewidth=1.6,
        label=f"Cut for k={n_clusters} clusters (height={cut_height:.2f})",
    )
    ax.set_title("Hierarchical Clustering Dendrogram (Ward Linkage, Last 30 Merges)", fontweight="bold")
    ax.set_xlabel("Cluster / Sample Index (Cluster Size in Parentheses)")
    ax.set_ylabel("Euclidean Distance (Ward)")
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_cluster_comparison(
    df_clean: pd.DataFrame,
    X_scaled: np.ndarray,
    clustering_result: ClusteringResult,
    features: list[str],
    scaler: StandardScaler,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Compare K-Means and Hierarchical clusters side-by-side (Income vs Spending or PCA)."""
    use_direct_axes = "Annual_Income_k" in features and "Spending_Score" in features
    if use_direct_axes:
        x_vals = df_clean["Annual_Income_k"].to_numpy()
        y_vals = df_clean["Spending_Score"].to_numpy()
        x_label = "Annual Income (k$)"
        y_label = "Spending Score (1–100)"
        centers_orig = scaler.inverse_transform(clustering_result.kmeans_model.cluster_centers_)
        ix = features.index("Annual_Income_k")
        iy = features.index("Spending_Score")
        cx, cy = centers_orig[:, ix], centers_orig[:, iy]
    else:
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_scaled)
        x_vals, y_vals = coords[:, 0], coords[:, 1]
        x_label = f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)"
        y_label = f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)"
        centers_pca = pca.transform(clustering_result.kmeans_model.cluster_centers_)
        cx, cy = centers_pca[:, 0], centers_pca[:, 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    palette = sns.color_palette("Set2", n_colors=clustering_result.kmeans_model.n_clusters)

    sns.scatterplot(
        x=x_vals,
        y=y_vals,
        hue=clustering_result.kmeans_labels,
        palette=palette,
        s=65,
        alpha=0.88,
        edgecolor="black",
        linewidth=0.4,
        ax=ax1,
    )
    ax1.scatter(cx, cy, c="black", marker="X", s=190, label="K-Means Centroids", zorder=5)
    ax1.set_title(
        f"K-Means Clustering (Silhouette = {clustering_result.metrics['kmeans_silhouette']:.3f})",
        fontweight="bold",
    )
    ax1.set_xlabel(x_label)
    ax1.set_ylabel(y_label)
    ax1.legend(title="Cluster", loc="center left", framealpha=0.92)

    sns.scatterplot(
        x=x_vals,
        y=y_vals,
        hue=clustering_result.hierarchical_labels,
        palette=palette,
        s=65,
        alpha=0.88,
        edgecolor="black",
        linewidth=0.4,
        ax=ax2,
    )
    ax2.set_title(
        f"Hierarchical Clustering — Ward (Silhouette = {clustering_result.metrics['hierarchical_silhouette']:.3f})",
        fontweight="bold",
    )
    ax2.set_xlabel(x_label)
    ax2.set_ylabel(y_label)
    ax2.legend(title="Cluster", loc="center left", framealpha=0.92)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_cluster_profiles(
    profile_df: pd.DataFrame,
    features: list[str],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a normalized heatmap of cluster feature means."""
    means = profile_df.set_index("Persona")[features]
    # Min-max normalize columns to [0, 1] for visual comparison across different units
    normalized = (means - means.min()) / (means.max() - means.min() + 1e-12)

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.heatmap(
        normalized,
        annot=means.round(1),
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.6,
        cbar_kws={"label": "Relative Feature Intensity (Min-Max Normalized)"},
        ax=ax,
    )
    ax.set_title("Customer Segment Profiles (Mean Attribute Values)", fontweight="bold")
    ax.set_ylabel("Customer Persona")
    ax.set_xlabel("Attributes")
    ax.tick_params(axis="x", rotation=20)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
