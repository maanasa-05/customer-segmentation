"""End-to-end training & artifact export script for Customer Segmentation."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt

from src.data_generator import CLUSTERING_FEATURES, generate_customer_dataset
from src.segmentation import (
    compute_elbow_and_silhouette,
    detect_and_remove_outliers_iqr,
    fit_clustering_models,
    plot_cluster_comparison,
    plot_cluster_profiles,
    plot_dendrogram,
    plot_elbow_and_silhouette,
    plot_outlier_boxplots,
    profile_clusters,
    save_artifacts,
    scale_features,
)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    assets_dir = base_dir / "assets"

    # 1. Load or generate dataset
    raw_path = data_dir / "customers.csv"
    df_raw = generate_customer_dataset(raw_path, random_state=42)
    print(f"[1] Dataset generated/loaded: {len(df_raw)} rows, {len(df_raw.columns)} columns -> {raw_path}")

    # 2. IQR Outlier detection and removal
    outlier_res = detect_and_remove_outliers_iqr(df_raw, CLUSTERING_FEATURES, multiplier=1.5)
    outlier_res.cleaned_df.to_csv(data_dir / "customers_cleaned.csv", index=False)
    outlier_res.outliers_df.to_csv(data_dir / "customers_outliers.csv", index=False)
    print(
        f"[2] IQR Outlier Removal: raw={outlier_res.raw_count}, "
        f"removed={outlier_res.removed_count}, cleaned={outlier_res.cleaned_count}"
    )
    print(outlier_res.summary_df.to_string(index=False))

    fig1 = plot_outlier_boxplots(
        df_raw,
        outlier_res.cleaned_df,
        CLUSTERING_FEATURES,
        save_path=assets_dir / "01_outlier_boxplots.png",
    )
    plt.close(fig1)

    # 3. Feature Scaling
    X_scaled, scaler = scale_features(outlier_res.cleaned_df, CLUSTERING_FEATURES)
    print(f"[3] Features standardized via StandardScaler: shape={X_scaled.shape}")

    # 4. Elbow Method & Silhouette Analysis
    elbow_res = compute_elbow_and_silhouette(X_scaled, k_min=1, k_max=10, random_state=42)
    print(
        f"[4] Elbow Optimal k = {elbow_res.optimal_k_elbow} | "
        f"Peak Silhouette k = {elbow_res.optimal_k_silhouette}"
    )
    print(elbow_res.metrics_df.round(4).to_string(index=False))

    fig2 = plot_elbow_and_silhouette(
        elbow_res,
        save_path=assets_dir / "02_elbow_silhouette.png",
    )
    plt.close(fig2)

    # 5. Train K-Means & Hierarchical Clustering
    optimal_k = elbow_res.optimal_k_elbow
    clustering_res = fit_clustering_models(X_scaled, n_clusters=optimal_k, random_state=42)
    print(f"[5] Models trained with k={optimal_k}:")
    for key, val in clustering_res.metrics.items():
        print(f"    - {key}: {val:.4f}")

    fig3 = plot_dendrogram(
        clustering_res.linkage_matrix,
        n_clusters=optimal_k,
        save_path=assets_dir / "03_dendrogram.png",
    )
    plt.close(fig3)

    fig4 = plot_cluster_comparison(
        outlier_res.cleaned_df,
        X_scaled,
        clustering_res,
        CLUSTERING_FEATURES,
        scaler,
        save_path=assets_dir / "04_cluster_comparison.png",
    )
    plt.close(fig4)

    # 6. Cluster Profiling & Persona Naming
    profile_df, personas = profile_clusters(
        outlier_res.cleaned_df,
        clustering_res.kmeans_labels,
        CLUSTERING_FEATURES,
        cluster_col="KMeans_Cluster",
    )
    print("[6] K-Means Cluster Profiles:")
    print(profile_df.to_string(index=False))

    fig5 = plot_cluster_profiles(
        profile_df,
        CLUSTERING_FEATURES,
        save_path=assets_dir / "05_cluster_profiles.png",
    )
    plt.close(fig5)

    # Save segmented dataset
    segmented_df = outlier_res.cleaned_df.copy()
    segmented_df["KMeans_Cluster"] = clustering_res.kmeans_labels
    segmented_df["Hierarchical_Cluster"] = clustering_res.hierarchical_labels
    segmented_df["Persona"] = segmented_df["KMeans_Cluster"].map(
        {cid: info["persona"] for cid, info in personas.items()}
    )
    segmented_df.to_csv(data_dir / "customers_segmented.csv", index=False)

    # 7. Save serialized deployment artifacts
    meta_path = save_artifacts(
        models_dir=models_dir,
        scaler=scaler,
        clustering_result=clustering_res,
        features=CLUSTERING_FEATURES,
        personas=personas,
        elbow_result=elbow_res,
        outlier_result=outlier_res,
    )
    print(f"[7] Saved models & metadata to {meta_path}")


if __name__ == "__main__":
    main()
