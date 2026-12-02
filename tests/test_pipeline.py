"""Automated tests for the Customer Segmentation pipeline and FastAPI service."""

from __future__ import annotations

from pathlib import Path

from api import CustomerFeatures, clusters, health, predict
from src.data_generator import CLUSTERING_FEATURES, generate_customer_dataset
from src.segmentation import (
    compute_elbow_and_silhouette,
    detect_and_remove_outliers_iqr,
    fit_clustering_models,
    predict_customer_segment,
    profile_clusters,
    scale_features,
)


def test_iqr_outlier_removal_and_clustering(tmp_path: Path) -> None:
    csv_path = tmp_path / "customers.csv"
    df_raw = generate_customer_dataset(csv_path, random_state=42)
    assert len(df_raw) == 262

    outlier_res = detect_and_remove_outliers_iqr(df_raw, CLUSTERING_FEATURES, multiplier=1.5)
    assert outlier_res.removed_count == 12
    assert outlier_res.cleaned_count == 250

    X_scaled, scaler = scale_features(outlier_res.cleaned_df, CLUSTERING_FEATURES)
    elbow_res = compute_elbow_and_silhouette(X_scaled, k_min=1, k_max=10, random_state=42)
    assert elbow_res.optimal_k_elbow == 5
    assert elbow_res.optimal_k_silhouette == 5

    clust_res = fit_clustering_models(X_scaled, n_clusters=5, random_state=42)
    assert clust_res.metrics["kmeans_silhouette"] > 0.55
    assert clust_res.metrics["hierarchical_silhouette"] > 0.55
    assert clust_res.metrics["kmeans_vs_hierarchical_ari"] > 0.90

    profile_df, personas = profile_clusters(
        outlier_res.cleaned_df, clust_res.kmeans_labels, CLUSTERING_FEATURES
    )
    assert len(profile_df) == 5

    pred = predict_customer_segment(
        customer_input={
            "Age": 32,
            "Annual_Income_k": 88.0,
            "Spending_Score": 82.0,
            "Purchase_Frequency": 18,
            "Avg_Order_Value": 210.0,
        },
        features=CLUSTERING_FEATURES,
        scaler=scaler,
        kmeans_model=clust_res.kmeans_model,
        hierarchical_centroids_scaled=clust_res.hierarchical_centroids_scaled,
        personas=personas,
    )
    assert pred["persona"] == "VIP High-Value Loyalists"


def test_fastapi_handlers() -> None:
    health_resp = health()
    assert health_resp["status"] == "ok"
    assert health_resp["n_clusters"] == 5

    clusters_resp = clusters()
    assert len(clusters_resp["personas"]) == 5

    payload = CustomerFeatures(
        Age=32,
        Annual_Income_k=88.0,
        Spending_Score=82.0,
        Purchase_Frequency=18,
        Avg_Order_Value=210.0,
    )
    pred_resp = predict(payload)
    assert pred_resp["persona"] == "VIP High-Value Loyalists"
    assert 0 <= pred_resp["kmeans_cluster"] < 5
    assert 0 <= pred_resp["hierarchical_cluster"] < 5
