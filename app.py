"""Interactive Customer Segmentation Dashboard (Streamlit Deployment)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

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
    predict_customer_segment,
    profile_clusters,
    scale_features,
)


st.set_page_config(
    page_title="Customer Segmentation — Unsupervised ML",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "customers.csv"


@st.cache_data
def load_default_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return generate_customer_dataset(DATA_PATH, random_state=42)


def main() -> None:
    st.title("📊 Customer Segmentation — Unsupervised ML Platform")
    st.markdown(
        "End-to-end unsupervised clustering pipeline featuring **IQR Outlier Removal**, "
        "**Elbow Method ($k$ Selection)**, **K-Means**, and **Hierarchical (Ward) Clustering**."
    )

    # Sidebar configuration
    st.sidebar.header("⚙️ Pipeline Controls")
    uploaded = st.sidebar.file_uploader("Upload Custom Customer CSV (optional)", type=["csv"])
    if uploaded is not None:
        df_raw = pd.read_csv(uploaded)
        st.sidebar.success(f"Loaded custom CSV ({len(df_raw)} rows)")
    else:
        df_raw = load_default_data()
        st.sidebar.info(f"Using built-in dataset ({len(df_raw)} rows)")

    numeric_cols = [
        c
        for c in df_raw.select_dtypes(include="number").columns
        if c.lower() not in {"customerid", "customer_id", "id"}
    ]
    default_feats = [c for c in CLUSTERING_FEATURES if c in numeric_cols] or numeric_cols[:5]
    selected_features = st.sidebar.multiselect(
        "Select Clustering Features",
        options=numeric_cols,
        default=default_feats,
    )

    if len(selected_features) < 2:
        st.error("Please select at least 2 numeric features in the sidebar to run clustering.")
        st.stop()

    iqr_multiplier = st.sidebar.slider(
        "IQR Outlier Multiplier",
        min_value=1.0,
        max_value=3.0,
        value=1.5,
        step=0.1,
        help="Standard Tukey fence is 1.5 × IQR.",
    )
    k_max = st.sidebar.slider("Max Clusters (k) for Elbow Sweep", min_value=5, max_value=12, value=10)

    # Clean missing values on selected numeric columns before IQR
    df_clean_na = df_raw.dropna(subset=selected_features).reset_index(drop=True)

    # Step 1: IQR Outlier Detection & Removal
    outlier_res = detect_and_remove_outliers_iqr(
        df_clean_na, selected_features, multiplier=iqr_multiplier
    )

    if outlier_res.cleaned_count < 10:
        st.error("Too few rows remain after outlier removal. Increase the IQR multiplier.")
        st.stop()

    # Step 2: Standardization & Elbow Analysis
    X_scaled, scaler = scale_features(outlier_res.cleaned_df, selected_features)
    elbow_res = compute_elbow_and_silhouette(X_scaled, k_min=1, k_max=k_max, random_state=42)

    use_auto_k = st.sidebar.checkbox("Use Elbow-Recommended k automatically", value=True)
    if use_auto_k:
        n_clusters = elbow_res.optimal_k_elbow
    else:
        n_clusters = st.sidebar.slider(
            "Manual Number of Clusters (k)",
            min_value=2,
            max_value=k_max,
            value=elbow_res.optimal_k_elbow,
        )

    # Step 3: Fit K-Means and Hierarchical Clustering
    clustering_res = fit_clustering_models(X_scaled, n_clusters=n_clusters, random_state=42)
    profile_df, personas = profile_clusters(
        outlier_res.cleaned_df,
        clustering_res.kmeans_labels,
        selected_features,
        cluster_col="KMeans_Cluster",
    )

    # Top KPI Strip
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Raw Customers", outlier_res.raw_count)
    c2.metric("IQR Outliers Removed", outlier_res.removed_count)
    c3.metric("Clean Customers", outlier_res.cleaned_count)
    c4.metric("Optimal k (Elbow)", elbow_res.optimal_k_elbow)
    c5.metric("K-Means Silhouette", f"{clustering_res.metrics['kmeans_silhouette']:.3f}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Dataset & EDA",
            "2. IQR Outlier Removal",
            "3. Elbow Method",
            "4. K-Means vs Hierarchical",
            "5. Live Segment Predictor",
        ]
    )

    with tab1:
        st.subheader("Raw Dataset Overview")
        st.dataframe(df_raw.head(25), use_container_width=True)
        st.subheader("Descriptive Statistics (Before Cleaning)")
        st.dataframe(df_raw[selected_features].describe().round(2), use_container_width=True)

    with tab2:
        st.subheader(f"Outlier Detection via IQR ({iqr_multiplier} × IQR)")
        st.markdown(
            f"Flagged and removed **{outlier_res.removed_count}** outlier rows "
            f"({outlier_res.removed_count / outlier_res.raw_count * 100:.1f}% of dataset) "
            f"leaving **{outlier_res.cleaned_count}** clean customer records."
        )
        st.dataframe(outlier_res.summary_df, use_container_width=True)
        fig_iqr = plot_outlier_boxplots(df_clean_na, outlier_res.cleaned_df, selected_features)
        st.pyplot(fig_iqr)
        plt.close(fig_iqr)

        if not outlier_res.outliers_df.empty:
            with st.expander(f"Inspect Removed Outliers ({len(outlier_res.outliers_df)} rows)"):
                st.dataframe(outlier_res.outliers_df, use_container_width=True)

    with tab3:
        st.subheader("Elbow Method & Silhouette Validation")
        st.markdown(
            f"- **Elbow Method (max chord distance)** recommends **`k = {elbow_res.optimal_k_elbow}`**.\n"
            f"- **Peak Silhouette Score** occurs at **`k = {elbow_res.optimal_k_silhouette}`**."
        )
        fig_elbow = plot_elbow_and_silhouette(elbow_res)
        st.pyplot(fig_elbow)
        plt.close(fig_elbow)
        st.dataframe(elbow_res.metrics_df.round(4), use_container_width=True)

    with tab4:
        st.subheader(f"Model Comparison at k = {n_clusters}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("K-Means Silhouette", f"{clustering_res.metrics['kmeans_silhouette']:.3f}")
        m2.metric("Hierarchical Silhouette", f"{clustering_res.metrics['hierarchical_silhouette']:.3f}")
        m3.metric("K-Means Davies-Bouldin ↓", f"{clustering_res.metrics['kmeans_davies_bouldin']:.3f}")
        m4.metric("Model Agreement (ARI)", f"{clustering_res.metrics['kmeans_vs_hierarchical_ari']:.3f}")

        fig_cmp = plot_cluster_comparison(
            outlier_res.cleaned_df, X_scaled, clustering_res, selected_features, scaler
        )
        st.pyplot(fig_cmp)
        plt.close(fig_cmp)

        st.subheader("Hierarchical Clustering Dendrogram (Ward Linkage)")
        fig_dend = plot_dendrogram(clustering_res.linkage_matrix, n_clusters=n_clusters)
        st.pyplot(fig_dend)
        plt.close(fig_dend)

        st.subheader("Customer Segment Profiles & Personas")
        st.dataframe(profile_df, use_container_width=True)
        fig_prof = plot_cluster_profiles(profile_df, selected_features)
        st.pyplot(fig_prof)
        plt.close(fig_prof)

        segmented_export = outlier_res.cleaned_df.copy()
        segmented_export["KMeans_Cluster"] = clustering_res.kmeans_labels
        segmented_export["Hierarchical_Cluster"] = clustering_res.hierarchical_labels
        segmented_export["Persona"] = segmented_export["KMeans_Cluster"].map(
            {cid: info["persona"] for cid, info in personas.items()}
        )
        st.download_button(
            label="⬇️ Download Segmented Customers CSV",
            data=segmented_export.to_csv(index=False).encode("utf-8"),
            file_name="customers_segmented.csv",
            mime="text/csv",
        )

    with tab5:
        st.subheader("Predict Segment for a New Customer")
        st.markdown("Enter customer attributes below to classify them in real time:")

        with st.form("predict_form"):
            input_values: dict[str, float] = {}
            cols = st.columns(min(3, len(selected_features)))
            for idx, feat in enumerate(selected_features):
                col = cols[idx % len(cols)]
                f_min = float(outlier_res.cleaned_df[feat].min())
                f_max = float(outlier_res.cleaned_df[feat].max())
                f_med = float(outlier_res.cleaned_df[feat].median())
                input_values[feat] = col.number_input(
                    feat,
                    min_value=round(f_min * 0.5, 2),
                    max_value=round(f_max * 1.5, 2),
                    value=round(f_med, 2),
                )
            submitted = st.form_submit_button("Classify Customer", type="primary")

        if submitted:
            pred = predict_customer_segment(
                customer_input=input_values,
                features=selected_features,
                scaler=scaler,
                kmeans_model=clustering_res.kmeans_model,
                hierarchical_centroids_scaled=clustering_res.hierarchical_centroids_scaled,
                personas=personas,
            )
            st.success(f"**Predicted Persona:** {pred['persona']}")
            p1, p2, p3 = st.columns(3)
            p1.metric("K-Means Cluster", f"Cluster {pred['kmeans_cluster']}")
            p2.metric("Hierarchical Cluster", f"Cluster {pred['hierarchical_cluster']}")
            p3.metric("Scaled Distance to Centroid", f"{pred['kmeans_distance_scaled']:.3f}")
            st.info(f"**Recommended Action:** {pred['marketing_strategy']}")


if __name__ == "__main__":
    main()
