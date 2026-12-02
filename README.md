# Customer Segmentation (Unsupervised Machine Learning)

End-to-end unsupervised machine learning project that segments customers based on behavioral and demographic attributes, featuring:

1. **Outlier Detection & Removal (IQR Method)**: Flags and removes anomalous customer records outside $[Q_1 - 1.5 \times \text{IQR},\ Q_3 + 1.5 \times \text{IQR}]$.
2. **Feature Standardization**: Zero-mean, unit-variance scaling via `StandardScaler`.
3. **Optimal Cluster Selection (Elbow Method + Silhouette Score)**: Sweeps $k = 1 \dots 10$ to locate the WCSS elbow point and validate separation via Silhouette scores.
4. **Dual Unsupervised Models**:
   - **K-Means Clustering** (`k-means++`)
   - **Hierarchical Agglomerative Clustering** (`Ward` linkage + Dendrogram)
5. **Deployment**:
   - **Interactive Web Dashboard**: Streamlit (`app.py`)
   - **REST Inference API**: FastAPI (`api.py`)
   - **Containerization**: `Dockerfile`

## Project Structure

```text
customer segmentation/
├── app.py                     # Deployed Streamlit interactive dashboard
├── api.py                     # Deployed FastAPI inference service
├── train.py                   # End-to-end training & artifact generator
├── requirements.txt
├── Dockerfile
├── src/
│   ├── __init__.py
│   ├── data_generator.py      # Synthetic dataset with 5 archetypes + outliers
│   └── segmentation.py        # IQR, Scaling, Elbow, K-Means, Hierarchical, plots
├── data/
│   ├── customers.csv
│   ├── customers_cleaned.csv
│   ├── customers_outliers.csv
│   └── customers_segmented.csv
├── models/
│   ├── scaler.joblib
│   ├── kmeans_model.joblib
│   ├── hierarchical_centroids.joblib
│   └── metadata.json
├── assets/                    # Saved EDA & evaluation figures
└── tests/
    └── test_pipeline.py
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train pipeline & export models/plots
python train.py

# 3. Run automated tests
pytest -v

# 4. Launch Streamlit Dashboard
streamlit run app.py

# 5. (Optional) Launch FastAPI REST API
uvicorn api:app --host 0.0.0.0 --port 8000
```

## Docker Deployment

```bash
docker build -t customer-segmentation .
docker run -p 8501:8501 customer-segmentation
```
