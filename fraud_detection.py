import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import numpy as np

st.set_page_config(page_title="Fraud Detection App", layout="wide")

st.title("💳 Banking Fraud Detection using DBSCAN")

# Upload CSV
file = st.file_uploader("Upload Transaction CSV", type=["csv"])

if file:
    df = pd.read_csv(file)

    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    # Feature selection
    st.subheader("🔍 Select Features")
    features = st.multiselect(
        "Choose features for clustering",
        df.columns,
        default=["Amount", "Latitude", "Longitude"]
    )

    if len(features) >= 2:
        X = df[features]

        # Scaling
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 🔹 K-Distance Graph (for eps selection)
        st.subheader("📉 K-Distance Graph (Choose eps)")

        neighbors = NearestNeighbors(n_neighbors=2)
        neighbors_fit = neighbors.fit(X_scaled)
        distances, indices = neighbors_fit.kneighbors(X_scaled)

        distances = np.sort(distances[:, 1])

        fig_kdist = px.line(
            y=distances,
            title="K-Distance Graph"
        )
        st.plotly_chart(fig_kdist, use_container_width=True)

        st.info("👉 Choose eps at the 'elbow point' in the graph")

        # Parameters
        eps = st.slider("Select eps (radius)", 0.1, 3.0, 0.8)
        min_samples = st.slider("Select MinPts", 2, 10, 2)

        # DBSCAN
        model = DBSCAN(eps=eps, min_samples=min_samples)
        df["Cluster"] = model.fit_predict(X_scaled)

        # Fraud Detection
        df["Fraud"] = df["Cluster"].apply(lambda x: "Yes" if x == -1 else "No")

        st.subheader(" Fraud Detection Results")
        st.dataframe(df)

        # Count frauds
        fraud_count = df[df["Fraud"] == "Yes"].shape[0]
        st.metric("Detected Fraud Transactions", fraud_count)

        # Visualization
        st.subheader("📈 Visualization")

        if len(features) == 2:
            fig = px.scatter(
                df,
                x=features[0],
                y=features[1],
                color=df["Fraud"],
                title="Fraud Detection"
            )
            st.plotly_chart(fig, use_container_width=True)

        if len(features) == 3:
            fig = px.scatter_3d(
                df,
                x=features[0],
                y=features[1],
                z=features[2],
                color=df["Fraud"],
                title="3D Fraud Detection"
            )
            st.plotly_chart(fig, use_container_width=True)

        # Download results
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            " Download Results",
            csv,
            "fraud_results.csv",
            "text/csv"
        )

    else:
        st.warning("Select at least 2 features.")