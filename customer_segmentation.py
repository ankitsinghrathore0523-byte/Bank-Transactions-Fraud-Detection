import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

st.set_page_config(page_title="Hierarchical Clustering App", layout="wide")

st.title("🌳 Hierarchical Clustering (Dendrogram + UI)")

# Upload dataset
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    # Feature selection
    st.subheader("🔍 Select Features")
    features = st.multiselect("Choose 2 or 3 features", df.columns)

    if len(features) >= 2:
        X = df[features]

        # Scaling
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Dendrogram
        st.subheader("🌳 Dendrogram")

        Z = linkage(X_scaled, method='ward')

        fig, ax = plt.subplots(figsize=(10, 5))
        dendrogram(Z, ax=ax)
        ax.set_title("Dendrogram")
        ax.set_xlabel("Data Points")
        ax.set_ylabel("Distance")

        st.pyplot(fig)

        # Cluster selection
        st.subheader("⚙️ Select Number of Clusters")
        k = st.slider("Number of clusters", 2, 10, 3)

        # Apply clustering
        model = AgglomerativeClustering(n_clusters=k)
        labels = model.fit_predict(X_scaled)

        df["Cluster"] = labels

        # 2D Visualization
        if len(features) == 2:
            st.subheader("📈 2D Cluster Visualization")

            fig2d = px.scatter(
                df,
                x=features[0],
                y=features[1],
                color=df["Cluster"].astype(str),
                title="Cluster Visualization"
            )

            st.plotly_chart(fig2d, use_container_width=True)

        # 3D Visualization
        if len(features) == 3:
            st.subheader("🌐 3D Cluster Visualization")

            fig3d = px.scatter_3d(
                df,
                x=features[0],
                y=features[1],
                z=features[2],
                color=df["Cluster"].astype(str),
                title="3D Clusters"
            )

            st.plotly_chart(fig3d, use_container_width=True)

        # Show clustered data
        st.subheader("📋 Clustered Data")
        st.dataframe(df)

        # Insights
        st.subheader("💡 Insights")
        st.write("""
        - Use dendrogram to decide optimal clusters  
        - Observe how clusters merge at different distances  
        - Identify customer segments based on behavior  
        """)

    else:
        st.warning("⚠️ Please select at least 2 features.")