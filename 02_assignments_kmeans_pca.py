"""
====================================================================
WEEK 3 - ASSIGNMENTS (Scaling, Elbow Method, K-Means & PCA)
====================================================================
Covers Week 3 Topics & Assignments from `week 3.pdf`:
  - Feature Scaling (StandardScaler)
  - Elbow Method for choosing the optimal K
  - Assignment 1: Perform K-Means on Iris dataset and visualize clusters.
  - Assignment 2: Apply PCA to reduce dataset dimensions.

Dataset:
    data/Iris.csv (Kaggle Iris Species Dataset)

How to run:
    python 02_assignments_kmeans_pca.py
"""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Iris.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

FEATURE_COLS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)

    # ----------------------------------------------------------------
    # STEP 1: Load the Kaggle Iris CSV Dataset
    # ----------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)
    # Drop `Id` (not a real flower measurement) and separate features from `Species`
    X = df[FEATURE_COLS].values

    print(f"Loaded Kaggle dataset: data/Iris.csv ({len(df)} rows, {len(df.columns)} columns)")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Species counts: {df['Species'].value_counts().to_dict()}")

    # ----------------------------------------------------------------
    # STEP 2: Feature Scaling with StandardScaler
    # ----------------------------------------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("\n" + "=" * 60)
    print("STEP 2: Feature Scaling Check (StandardScaler)")
    print("=" * 60)
    print("Original feature means :", np.round(X.mean(axis=0), 3))
    print("Original feature stds  :", np.round(X.std(axis=0), 3))
    print("Scaled feature means   :", np.round(X_scaled.mean(axis=0), 3))
    print("Scaled feature stds    :", np.round(X_scaled.std(axis=0), 3))

    # ----------------------------------------------------------------
    # STEP 3: Elbow Method + Silhouette Score (Choosing Optimal K)
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3: Elbow Method for Choosing Optimal K (K = 1 to 10)")
    print("=" * 60)

    k_values = range(1, 11)
    inertias = []
    silhouette_scores = []

    print(f"{'K':>3} | {'Inertia (WCSS)':>15} | {'Silhouette Score':>17}")
    print("-" * 42)
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)

        if k >= 2:
            sil = silhouette_score(X_scaled, labels)
            silhouette_scores.append(sil)
            print(f"{k:>3} | {km.inertia_:>15.3f} | {sil:>17.4f}")
        else:
            print(f"{k:>3} | {km.inertia_:>15.3f} | {'N/A':>17}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(list(k_values), inertias, marker="o", color="#2563eb", linewidth=2, markersize=8)
    axes[0].axvline(x=3, color="#dc2626", linestyle="--", linewidth=1.5, label="Chosen K = 3 (Elbow)")
    axes[0].set_title("Elbow Method (Inertia vs K)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (K)", fontsize=11)
    axes[0].set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=11)
    axes[0].set_xticks(list(k_values))
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(range(2, 11), silhouette_scores, marker="s", color="#16a34a", linewidth=2, markersize=8)
    axes[1].axvline(x=3, color="#dc2626", linestyle="--", linewidth=1.5, label="Iris has 3 species (K = 3)")
    axes[1].set_title("Silhouette Score vs K (Higher is Better)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (K)", fontsize=11)
    axes[1].set_ylabel("Silhouette Score", fontsize=11)
    axes[1].set_xticks(range(2, 11))
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    elbow_path = os.path.join(OUTPUT_DIR, "01_elbow_method.png")
    plt.tight_layout()
    plt.savefig(elbow_path, dpi=150)
    plt.close()
    print("\nElbow chart saved to: outputs/01_elbow_method.png")

    # ----------------------------------------------------------------
    # ASSIGNMENT 1: K-Means on Iris Dataset & Cluster Visualization
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ASSIGNMENT 1: K-Means Clustering (K=3) on Scaled Iris Data")
    print("=" * 60)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    # Convert centroids back to cm so they are easy to understand
    centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
    centers_df = pd.DataFrame(
        centers_original,
        columns=FEATURE_COLS,
        index=[f"Cluster {i}" for i in range(3)],
    )
    print("\nCluster Centers (converted back to original cm units):")
    print(centers_df.round(3))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    colors = ["#2563eb", "#16a34a", "#ea580c"]

    pairs = [
        (0, 1, "Sepal Length (cm)", "Sepal Width (cm)", "Sepal Features"),
        (2, 3, "Petal Length (cm)", "Petal Width (cm)", "Petal Features"),
    ]

    for ax, (i, j, xlabel, ylabel, subtitle) in zip(axes, pairs):
        for cluster_id in range(3):
            mask = clusters == cluster_id
            ax.scatter(
                X[mask, i],
                X[mask, j],
                c=colors[cluster_id],
                label=f"Cluster {cluster_id}",
                s=65,
                alpha=0.85,
                edgecolors="white",
                linewidth=0.6,
            )
        ax.scatter(
            centers_original[:, i],
            centers_original[:, j],
            c="black",
            marker="X",
            s=220,
            linewidths=1.5,
            label="Centroids",
            zorder=5,
        )
        ax.set_title(f"K-Means Clusters ({subtitle})", fontsize=13, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Assignment 1: K-Means Clustering on Kaggle Iris Dataset (k=3)", fontsize=14, fontweight="bold", y=1.02)
    assign1_path = os.path.join(OUTPUT_DIR, "02_kmeans_clusters_features.png")
    plt.tight_layout()
    plt.savefig(assign1_path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Assignment 1 plot saved to: outputs/02_kmeans_clusters_features.png")

    # ----------------------------------------------------------------
    # ASSIGNMENT 2: PCA Dimensionality Reduction & Variance Analysis
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ASSIGNMENT 2: PCA Dimensionality Reduction (Scaled Data)")
    print("=" * 60)

    pca_all = PCA(n_components=4)
    pca_all.fit(X_scaled)
    evr = pca_all.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    print("\nVariance explained by each Principal Component:")
    for idx in range(4):
        print(f"  PC{idx + 1}: {evr[idx]:.4f} ({evr[idx] * 100:5.2f}%)  | Cumulative: {cum_evr[idx] * 100:6.2f}%")

    pca_2d = PCA(n_components=2)
    X_pca_2d = pca_2d.fit_transform(X_scaled)
    print(f"\nReduced dataset shape: {X_scaled.shape} -> {X_pca_2d.shape}")
    print(f"Total variance retained in 2D: {pca_2d.explained_variance_ratio_.sum() * 100:.2f}%")

    loadings_df = pd.DataFrame(
        pca_2d.components_.T,
        index=FEATURE_COLS,
        columns=["PC1 Loading", "PC2 Loading"],
    )
    print("\nFeature Loadings (contribution to PC1 and PC2):")
    print(loadings_df.round(3))

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    components = [f"PC{i}" for i in range(1, 5)]
    bars = ax.bar(components, evr * 100, color="#3b82f6", alpha=0.85, label="Individual Variance (%)")
    ax.plot(components, cum_evr * 100, color="#dc2626", marker="o", linewidth=2.2, markersize=8, label="Cumulative Variance (%)")
    ax.axhline(y=95, color="#16a34a", linestyle="--", linewidth=1.2, label="95% Threshold")

    for bar, val in zip(bars, evr * 100):
        if val > 50:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val - 7,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontweight="bold")
    for i, val in enumerate(cum_evr * 100):
        ax.text(i, val + 3.0, f"{val:.1f}%", ha="center", color="#b91c1c", fontsize=9.5, fontweight="bold")

    ax.set_title("Assignment 2: PCA Explained Variance (Scree Plot)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Principal Component", fontsize=11)
    ax.set_ylabel("Variance Explained (%)", fontsize=11)
    ax.set_ylim(0, 112)
    ax.legend(loc="center right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    pca_var_path = os.path.join(OUTPUT_DIR, "03_pca_variance_explained.png")
    plt.tight_layout()
    plt.savefig(pca_var_path, dpi=150)
    plt.close()
    print("\nPCA variance chart saved to: outputs/03_pca_variance_explained.png")
    print("\nDone! Assignments 1 & 2 completed successfully.")


if __name__ == "__main__":
    main()
