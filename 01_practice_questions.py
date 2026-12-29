"""
====================================================================
WEEK 3 - PRACTICE QUESTIONS (Using Kaggle Iris.csv Dataset)
====================================================================
Covers all 4 Practice Questions from `practice set.pdf`:
  1. Apply K-Means on Iris dataset and print cluster centers.
  2. Visualize clusters with matplotlib.
  3. Apply PCA to reduce dataset to 2D.
  4. Find explained variance ratio.

Dataset:
    data/Iris.csv (Kaggle Iris Species Dataset)

How to run:
    python 01_practice_questions.py
"""

import os
import matplotlib

# Use non-interactive backend so charts save cleanly as PNG files.
# If you want popup windows on your desktop, comment out the line below
# and uncomment `plt.show()` at the bottom of the script.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Always resolve paths relative to this script's folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Iris.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

FEATURE_COLS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)

    # ----------------------------------------------------------------
    # STEP 0: Load the Kaggle Iris CSV Dataset
    # ----------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)

    # IMPORTANT: Drop the `Id` column before ML! It is only a row number.
    X = df[FEATURE_COLS].values

    print("=" * 60)
    print("KAGGLE IRIS DATASET LOADED (data/Iris.csv)")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns used for ML: {FEATURE_COLS}")
    print("\nFirst 5 rows:")
    print(df.head())

    # ----------------------------------------------------------------
    # QUESTION 1: Apply K-Means on Iris dataset & print cluster centers
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("QUESTION 1: K-Means Clustering (k=3) & Cluster Centers")
    print("=" * 60)

    # random_state=42 gives reproducible results every run
    # n_init=10 tries 10 different starting positions and keeps the best
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)

    centers_df = pd.DataFrame(
        kmeans.cluster_centers_,
        columns=FEATURE_COLS,
        index=[f"Cluster {i}" for i in range(3)],
    )
    print("\nCluster Centers (in cm):")
    print(centers_df.round(3))

    counts = pd.Series(cluster_labels).value_counts().sort_index()
    print("\nNumber of flowers in each cluster:")
    for cluster_id, count in counts.items():
        print(f"  Cluster {cluster_id}: {count} flowers")

    # ----------------------------------------------------------------
    # QUESTION 2: Visualize clusters with matplotlib
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("QUESTION 2: Visualizing Clusters with Matplotlib")
    print("=" * 60)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2563eb", "#16a34a", "#ea580c"]

    for cluster_id in range(3):
        mask = cluster_labels == cluster_id
        ax.scatter(
            X[mask, 2],  # PetalLengthCm
            X[mask, 3],  # PetalWidthCm
            c=colors[cluster_id],
            label=f"Cluster {cluster_id}",
            s=65,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.6,
        )

    ax.scatter(
        kmeans.cluster_centers_[:, 2],
        kmeans.cluster_centers_[:, 3],
        c="black",
        marker="X",
        s=220,
        linewidths=1.5,
        label="Cluster Centers",
        zorder=5,
    )

    ax.set_title("Practice Q2: K-Means Clusters on Kaggle Iris (Petal Features)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Petal Length (cm)", fontsize=11)
    ax.set_ylabel("Petal Width (cm)", fontsize=11)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    plot_path = os.path.join(OUTPUT_DIR, "practice_q2_kmeans_clusters.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print("Cluster scatter plot saved to: outputs/practice_q2_kmeans_clusters.png")

    # ----------------------------------------------------------------
    # QUESTION 3: Apply PCA to reduce dataset from 4D to 2D
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("QUESTION 3: PCA Dimensionality Reduction (4D -> 2D)")
    print("=" * 60)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    print(f"Original shape: {X.shape}")
    print(f"Reduced shape : {X_pca.shape}")
    print("\nFirst 5 rows after PCA:")
    print(pca_df.head().round(4))

    fig, ax = plt.subplots(figsize=(8, 6))
    for cluster_id in range(3):
        mask = cluster_labels == cluster_id
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            c=colors[cluster_id],
            label=f"Cluster {cluster_id}",
            s=65,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.6,
        )

    centers_pca = pca.transform(kmeans.cluster_centers_)
    ax.scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        c="black",
        marker="X",
        s=220,
        linewidths=1.5,
        label="Cluster Centers",
        zorder=5,
    )

    ax.set_title("Practice Q3: Kaggle Iris Reduced to 2D with PCA", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}% variance)", fontsize=11)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}% variance)", fontsize=11)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    pca_plot_path = os.path.join(OUTPUT_DIR, "practice_q3_pca_2d.png")
    plt.tight_layout()
    plt.savefig(pca_plot_path, dpi=150)
    plt.close()
    print("2D PCA scatter plot saved to: outputs/practice_q3_pca_2d.png")

    # ----------------------------------------------------------------
    # QUESTION 4: Find Explained Variance Ratio
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("QUESTION 4: Explained Variance Ratio")
    print("=" * 60)

    evr = pca.explained_variance_ratio_
    print(f"PC1 explained variance ratio: {evr[0]:.4f} ({evr[0] * 100:.2f}%)")
    print(f"PC2 explained variance ratio: {evr[1]:.4f} ({evr[1] * 100:.2f}%)")
    print(f"Total variance kept in 2D   : {evr.sum():.4f} ({evr.sum() * 100:.2f}%)")
    print(f"Information lost (4D -> 2D) : {1 - evr.sum():.4f} ({(1 - evr.sum()) * 100:.2f}%)")

    pca_full = PCA(n_components=4).fit(X)
    print("\nFull Explained Variance Ratio (all 4 components):")
    cumulative = 0.0
    for i, ratio in enumerate(pca_full.explained_variance_ratio_, start=1):
        cumulative += ratio
        print(f"  PC{i}: {ratio:.4f} ({ratio * 100:5.2f}%)  | Cumulative: {cumulative * 100:6.2f}%")

    print("\nDone! All 4 Practice Questions completed successfully.")
    # plt.show()  # Uncomment if running interactively and you want plot windows


if __name__ == "__main__":
    main()
