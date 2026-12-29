"""
====================================================================
MINI PROJECT 3: "IRIS FLOWER CLUSTERING PROJECT" (Kaggle Dataset)
====================================================================
Full end-to-end, beginner-friendly Unsupervised ML pipeline:
  1. Load Kaggle Iris dataset from `data/Iris.csv`
  2. Drop the `Id` column (not a flower measurement!) and explore stats
  3. Scale features with StandardScaler
  4. Apply K-Means (k=3) — and compare against Unscaled K-Means
  5. Apply PCA (4D -> 2D) for visualization
  6. Compare predicted clusters vs true Species labels:
       - Optimal cluster-to-species label matching (since K-Means cluster
         IDs 0/1/2 are arbitrary)
       - Cross-tabulation table
       - Confusion matrix heatmap
       - Side-by-side scatter plot (Predicted Clusters vs True Labels)
       - Metrics: Matched Accuracy, Adjusted Rand Index (ARI), Silhouette
  7. Save trained models using BOTH `joblib` and `pickle`

How to run:
    python 03_mini_project_iris_clustering.py
"""

import itertools
import os
import pickle
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Iris.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

FEATURE_COLS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


def find_best_cluster_mapping(true_labels, cluster_labels, n_classes=3):
    """
    Because K-Means is unsupervised, it assigns arbitrary numbers (0, 1, 2)
    to clusters. This checks all 3! = 6 possible number mappings and picks
    the one that aligns best with the true species labels.
    """
    best_mapping = None
    best_correct = -1

    for perm in itertools.permutations(range(n_classes)):
        mapping = {cluster_id: true_id for cluster_id, true_id in enumerate(perm)}
        mapped_preds = np.array([mapping[c] for c in cluster_labels])
        correct = np.sum(mapped_preds == true_labels)
        if correct > best_correct:
            best_correct = correct
            best_mapping = mapping

    return best_mapping


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)

    # ================================================================
    # 1. LOAD KAGGLE DATASET (data/Iris.csv)
    # ================================================================
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS].values

    # Convert string species names ('Iris-setosa', ...) to numeric IDs (0, 1, 2)
    species_names = sorted(df["Species"].unique().tolist())
    species_to_id = {name: idx for idx, name in enumerate(species_names)}
    y_true = df["Species"].map(species_to_id).values

    # Short readable display names for charts ('Setosa', 'Versicolor', 'Virginica')
    short_names = [name.replace("Iris-", "").capitalize() for name in species_names]

    print("=" * 65)
    print("MINI PROJECT 3: IRIS FLOWER CLUSTERING PROJECT (KAGGLE DATA)")
    print("=" * 65)
    print(f"Dataset file    : data/Iris.csv")
    print(f"Dataset shape   : {df.shape[0]} rows x {df.shape[1]} columns (4 features used)")
    print(f"Species classes : {species_names}")
    print(f"Missing values  : {df.isnull().sum().sum()}")
    print("\nSummary Statistics:")
    print(df[FEATURE_COLS].describe().round(2))

    # ================================================================
    # 2. FEATURE SCALING (StandardScaler)
    # ================================================================
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ================================================================
    # 3. APPLY K-MEANS CLUSTERING (k=3)
    # ================================================================
    print("\n" + "=" * 65)
    print("STEP 3: Applying K-Means Clustering (k=3)")
    print("=" * 65)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    raw_clusters = kmeans.fit_predict(X_scaled)

    # Compare against unscaled K-Means so beginners see the difference
    kmeans_unscaled = KMeans(n_clusters=3, random_state=42, n_init=10)
    unscaled_clusters = kmeans_unscaled.fit_predict(X)

    print(f"K-Means inertia (scaled)   : {kmeans.inertia_:.3f}")
    print(f"Silhouette score (scaled)  : {silhouette_score(X_scaled, raw_clusters):.4f}")
    print(f"Silhouette score (unscaled): {silhouette_score(X, unscaled_clusters):.4f}")

    # ================================================================
    # 4. APPLY PCA (4D -> 2D) FOR VISUALIZATION
    # ================================================================
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    centers_pca = pca.transform(kmeans.cluster_centers_)

    evr = pca.explained_variance_ratio_
    print(
        f"\nPCA 2D retains {evr.sum() * 100:.2f}% of variance "
        f"(PC1: {evr[0] * 100:.2f}%, PC2: {evr[1] * 100:.2f}%)"
    )

    # ================================================================
    # 5. COMPARE PREDICTED CLUSTERS VS TRUE LABELS
    # ================================================================
    print("\n" + "=" * 65)
    print("STEP 5: Comparing Predicted Clusters vs True Labels")
    print("=" * 65)

    df["PredictedCluster"] = raw_clusters
    print("\nRaw Cross-Tabulation (arbitrary Cluster IDs vs True Species):")
    print(pd.crosstab(df["PredictedCluster"], df["Species"], margins=True))

    best_map = find_best_cluster_mapping(y_true, raw_clusters, n_classes=3)
    mapped_preds = np.array([best_map[c] for c in raw_clusters])
    df["PredictedSpecies"] = [species_names[i] for i in mapped_preds]

    print("\nBest Cluster-to-Species Mapping:")
    for cluster_id, true_id in sorted(best_map.items()):
        print(f"  Cluster {cluster_id}  --->  {species_names[true_id]}")

    acc_scaled = accuracy_score(y_true, mapped_preds)
    ari_scaled = adjusted_rand_score(y_true, raw_clusters)

    unscaled_map = find_best_cluster_mapping(y_true, unscaled_clusters, n_classes=3)
    unscaled_preds = np.array([unscaled_map[c] for c in unscaled_clusters])
    acc_unscaled = accuracy_score(y_true, unscaled_preds)
    ari_unscaled = adjusted_rand_score(y_true, unscaled_clusters)

    print("\nEvaluation Metrics:")
    print(f"  [Scaled K-Means]   Accuracy (mapped): {acc_scaled * 100:.2f}% | ARI: {ari_scaled:.4f}")
    print(f"  [Unscaled K-Means] Accuracy (mapped): {acc_unscaled * 100:.2f}% | ARI: {ari_unscaled:.4f}")
    print("  (Tip: ARI measures clustering match from -1 to +1 without needing label mapping!)")

    print("\nDetailed Classification Report (Scaled K-Means after mapping):")
    print(classification_report(y_true, mapped_preds, target_names=species_names))

    mistakes = df[df["Species"] != df["PredictedSpecies"]]
    print(f"Total mismatched flowers: {len(mistakes)} out of {len(df)}")
    if len(mistakes) > 0:
        print("First 5 mismatched examples:")
        print(mistakes[["Id", "PetalLengthCm", "PetalWidthCm", "Species", "PredictedSpecies"]].head())

    results_csv = os.path.join(OUTPUT_DIR, "iris_clustering_results.csv")
    df.to_csv(results_csv, index=False)
    print("\nFull flower-by-flower results saved to: outputs/iris_clustering_results.csv")

    # ================================================================
    # 6. VISUALIZATIONS
    # ================================================================
    colors = ["#2563eb", "#16a34a", "#ea580c"]

    # Chart A: Side-by-Side Scatter Plot (Predicted Clusters vs True Labels)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for class_id in range(3):
        mask = mapped_preds == class_id
        axes[0].scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            c=colors[class_id],
            label=f"Cluster -> {short_names[class_id]}",
            s=65,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.6,
        )
    axes[0].scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        c="black",
        marker="X",
        s=230,
        linewidths=1.5,
        label="Cluster Centers",
        zorder=5,
    )
    axes[0].set_title(
        f"K-Means Predicted Clusters (k=3)\nMatched Accuracy: {acc_scaled * 100:.1f}%",
        fontsize=12.5,
        fontweight="bold",
    )
    axes[0].set_xlabel(f"PC1 ({evr[0] * 100:.1f}% variance)", fontsize=11)
    axes[0].set_ylabel(f"PC2 ({evr[1] * 100:.1f}% variance)", fontsize=11)
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    for class_id in range(3):
        mask = y_true == class_id
        axes[1].scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            c=colors[class_id],
            label=short_names[class_id],
            s=65,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.6,
        )
    wrong_mask = y_true != mapped_preds
    if np.any(wrong_mask):
        axes[1].scatter(
            X_pca[wrong_mask, 0],
            X_pca[wrong_mask, 1],
            facecolors="none",
            edgecolors="red",
            marker="o",
            s=170,
            linewidths=1.8,
            label=f"Mismatched ({wrong_mask.sum()})",
            zorder=5,
        )
    axes[1].set_title(
        f"True Iris Species Labels\nARI Score: {ari_scaled:.3f}",
        fontsize=12.5,
        fontweight="bold",
    )
    axes[1].set_xlabel(f"PC1 ({evr[0] * 100:.1f}% variance)", fontsize=11)
    axes[1].set_ylabel(f"PC2 ({evr[1] * 100:.1f}% variance)", fontsize=11)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(
        "Mini Project 3: K-Means Predicted Clusters vs True Labels (Kaggle Iris, PCA 2D)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    comparison_path = os.path.join(OUTPUT_DIR, "04_pca_clusters_vs_true_labels.png")
    plt.tight_layout()
    plt.savefig(comparison_path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Comparison scatter plot saved to: outputs/04_pca_clusters_vs_true_labels.png")

    # Chart B: Confusion Matrix Heatmap
    cm = confusion_matrix(y_true, mapped_preds)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(short_names, fontsize=10.5)
    ax.set_yticklabels(short_names, fontsize=10.5)
    ax.set_xlabel("Predicted Species (from K-Means)", fontsize=11)
    ax.set_ylabel("True Species", fontsize=11)
    ax.set_title("Confusion Matrix: K-Means vs True Species", fontsize=13, fontweight="bold")

    threshold = cm.max() / 2.0
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white" if cm[i, j] > threshold else "black",
            )

    cm_path = os.path.join(OUTPUT_DIR, "05_confusion_matrix_mapping.png")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print("Confusion matrix plot saved to: outputs/05_confusion_matrix_mapping.png")

    # ================================================================
    # 7. MODEL SAVING (JOBLIB AND PICKLE)
    # ================================================================
    print("\n" + "=" * 65)
    print("STEP 7: Saving Models with BOTH joblib and pickle")
    print("=" * 65)

    joblib.dump(kmeans, os.path.join(MODEL_DIR, "kmeans_iris_model.joblib"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler_iris.joblib"))
    joblib.dump(pca, os.path.join(MODEL_DIR, "pca_iris.joblib"))

    pickle_bundle = {
        "kmeans_model": kmeans,
        "scaler": scaler,
        "pca": pca,
        "cluster_to_species": {int(k): str(species_names[v]) for k, v in best_map.items()},
        "feature_names": FEATURE_COLS,
    }
    with open(os.path.join(MODEL_DIR, "kmeans_iris_model.pkl"), "wb") as f:
        pickle.dump(pickle_bundle, f)

    print("Saved files in models/:")
    for fname in sorted(os.listdir(MODEL_DIR)):
        size_kb = os.path.getsize(os.path.join(MODEL_DIR, fname)) / 1024
        print(f"  - models/{fname} ({size_kb:.2f} KB)")

    print("\nMini Project 3 completed successfully!")
    print("Next, run: python 04_load_and_predict.py")


if __name__ == "__main__":
    main()
