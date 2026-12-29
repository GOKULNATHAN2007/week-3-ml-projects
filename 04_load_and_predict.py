"""
====================================================================
MODEL LOADING & PREDICTION DEMO (joblib & pickle)
====================================================================
Demonstrates how to load the trained models saved by
`03_mini_project_iris_clustering.py` and predict the cluster/species
for brand-new Iris flower measurements.

Run `03_mini_project_iris_clustering.py` first so `models/` exists!

How to run:
    python 04_load_and_predict.py
"""

import os
import pickle
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
FEATURE_COLS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


def main():
    joblib_model_path = os.path.join(MODEL_DIR, "kmeans_iris_model.joblib")
    joblib_scaler_path = os.path.join(MODEL_DIR, "scaler_iris.joblib")
    pickle_path = os.path.join(MODEL_DIR, "kmeans_iris_model.pkl")

    if not os.path.exists(joblib_model_path) or not os.path.exists(pickle_path):
        print("Error: Saved models not found in 'models/' folder.")
        print("Please run `python 03_mini_project_iris_clustering.py` first!")
        return

    # Three example new flowers matching Kaggle Iris.csv column order
    new_flowers = np.array(
        [
            [5.0, 3.4, 1.5, 0.2],  # Likely Iris-setosa
            [5.9, 2.8, 4.3, 1.3],  # Likely Iris-versicolor
            [6.7, 3.1, 5.6, 2.2],  # Likely Iris-virginica
        ]
    )
    sample_df = pd.DataFrame(new_flowers, columns=FEATURE_COLS)

    print("=" * 65)
    print("NEW IRIS FLOWERS TO PREDICT")
    print("=" * 65)
    print(sample_df)

    # ----------------------------------------------------------------
    # METHOD 1: Load with joblib
    # ----------------------------------------------------------------
    print("\n" + "=" * 65)
    print("METHOD 1: Predicting with joblib-loaded Model & Scaler")
    print("=" * 65)

    kmeans_jb = joblib.load(joblib_model_path)
    scaler_jb = joblib.load(joblib_scaler_path)

    new_scaled_jb = scaler_jb.transform(new_flowers)
    preds_jb = kmeans_jb.predict(new_scaled_jb)
    print("Predicted cluster IDs (joblib):", preds_jb.tolist())

    # ----------------------------------------------------------------
    # METHOD 2: Load bundle with pickle (includes species mapping!)
    # ----------------------------------------------------------------
    print("\n" + "=" * 65)
    print("METHOD 2: Predicting with pickle-loaded Bundle")
    print("=" * 65)

    with open(pickle_path, "rb") as f:
        bundle = pickle.load(f)

    kmeans_pkl = bundle["kmeans_model"]
    scaler_pkl = bundle["scaler"]
    pca_pkl = bundle["pca"]
    cluster_to_species = bundle["cluster_to_species"]

    new_scaled_pkl = scaler_pkl.transform(new_flowers)
    preds_pkl = kmeans_pkl.predict(new_scaled_pkl)
    new_pca_coords = pca_pkl.transform(new_scaled_pkl)

    print("Cluster-to-Species map:", cluster_to_species)
    print("\nFinal Predictions:")
    for i, cluster_id in enumerate(preds_pkl):
        species = cluster_to_species[int(cluster_id)]
        pc1, pc2 = new_pca_coords[i]
        print(
            f"  Flower #{i + 1}: Cluster {cluster_id} -> {species:15s} "
            f"(PCA coords: PC1={pc1:+.2f}, PC2={pc2:+.2f})"
        )

    assert np.array_equal(preds_jb, preds_pkl), "Mismatch between joblib and pickle predictions!"
    print("\nVerified: joblib and pickle models produced identical predictions!")


if __name__ == "__main__":
    main()
