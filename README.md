# Week 3 ML & AI — Unsupervised Learning & Iris Flower Clustering (Kaggle Dataset)

A complete, beginner-friendly Machine Learning project built directly on your uploaded **Kaggle Iris dataset (`data/Iris.csv`)**, covering **every topic, assignment, practice question, and mini project** from `week 3.pdf` and `practice set.pdf`.

---

## 1. Requirements Analysis (What the PDFs Asked For)

### From `week 3.pdf` (Week 3 – Unsupervised Learning + Model Evaluation)
- **Focus:** Clustering, Dimensionality Reduction, Scaling
- **Topics Covered:**
  - K-Means Clustering
  - PCA (Principal Component Analysis)
  - Elbow method for choosing `K`
  - Model saving/loading (`joblib`, `pickle`)
- **Assignments:**
  1. Perform K-Means on the Iris dataset and visualize clusters.
  2. Apply PCA to reduce dataset dimensions.
- **Mini Project 3 — "Iris Flower Clustering Project":**
  - Dataset: **Kaggle Iris Dataset (`data/Iris.csv`)** — 150 rows × 6 columns (`Id`, `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`, `Species`)
  - Apply K-Means (`k=3`)
  - Visualize clusters (scatter plot)
  - Compare predicted clusters vs true labels

### From `practice set.pdf` (Week 3 – Clustering & Dimensionality Reduction)
1. Apply K-Means on the Iris dataset and print cluster centers.
2. Visualize clusters with `matplotlib`.
3. Apply PCA to reduce the dataset to 2D.
4. Find the explained variance ratio.

---

## 2. Project Structure

```text
week3_iris_clustering/
├── README.md                          # Beginner-friendly guide (this file)
├── requirements.txt                   # Required Python packages
├── 01_practice_questions.py           # All 4 Practice Questions (standalone)
├── 02_assignments_kmeans_pca.py       # Scaling, Elbow Method, Assignment 1 & 2
├── 03_mini_project_iris_clustering.py # Full Mini Project 3 + saving models
├── 04_load_and_predict.py             # Load saved joblib/pickle models & predict
├── data/
│   ├── Iris.csv                       # Kaggle Iris Species CSV (150 rows)
│   └── database.sqlite                # Original SQLite DB from Kaggle archive
├── outputs/
│   ├── practice_q2_kmeans_clusters.png
│   ├── practice_q3_pca_2d.png
│   ├── 01_elbow_method.png
│   ├── 02_kmeans_clusters_features.png
│   ├── 03_pca_variance_explained.png
│   ├── 04_pca_clusters_vs_true_labels.png
│   ├── 05_confusion_matrix_mapping.png
│   └── iris_clustering_results.csv    # Flower-by-flower predictions vs truth
└── models/
    ├── kmeans_iris_model.joblib       # Trained K-Means model (joblib)
    ├── scaler_iris.joblib             # Fitted StandardScaler (joblib)
    ├── pca_iris.joblib                # Fitted PCA model (joblib)
    └── kmeans_iris_model.pkl          # Full bundle + species map (pickle)
```

---

## 3. How to Run (Step by Step)

### Step 1: Install dependencies (if not already installed)
```bash
pip install -r requirements.txt
```

### Step 2: Run the scripts in order
```bash
python 01_practice_questions.py
python 02_assignments_kmeans_pca.py
python 03_mini_project_iris_clustering.py
python 04_load_and_predict.py
```

All scripts resolve paths automatically relative to the script folder, so they work cleanly from any terminal directory. All charts are saved as PNG files inside `outputs/`.

---

## 4. Requirement-to-File Mapping

| Requirement | File |
|---|---|
| Load Kaggle `Iris.csv` & drop `Id` column | `01`, `02`, `03` |
| Practice Q1: K-Means + print cluster centers | `01_practice_questions.py` |
| Practice Q2: Visualize clusters with matplotlib | `01_practice_questions.py` |
| Practice Q3: PCA reduction from 4D to 2D | `01_practice_questions.py` |
| Practice Q4: Find explained variance ratio | `01_practice_questions.py` |
| Feature Scaling (`StandardScaler`) | `02_assignments_kmeans_pca.py`, `03_mini_project_iris_clustering.py`, `04_load_and_predict.py` |
| Elbow Method for choosing `K` | `02_assignments_kmeans_pca.py` |
| Assignment 1: K-Means + cluster visualization | `02_assignments_kmeans_pca.py` |
| Assignment 2: PCA dimensionality reduction | `02_assignments_kmeans_pca.py` |
| Mini Project 3: K-Means (`k=3`) + scatter plot + compare vs true labels | `03_mini_project_iris_clustering.py` |
| Model saving (`joblib` & `pickle`) | `03_mini_project_iris_clustering.py` |
| Model loading & predicting new flowers | `04_load_and_predict.py` |

---

## 5. Key Results & Beginner Takeaways

- **Why drop the `Id` column?** In `data/Iris.csv`, `Id` goes from `1` to `150` in species order. Keeping it would let K-Means cheat by clustering row numbers instead of flower measurements!
- **Practice Questions (unscaled Kaggle Iris):**
  - 2D PCA retains **97.76%** of variance (`PC1`: `92.46%`, `PC2`: `5.30%`).
  - Cluster sizes (`k=3`): Cluster 0 = `62`, Cluster 1 = `50`, Cluster 2 = `38`.
- **Assignments (scaled Kaggle Iris):**
  - 2D PCA retains **95.80%** of variance (`PC1`: `72.77%`, `PC2`: `23.03%`).
  - Elbow inertia drops sharply from `600.00` (`K=1`) → `223.73` (`K=2`) → `140.97` (`K=3`), then flattens out.
- **Mini Project 3 (K-Means `k=3` vs True Labels):**
  - **Iris-setosa:** `50 / 50` (100%) perfectly separated.
  - **Iris-versicolor & Iris-virginica:** Overlap slightly in nature, causing the only mismatches.
  - **Scaled K-Means:** `83.33%` matched accuracy | Adjusted Rand Index (ARI): `0.6201` | Silhouette: `0.4590`
  - **Unscaled K-Means:** `89.33%` matched accuracy | Adjusted Rand Index (ARI): `0.7302` | Silhouette: `0.5526`
- **Model Saving & Loading:** Both `joblib` and `pickle` save and reload the exact same model and produce identical predictions on new flowers.

### Why did Unscaled beat Scaled on Iris?
Normally you **should** scale features before K-Means when features have very different units (for example, age vs salary). In Iris, all 4 columns are already in centimeters, and petal measurements vary more and separate *Versicolor* from *Virginica* better than sepal width. Standard scaling gives sepal width equal weight, slightly blurring that boundary.
