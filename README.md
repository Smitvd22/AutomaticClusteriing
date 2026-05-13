## Automatic Clustering

This project compares multiple population-based optimizers for automatic clustering by searching for both cluster centers and the number of active clusters. It runs on classic datasets (Iris, Moons, Digits), evaluates solutions with either the CS-Index or Davies-Bouldin Index, and visualizes convergence and final clusters.

### What It Does
- Loads and scales datasets.
- Encodes candidate solutions as candidate centers plus activation thresholds.
- Optimizes clustering with DS-PSO, PSO, GA, and GWO.
- Scores each solution with CS-Index (default) or Davies-Bouldin Index.
- Plots convergence curves and final cluster assignments.

### Repository Layout
- [Res/automatic_clustering.py](Res/automatic_clustering.py)

### Requirements
- Python 3.8+
- NumPy, SciPy, scikit-learn, matplotlib

### How To Run
From the workspace root:

```bash
python Res/automatic_clustering.py
```

The script prints dataset stats, runs all optimizers, and shows plots for convergence and clustering results.

### Configuration
Edit these values in [Res/automatic_clustering.py](Res/automatic_clustering.py) inside `main()`:
- `N_AGENTS`: population size for all optimizers.
- `MAX_ITER`: maximum iterations.
- `FITNESS_FUNC_NAME`: `cs` or `db`.
- `datasets_to_run`: list of `(dataset_name, k_max)`.

### Notes
- `k_max` is the maximum number of clusters the optimizer can activate.
- CS-Index and DB-Index are minimized (lower is better).
