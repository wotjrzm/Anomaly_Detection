"""
Fraud types for the leave-one-type-out experiment (E5).

Types are k-means clusters of one fold's train frauds in the train-scaled feature space; val and test
frauds are assigned to the nearest centroid. Only train data defines the clusters, so test frauds do
not influence which type they belong to.
"""
import numpy as np
from sklearn.cluster import KMeans

from src.data import SPLITS


def fit_fraud_types(fold, n_types, seed=0):
    """Returns {split: (n_rows,) int array}, -1 for normal rows and the type id for frauds."""
    km = KMeans(n_clusters=n_types, n_init=10, random_state=seed).fit(fold.frauds("train").astype(np.float64))
    types = {}
    for s in SPLITS:
        t = np.full(len(fold.y[s]), -1)
        fraud = fold.y[s] == 1
        if fraud.any():
            t[fraud] = km.predict(fold.X[s][fraud].astype(np.float64))
        types[s] = t
    return types


def type_counts(fold, types, n_types):
    return [{"fold": fold.name, "type": t, **{f"n_{s}": int((types[s] == t).sum()) for s in SPLITS}}
            for t in range(n_types)]
