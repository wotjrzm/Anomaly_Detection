"""
Familiar vs novel test frauds (PROJECT_PLAN.md section 5).

Novelty is measured in the original (train-scaled) feature space, never in any model's latent
space, so the split cannot favour a particular model.

- Reference distribution: leave-one-out distance of each train fraud to the other train frauds.
- Test novelty score: distance of each test fraud to the train frauds.
- A test fraud is "novel" if its score exceeds the given percentile of the reference distribution.

Two distance definitions: `nn1` (nearest neighbour) and `knn{k}` (mean of the k nearest).

Burst correction (`_x{h}h` suffix): train frauds come in bursts (about 2/3 of them have their nearest
train fraud within one hour), so the plain leave-one-out reference is dominated by near-duplicates from
the same burst and the novelty threshold becomes very small. The `_x{h}h` variants also leave out train
frauds within h hours of the reference fraud. Which definition is primary is set in the config.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist


def _sorted_distances(query, reference, leave_one_out=False, times=None, exclude_hours=0):
    D = cdist(query, reference)
    if leave_one_out:
        np.fill_diagonal(D, np.inf)
        if exclude_hours > 0:
            D[np.abs(times[:, None] - times[None, :]) < exclude_hours * 3600] = np.inf
    D.sort(axis=1)
    return D


@dataclass
class NoveltySplit:
    """Novelty scores of one fold's test frauds under every definition."""
    reference: dict   # definition -> (n_train_fraud,) leave-one-out scores
    scores: dict      # definition -> (n_test_fraud,) scores
    test_fraud_idx: np.ndarray  # positions of the test frauds within the test split

    def threshold(self, definition, percentile):
        return float(np.percentile(self.reference[definition], percentile))

    def novel_mask(self, definition, percentile):
        """Boolean mask over test frauds."""
        return self.scores[definition] > self.threshold(definition, percentile)

    def subsets(self, definition, percentile, n_test):
        """Boolean masks over the whole test split: all / familiar / novel frauds."""
        novel = self.novel_mask(definition, percentile)
        masks = {}
        for name, sel in (("all", np.ones_like(novel)), ("familiar", ~novel), ("novel", novel)):
            m = np.zeros(n_test, dtype=bool)
            m[self.test_fraud_idx[sel]] = True
            masks[name] = m
        return masks

    def definitions(self, percentiles):
        return [(d, p) for d in self.scores for p in percentiles]


def compute_novelty(fold, knn_k=5, exclude_hours=(0,)):
    train_frauds = fold.frauds("train").astype(np.float64)
    train_times = fold.time["train"][fold.y["train"] == 1]
    test_idx = np.flatnonzero(fold.y["test"] == 1)
    test_frauds = fold.X["test"][test_idx].astype(np.float64)
    k = min(knn_k, len(train_frauds) - 1)

    qry = _sorted_distances(test_frauds, train_frauds)
    reference, scores = {}, {}
    for h in exclude_hours:
        suffix = f"_x{h:g}h" if h > 0 else ""
        ref = _sorted_distances(train_frauds, train_frauds, True, train_times, h)
        nn1, knn = ref[:, 0], ref[:, :k].mean(axis=1)
        # drop train frauds with no neighbour left outside the excluded window
        reference["nn1" + suffix] = nn1[np.isfinite(nn1)]
        reference[f"knn{knn_k}" + suffix] = knn[np.isfinite(knn)]
        scores["nn1" + suffix] = qry[:, 0]
        scores[f"knn{knn_k}" + suffix] = qry[:, :k].mean(axis=1)
    return NoveltySplit(reference=reference, scores=scores, test_fraud_idx=test_idx)


def novelty_counts(fold, split, percentiles):
    rows = []
    for definition in split.scores:
        for p in percentiles:
            novel = split.novel_mask(definition, p)
            rows.append({
                "fold": fold.name, "definition": definition, "percentile": p,
                "threshold": split.threshold(definition, p),
                "n_test_fraud": int(len(novel)), "n_familiar": int((~novel).sum()),
                "n_novel": int(novel.sum()),
            })
    return rows
