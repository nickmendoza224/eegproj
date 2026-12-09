"""Isolation forest baseline (scikit-learn), wrapped with the same fit/score
methods as the other detectors.

How it works, in one sentence: build many random trees that split the data at
random feature values; normal epochs sit in dense regions and need many splits
to be isolated, while unusual epochs get isolated after only a few splits.
Short average path length -> high anomaly score.
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class IsolationForestDetector:
    def __init__(self, n_trees=200, seed=0):
        self.n_trees = n_trees
        self.seed = seed

    def fit(self, X):
        self.scaler = StandardScaler().fit(X)                 # put every feature on the same scale
        self.forest = IsolationForest(n_estimators=self.n_trees,
                                      random_state=self.seed, n_jobs=-1)
        self.forest.fit(self.scaler.transform(X))
        return self

    def score(self, X):
        # sklearn returns high = normal; flip the sign so high = anomalous,
        # matching the other detectors
        return -self.forest.score_samples(self.scaler.transform(X))
