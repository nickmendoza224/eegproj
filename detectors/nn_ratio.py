import numpy as np


class NNRatioDetector:
    """Nearest-neighbor ratio ("solution 2" on the whiteboard).

    For a new epoch x:
      x_n  = its nearest training epoch,        d1 = d(x, x_n)
      x_nn = the nearest training epoch to x_n, d2 = d(x_n, x_nn)
    score(x) = d1 / d2: high means x is far away compared with how
    tightly the normal data around x_n is packed.
    """

    def _dist(self, A, B):
        return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))

    def fit(self, X):
        self.center = X.mean(axis=0)
        self.spread = X.std(axis=0) + 1e-12
        self.train = (X - self.center) / self.spread

        D = self._dist(self.train, self.train)
        np.fill_diagonal(D, np.inf)                 # a point can't be its own neighbor
        self.nn_dist = D.min(axis=1) + 1e-12        # d2 for every training epoch
        return self

    def score(self, X):
        Z = (X - self.center) / self.spread
        D = self._dist(Z, self.train)
        n = D.argmin(axis=1)                        # index of x_n for each epoch
        d1 = D[np.arange(len(Z)), n]
        d2 = self.nn_dist[n]
        return d1 / d2
