import numpy as np


class ParzenDetector:
    """Parzen window (kernel density) detector.

    Puts a small Gaussian bump on every training epoch and adds them up.
    score(x) = -log p(x): high means far from every normal epoch.
    """

    def __init__(self, bandwidth=None):
        self.h = bandwidth        # bump width; None = pick automatically

    def fit(self, X):
        # put every feature on the same scale so one bandwidth fits all
        self.center = X.mean(axis=0)
        self.spread = X.std(axis=0) + 1e-12
        self.train = (X - self.center) / self.spread

        n, d = self.train.shape
        if self.h is None:
            self.h = n ** (-1 / (d + 4))     # Scott's rule of thumb
        return self

    def score(self, X):
        Z = (X - self.center) / self.spread
        # squared distance from every epoch to every training epoch: (N, n_train)
        sq = ((Z[:, None, :] - self.train[None, :, :]) ** 2).sum(axis=2)
        a = -sq / (2 * self.h ** 2)
        m = a.max(axis=1, keepdims=True)
        log_mean = m.ravel() + np.log(np.exp(a - m).mean(axis=1))
        return -log_mean          # constant terms dropped; they don't change the ranking
