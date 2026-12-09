import numpy as np


class GMMDetector:
    """Gaussian mixture model fit by EM (expectation-maximization).

    Learns K Gaussian "blobs" of normal EEG instead of one.
    score(x) = -log p(x): high means unlikely under the normal model.
    """

    def __init__(self, n_components=3, n_iter=100, tol=1e-4, eps=1e-3, seed=0):
        self.K = n_components     # how many Gaussians in the mixture; in hand written notes the choice is made to implemnt the choice of k bells.
        self.n_iter = n_iter      # most EM rounds to run
        self.tol = tol            # stop when log-likelihood stops improving
        self.eps = eps            # the epsilon*I added to every covariance
        self.seed = seed          # makes the random start repeatable

    # ---- log N(x | mu_k, Sigma_k) for every point and every component ----
    def _log_gauss(self, X):
        N, d = X.shape
        out = np.empty((N, self.K))
        for k in range(self.K):
            L = np.linalg.cholesky(self.covs[k])            # Sigma_k = L L^T
            z = np.linalg.solve(L, (X - self.means[k]).T)   # whitened offsets
            maha = np.sum(z ** 2, axis=0)                   # Mahalanobis distance^2
            log_det = 2 * np.sum(np.log(np.diag(L)))        # log |Sigma_k|
            out[:, k] = -0.5 * (d * np.log(2 * np.pi) + log_det + maha)
        return out

    def _log_weighted(self, X):
        # a_k = log pi_k + log N(x | mu_k, Sigma_k)
        return self._log_gauss(X) + np.log(self.weights)

    @staticmethod
    def _logsumexp(a):
        # log sum_k exp(a_k), computed safely so nothing underflows to 0
        m = a.max(axis=1, keepdims=True)
        return (m + np.log(np.exp(a - m).sum(axis=1, keepdims=True))).ravel()

    def fit(self, X):
        N, d = X.shape
        self.K = min(self.K, N)
        rng = np.random.default_rng(self.seed)

        # start: K random training points as centers, all sharing the data's covariance
        self.means = X[rng.choice(N, self.K, replace=False)].copy()
        base = np.cov(X, rowvar=False) + self.eps * np.eye(d)
        self.covs = np.array([base] * self.K)
        self.weights = np.full(self.K, 1 / self.K)

        prev = -np.inf
        for _ in range(self.n_iter):
            # E-step: responsibility gamma_nk = how much component k "owns" point n
            a = self._log_weighted(X)
            log_px = self._logsumexp(a)
            resp = np.exp(a - log_px[:, None])

            # M-step: refit each component using its responsibilities as weights
            Nk = resp.sum(axis=0) + 1e-10
            self.weights = Nk / N
            self.means = (resp.T @ X) / Nk[:, None]
            for k in range(self.K):
                D = X - self.means[k]
                self.covs[k] = (resp[:, k, None] * D).T @ D / Nk[k] + self.eps * np.eye(d)

            # stop when the total log-likelihood barely changes
            ll = log_px.sum()
            if abs(ll - prev) < self.tol * abs(ll):
                break
            prev = ll

        self.log_likelihood = ll
        return self

    def score(self, X):
        return -self._logsumexp(self._log_weighted(X))
