"""Riemannian anomaly detector (written with numpy only, no pyriemann).

Idea (same as the toy Gaussian, one level up):
    Gaussian on toy data              Riemann on EEG
    one epoch = a point               one epoch = a 19 x 19 covariance matrix
    center    = average point         center    = Riemannian (Karcher) mean
    score     = distance to center    score     = Riemannian distance to center
    alarm     = score > threshold     alarm     = score > mu + k * sigma

Covariance matrices are symmetric positive definite (SPD). They live on a
curved space, so plain subtraction is the wrong way to compare them. Every
"curved" operation below is done the same way: take the eigenvalues, apply a
normal 1-number function to them (sqrt, log, exp), and rebuild the matrix.
"""
import numpy as np


# ---------------------------------------------------------------- matrix functions
def apply_to_eigenvalues(C, f):
    """f(C) for a symmetric matrix (or a stack of them).

    C = V diag(w) V^T   ->   f(C) = V diag(f(w)) V^T
    """
    w, V = np.linalg.eigh(C)                      # w = eigenvalues, V = eigenvectors
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def sqrtm(C):    return apply_to_eigenvalues(C, np.sqrt)              # C^(1/2)
def invsqrtm(C): return apply_to_eigenvalues(C, lambda w: 1 / np.sqrt(w))  # C^(-1/2)
def logm(C):     return apply_to_eigenvalues(C, np.log)               # matrix log
def expm(C):     return apply_to_eigenvalues(C, np.exp)               # matrix exp


# ---------------------------------------------------------------- distance and mean
def distance(A, B):
    """Affine-invariant Riemannian distance from A to B (B can be a stack).

        M   = A^(-1/2) B A^(-1/2)       "B as seen from A"
        lam = eigenvalues of M          (all 1 when B == A)
        d   = sqrt( sum( log(lam)^2 ) )
    """
    W = invsqrtm(A)
    M = W @ B @ W
    M = (M + np.swapaxes(M, -1, -2)) / 2         # remove tiny round-off asymmetry
    lam = np.linalg.eigvalsh(M)
    return np.sqrt((np.log(lam) ** 2).sum(axis=-1))


def mean(covs, n_iter=50, tol=1e-8):
    """Karcher mean: the matrix with the smallest total squared distance to all covs.

    No formula for it, so iterate (same spirit as the EM loop in gmm.py):
        start at the log-Euclidean mean
        repeat: average "direction" T toward all covs, step that way
        stop when T is ~0 (we are at the center)
    """
    M = expm(logm(covs).mean(axis=0))            # starting guess
    for _ in range(n_iter):
        S, S_inv = sqrtm(M), invsqrtm(M)
        T = logm(S_inv @ covs @ S_inv).mean(axis=0)   # average direction, seen from M
        M = S @ expm(T) @ S                            # step to the new center
        if np.linalg.norm(T) < tol:
            break
    return M


# ---------------------------------------------------------------- detector
class RiemannDetector:
    """fit() on seizure-free covariances, score() = distance to their mean.

    Same two methods as every other detector in this folder.
    Input is a stack of covariance matrices (epochs x channels x channels),
    made by features.covariance.covariances().
    """

    def __init__(self, k=3.0):
        self.k = k                               # threshold = mu + k * sigma

    def fit(self, covs):
        self.center = mean(covs)
        d = distance(self.center, covs)          # how far normal epochs usually are
        self.mu, self.sigma = d.mean(), d.std(ddof=1)
        self.threshold = self.mu + self.k * self.sigma
        return self

    def score(self, covs):
        return distance(self.center, covs)
