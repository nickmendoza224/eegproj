"""Riemannian seizure detector, written by hand (no pyriemann).

Same idea as the by-hand Gaussian in toydataset.ipynb, one level up:

    Gaussian (toy data)                  Riemann (EEG)
    -------------------                  -------------
    one epoch = a point (2 numbers)      one window = a 19 x 19 covariance matrix
    center    = average of the points    center     = Riemannian (Karcher) mean
    score     = distance to the center   score      = Riemannian distance to the center
    alarm     = distance > alpha         alarm      = distance > mu + k * sigma

Fill in the TODOs in order (STEP 1 -> STEP 5). Then run:

    python riemann_by_hand.py

It checks each step against numpy / pyriemann and prints PASS or FAIL.
The only "black box" you are allowed is np.linalg.eigh (eigenvalues/vectors).
"""
import numpy as np


# ------------------------------------------------------------------ STEP 1
def covariance(window):
    """One window (n_channels x n_samples) -> (n_channels x n_channels) matrix.

    Same as var_x / cov_xy in your Gaussian cell, just for every pair of
    channels instead of only (x, y):
        m_i      = mean of channel i
        C[i][j]  = sum_t (x_i[t] - m_i) * (x_j[t] - m_j) / (n - 1)
    Write it with loops first, then try the one-line version:
        Xc = window - window.mean(axis=1, keepdims=True);  C = Xc @ Xc.T / (n - 1)
    """
    # TODO
    raise NotImplementedError


def shrink(C, amount=0.01):
    """Pull C a little toward a scaled identity so it is always invertible.
    (pyriemann's 'oas' estimator does this with an automatically chosen amount.)
        C_shrunk = (1 - amount) * C + amount * (trace(C) / n) * I
    """
    # TODO
    raise NotImplementedError


# ------------------------------------------------------------------ STEP 2
def apply_to_eigenvalues(C, f):
    """Run a scalar function f on a symmetric matrix through its eigenvalues.

        w, V = np.linalg.eigh(C)          # C = V @ diag(w) @ V.T
        return V @ diag(f(w)) @ V.T

    This one helper gives you matrix square root, inverse square root,
    log and exp (the four functions below).
    """
    # TODO
    raise NotImplementedError


def sqrtm(C):    return apply_to_eigenvalues(C, np.sqrt)
def invsqrtm(C): return apply_to_eigenvalues(C, lambda w: 1 / np.sqrt(w))
def logm(C):     return apply_to_eigenvalues(C, np.log)
def expm(C):     return apply_to_eigenvalues(C, np.exp)


# ------------------------------------------------------------------ STEP 3
def distance(A, B):
    """Affine-invariant Riemannian distance between two SPD matrices.

        M   = A^(-1/2) @ B @ A^(-1/2)
        lam = eigenvalues of M          (np.linalg.eigvalsh)
        d   = sqrt( sum( log(lam)^2 ) )

    Sanity checks: distance(A, A) == 0, distance(A, B) == distance(B, A),
    distance(A, 2*A) == sqrt(n) * log(2).
    """
    # TODO
    raise NotImplementedError


# ------------------------------------------------------------------ STEP 4
def mean(covs, iterations=50, tol=1e-8):
    """Karcher mean: the matrix M that minimises the sum of squared distances.

    There is no closed form, so iterate (same spirit as your EM loop):
        M = plain average of covs                         # starting guess
        repeat:
            T = average over C of  logm( M^-1/2 @ C @ M^-1/2 )   # average "direction"
            M = M^1/2 @ expm(T) @ M^1/2                          # step that way
            stop when the size of T (np.linalg.norm) < tol
    """
    # TODO
    raise NotImplementedError


# ------------------------------------------------------------------ STEP 5
class Detector:
    """Fit on seizure-free covariances; alarm when distance > mu + k * sigma."""

    def __init__(self, k=3.0):
        self.k = k

    def fit(self, train_covs):
        # TODO: self.center = mean(train_covs)
        #       d = distances of every training matrix to the center
        #       self.threshold = d.mean() + self.k * d.std(ddof=1)
        raise NotImplementedError

    def score(self, covs):
        # TODO: distance of every matrix to self.center
        raise NotImplementedError

    def predict(self, covs):
        return self.score(covs) > self.threshold


# ------------------------------------------------------------------ checker
def _check():
    import warnings
    warnings.filterwarnings("ignore")
    try:
        from pyriemann.geometry.mean import mean_riemann
        from pyriemann.geometry.distance import distance_riemann
    except ImportError:                                  # older pyriemann
        from pyriemann.utils.mean import mean_riemann
        from pyriemann.utils.distance import distance_riemann

    rng = np.random.default_rng(0)
    windows = rng.normal(size=(40, 5, 300))              # 40 fake windows, 5 channels
    windows[30:] *= rng.uniform(2, 3, size=(10, 5, 1))   # last 10 = "seizure" (bigger, different)

    def run(name, fn):
        try:
            ok = fn()
            print(f"{'PASS' if ok else 'FAIL'}  {name}")
            return ok
        except NotImplementedError:
            print(f"TODO  {name}")
        except Exception as e:                           # show the bug, keep going
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
        return False

    run("STEP 1 covariance", lambda: np.allclose(covariance(windows[0]), np.cov(windows[0])))
    covs = np.array([np.cov(w) for w in windows])
    run("STEP 1 shrink", lambda: np.allclose(
        shrink(covs[0], 0.5), 0.5 * covs[0] + 0.5 * np.trace(covs[0]) / 5 * np.eye(5)))
    run("STEP 2 sqrtm", lambda: np.allclose(sqrtm(covs[0]) @ sqrtm(covs[0]), covs[0]))
    run("STEP 2 logm/expm", lambda: np.allclose(expm(logm(covs[0])), covs[0]))
    run("STEP 3 distance", lambda: np.isclose(distance(covs[0], covs[1]), distance_riemann(covs[0], covs[1])))
    run("STEP 4 mean", lambda: np.allclose(mean(covs[:30]), mean_riemann(covs[:30]), atol=1e-6))

    def step5():
        det = Detector(k=3).fit(covs[:20])               # train on 20 normal windows
        flags = det.predict(covs[20:])
        print(f"      threshold {det.threshold:.3f} | seizures caught {flags[10:].sum()}/10"
              f" | false alarms {flags[:10].sum()}/10")
        return flags[10:].sum() >= 8
    run("STEP 5 detector", step5)


if __name__ == "__main__":
    _check()
