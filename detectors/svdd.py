"""SVDD: support vector data description (Tax, one-class "boundary" method).

Idea: find the SMALLEST sphere that holds (almost) all normal training points.
A few points may stay outside; how many is set by nu (the outlier fraction).
With a Gaussian kernel the "sphere" lives in a kernel space, so in the
original feature space the boundary can bend around the data.

Math (Tax's dual problem), with kernel K(x, y) = exp(-||x - y||^2 / s^2):

    maximize   sum_i a_i K(x_i, x_i)  -  sum_i sum_j a_i a_j K(x_i, x_j)
    subject to sum_i a_i = 1,   0 <= a_i <= C,   C = 1 / (n * nu)

    a_i = 0          point is inside the sphere      (ignored)
    0 < a_i < C      point is ON the sphere          (support vector, sets R)
    a_i = C          point is outside the sphere     (allowed outlier)

    center      a  = sum_i a_i x_i               (in kernel space)
    distance^2  d(z)^2 = K(z,z) - 2 sum_i a_i K(x_i, z) + sum_ij a_i a_j K(x_i, x_j)
    radius      R = d(x_k) for any support vector x_k on the sphere

Steps (same layout as kcenters.py):
    Step 0  scale features, pick the kernel width s
    Step 1  build the kernel matrix K between all training points
    Step 2  solve for the weights a_i (small quadratic program)
    Step 3  read off the support vectors
    Step 4  radius R
Scoring:   score(z) = d(z), distance to the center (bigger than R -> anomaly)

Run the 2-D demo (from the eegproj folder):
    python -m detectors.svdd
"""
import numpy as np
from scipy.optimize import minimize


class SVDDDetector:

    # ------------------------------------------------------------ configuration
    def __init__(self, nu=0.05, width_factor=3.0, width=None, scale=True, verbose=False):
        self.nu = nu                      # fraction of training points allowed outside the sphere
        self.width_factor = width_factor  # s = width_factor x median distance between training points
        self.width = width                # or give s directly (overrides width_factor)
        self.scale = scale        # put every feature on mean 0, std 1 first
        self.verbose = verbose    # print every step

    # ------------------------------------------------------------ helper math
    @staticmethod
    def sq_distance(A, B):
        """Squared Euclidean distance from every row of A to every row of B."""
        return ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)

    def kernel(self, A, B):
        """Gaussian kernel K(x, y) = exp(-||x - y||^2 / s^2): 1 when x == y, -> 0 when far apart."""
        return np.exp(-self.sq_distance(A, B) / self.s ** 2)

    # ------------------------------------------------------------ the steps
    def step0_pick_width(self, Z):
        """Kernel width s, measured against the median distance between training points.
        Too small (~1x median): the boundary hugs the outer points and the middle of the
        data can score as far away as the edge. Larger: closer to one round ball.
        Default 3x median: the middle of the data scores as normal (see the 2-D demo).
        run_experiments.py sweeps 1, 2, 3, 5 x median to show the trade-off."""
        if self.width is not None:
            return float(self.width)
        D = np.sqrt(self.sq_distance(Z, Z))
        return self.width_factor * float(np.median(D[np.triu_indices(len(Z), k=1)]))

    def step2_solve(self, K):
        """Tax's dual problem. K(x_i, x_i) = 1 for the Gaussian kernel, so the first
        sum is always 1 and maximizing the objective = minimizing a^T K a."""
        n = len(K)
        C = max(1.0 / (n * self.nu), 1.0 / n)      # upper bound per weight (must be >= 1/n)
        res = minimize(lambda a: a @ K @ a,         # objective
                       np.full(n, 1.0 / n),         # start: every point weighted equally
                       jac=lambda a: 2 * K @ a,     # its gradient
                       bounds=[(0.0, C)] * n,       # 0 <= a_i <= C
                       constraints=[{"type": "eq", "fun": lambda a: a.sum() - 1.0,
                                     "jac": lambda a: np.ones(n)}],   # sum a_i = 1
                       method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
        a = np.clip(res.x, 0.0, C)
        return a / a.sum(), C

    # ------------------------------------------------------------ fit = learn the sphere
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if self.scale:
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0) + 1e-12
        else:
            self.mu, self.sd = 0.0, 1.0
        Z = (X - self.mu) / self.sd

        self.s = self.step0_pick_width(Z)                         # Step 0
        self._say(f"Step 0: {len(Z)} points, {Z.shape[1]} features, kernel width s = {self.s:.3f}")

        K = self.kernel(Z, Z)                                     # Step 1
        self._say(f"Step 1: kernel matrix {K.shape[0]} x {K.shape[1]}")

        a, C = self.step2_solve(K)                                # Step 2
        self._say(f"Step 2: weights solved (C = {C:.3f}), sum a = {a.sum():.3f}")

        tol = 1e-6 * C                                            # Step 3
        sv = a > tol                                  # every point with a weight
        on_sphere = sv & (a < C - tol)                # weight strictly between 0 and C
        self._say(f"Step 3: {sv.sum()} support vectors, {on_sphere.sum()} on the sphere, "
                  f"{(sv & ~on_sphere).sum()} outside")

        self.sv_points, self.sv_alpha = Z[sv], a[sv]              # all the score needs
        self.aKa = a[sv] @ K[np.ix_(sv, sv)] @ a[sv]              # sum_ij a_i a_j K(x_i, x_j)

        d_train = self._distance(Z)                               # Step 4
        self.radius = float(np.median(d_train[on_sphere])) if on_sphere.any() \
            else float(np.quantile(d_train, 1 - self.nu))
        self._say(f"Step 4: radius R = {self.radius:.4f}")
        return self

    # ------------------------------------------------------------ score = use it
    def _distance(self, Z):
        """d(z) = sqrt( K(z,z) - 2 sum_i a_i K(x_i, z) + sum_ij a_i a_j K(x_i, x_j) ), K(z,z) = 1."""
        d2 = 1.0 - 2.0 * self.kernel(Z, self.sv_points) @ self.sv_alpha + self.aKa
        return np.sqrt(np.maximum(d2, 0.0))

    def score(self, X):
        Z = (np.asarray(X, dtype=float) - self.mu) / self.sd
        return self._distance(Z)

    def is_anomaly(self, X):
        """Tax's own rule: outside the sphere."""
        return self.score(X) > self.radius

    def _say(self, msg):
        if self.verbose:
            print(msg)


# ---------------------------------------------------------------- run it by hand
if __name__ == "__main__":
    # 2-D demo: 40 normal points in a cloud around (0, 0)
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, size=(40, 2))
    det = SVDDDetector(nu=0.1, scale=False, verbose=True).fit(X)

    print()
    for p in ([0, 0], [1, 1], [2.5, 0], [4, 4]):
        s = det.score(np.array([p], dtype=float))[0]
        print(f"point {p}: distance {s:.4f} vs R {det.radius:.4f} -> "
              f"{'ANOMALY' if s > det.radius else 'normal'}")
