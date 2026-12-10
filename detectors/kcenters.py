import numpy as np


class KCentersDetector:

    # ------------------------------------------------------------ configuration
    def __init__(self, n_centers=5, scale=True, verbose=False):
        self.K = n_centers        # how many balls (hyperparameter, chosen by you)
        self.scale = scale        # put every feature on mean 0, std 1 first
        self.verbose = verbose    # print every step (for learning / debugging)

    # ------------------------------------------------------------ helper math
    @staticmethod
    def distance(A, B):
        """Euclidean distance from every row of A to every row of B. 
        ||x - c|| = sqrt( sum_j (x_j - c_j)^2 ) -> shape (len(A), len(B))"""
        return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))

    def nearest_center_distance(self, Z, centers):
        """Step 1: For every point, the distance to its NEAREST center (min over k)."""
        return self.distance(Z, centers).min(axis=1)

    # ------------------------------------------------------------ the steps
    def step0_pick_start(self, Z):
        """Step 0: the mean is used ONLY here, to pick a non-random first center.
        Centers must be real training points, so take the point closest to the mean."""
        mean = Z.mean(axis=0)
        d_to_mean = self.distance(Z, mean[None, :])[:, 0]
        start = int(d_to_mean.argmin())
        self._say(f"Step 0: mean = {np.round(mean, 2)}, "
                  f"closest point -> center 1 = point #{start}")
        return start

    def step2_pick_farthest(self, d_near):
        """Step 2: the worst-covered point (max over i) becomes the next center."""
        return int(d_near.argmax())

    # ------------------------------------------------------------ fit = learn the centers
    def fit(self, X):
        X = np.asarray(X, dtype=float)

        # scale features so no single feature dominates the distance
        if self.scale:
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0) + 1e-12
        else:
            self.mu, self.sd = 0.0, 1.0
        Z = (X - self.mu) / self.sd

        K = min(self.K, len(Z))
        chosen = [self.step0_pick_start(Z)]                    # Step 0

        while True:
            d_near = self.nearest_center_distance(Z, Z[chosen])   # Step 1
            self._say(f"  centers {self._show(Z[chosen])} -> "
                      f"distance to nearest center: {np.round(d_near, 2)}")
            if len(chosen) == K:                                  # Step 3: stop at K
                break
            nxt = self.step2_pick_farthest(d_near)                # Step 2
            self._say(f"  farthest point #{nxt} (distance {d_near[nxt]:.2f}) "
                      f"-> center {len(chosen) + 1}")
            chosen.append(nxt)

        self.center_index = chosen          # which training points are centers
        self.centers = Z[chosen]            # the centers themselves (scaled)
        self.radius = d_near.max()          # Step 4
        self._say(f"Step 4: radius = {self.radius:.2f}")
        return self

    # ------------------------------------------------------------ score = use them
    def score(self, X):
        Z = (np.asarray(X, dtype=float) - self.mu) / self.sd
        return self.nearest_center_distance(Z, self.centers)

    def is_anomaly(self, X):
        """Tax's own rule: outside every ball."""
        return self.score(X) > self.radius

    # ------------------------------------------------------------ printing helpers
    def _say(self, msg):
        if self.verbose:
            print(msg)

    def _show(self, C):
        return np.round(C * self.sd + self.mu, 2).ravel().tolist() if C.shape[1] == 1 \
            else f"{len(C)} centers"


# ---------------------------------------------------------------- demo
if __name__ == "__main__":
    # the worked example: points on a line, K = 3
    X = np.array([[0], [1], [2], [9], [10], [20]], dtype=float)
    det = KCentersDetector(n_centers=3, scale=False, verbose=True).fit(X)

    print("\ncenters:", det.centers.ravel().tolist(), " radius:", det.radius)
    new = np.array([[1.5], [5], [30]])
    for x, s, a in zip(new.ravel(), det.score(new), det.is_anomaly(new)):
        print(f"x = {x:5}: score {s:5.2f} -> {'ANOMALY' if a else 'normal'}")
