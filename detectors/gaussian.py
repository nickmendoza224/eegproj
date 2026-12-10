import numpy as np


class GaussianDetector:
    def fit(self, X):
        self.mean = X.mean(axis=0)
        cov = np.cov(X, rowvar=Faxxxxxlse)
        cov = cov + 1e-6 * np.eye(X.shape[1])
        self.inv_cov = np.linalg.inv(cov)
        return self

    def score(self, X):
        diff = X - self.mean
        return np.sum((diff @ self.inv_cov) * diff, axis=1)


# ===========================================================================
# PROOF OF DERIVATION: toy-data notebook cells, kept here commented out.
# These cells compute the Gaussian model BY HAND (mean, variance, covariance,
# inverse, Mahalanobis distance D^2 = d^T S^-1 d) on 3 toy points before the
# same math was packaged into GaussianDetector above. Copied verbatim from
# the toy notebook; uncomment a cell (Cmd+/) to rerun it.
#
# Expected results (dividing by N = 3):
#   mu = [2, 3],  S = [[0.667, 0], [0, 2]],  S^-1 = [[1.5, 0], [0, 0.5]]
#   (0, 6): D^2 = 10.50, distance 3.24 sigma -> class B (seizure)
#   (1, 3): D^2 =  1.50, distance 1.22 sigma -> class A (normal)
# GaussianDetector.fit() uses np.cov (divides by N - 1) and gives D^2 = 7.00
# and 1.00 instead; np.cov(X, rowvar=False, bias=True) makes it match.
# ===========================================================================

# ---- Cell 1 - setup: toy points X, first feature x1 ----
# import numpy as np
#
# SQRT_2PI = np.sqrt(2 * np.pi)
# X = np.array([[1, 2], [3, 2], [2, 5]], dtype=float)   # toy points
# x1 = X[:, 0]  # first feature

# ---- Cell 2 - 1-D mean, variance and standard deviation by hand (feature x1) ----
# # ---- 1D: one feature ----
# def mean(v):
#     return sum(v) / len(v)
# def variance(v):
#     m = mean(v)
#     return sum((x - m) ** 2 for x in v) / len(v-1)
# def stddev(v):
#     return np.sqrt(variance(v))
#
# print(f"mean: {mean(x1)}")
# print(f"variance: {variance(x1):.3f}")
# print(f"stddev: {stddev(x1):.3f}")

# ---- Cell 3 - same statistics for feature 2 (y) ----
# x2 = X[:, 1]                      # column 1 = [2, 2, 5]
#
# print(f"mean y: {mean(x2)}")      # 3.0
# print(f"variance y: {variance(x2):.3f}")   # 2.000 (with / len(v))
# print(f"stddev y: {stddev(x2):.3f}")       # 1.414

# ---- Cell 4 - 1-D Gaussian pdf and its peak height ----
# import matplotlib.pyplot as plt
# mu_x, sig_x = mean(x1), stddev(x1)   # 2.0, 0.816
# mu_y, sig_y = mean(x2), stddev(x2)   # 3.0, 1.414
#
# def gauss_pdf(x, mu, sigma):
#     return (1 / (sigma * SQRT_2PI)) * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))
#
# print(f"x peak: {gauss_pdf(mu_x, mu_x, sig_x):.3f}")   # 0.489
# print(f"y peak: {gauss_pdf(mu_y, mu_y, sig_y):.3f}")   # 0.282

# ---- Cell 5 - same statistics on the 315-point blob data (needs `blob` loaded first) ----
# x1 = blob["col1"].to_numpy()     # x values (315 of them)
# x2 = blob["col2"].to_numpy()     # y values
#
# print(f"mean: {mean(x1):.3f}")
# print(f"variance: {variance(x1):.3f}")
# print(f"stddev: {stddev(x1):.3f}")
# print(f"mean y: {mean(x2):.3f}")
# print(f"variance y: {variance(x2):.3f}")
# print(f"stddev y: {stddev(x2):.3f}")
#
# mu_x, sig_x = mean(x1), stddev(x1)
# mu_y, sig_y = mean(x2), stddev(x2)
#
# print(f"x peak: {gauss_pdf(mu_x, mu_x, sig_x):.3f}")
# print(f"y peak: {gauss_pdf(mu_y, mu_y, sig_y):.3f}")

# ---- Cell 6 - plot the toy points with 1-sigma and 2-sigma ellipses ----
# import matplotlib.pyplot as plt
# from matplotlib.patches import Ellipse
#
# # ---- ellipse plot ----
# fig, ax = plt.subplots(figsize=(6, 6))
#
# for k, a in [(1, 0.35), (2, 0.15)]:
#     ax.add_patch(Ellipse((mu_x, mu_y),
#                          width=2 * k * sig_x,
#                          height=2 * k * sig_y,
#                          facecolor="tab:green", alpha=a,
#                          edgecolor="tab:green", label=f"{k} sigma"))
#
# ax.scatter(x1, x2, zorder=3, label="toy points")
# ax.scatter(mu_x, mu_y, marker="+", s=150, color="black", zorder=3, label="mean")
#
# ax.set_xlim(-1, 5); ax.set_ylim(-1, 7)
# ax.set_aspect("equal")
# ax.set_xlabel("x1"); ax.set_ylabel("y")
# ax.set_title("Toy points with 1 sigma and 2 sigma ellipses")
# ax.legend(); ax.grid(alpha=0.3)
# plt.show()

# ---- Cell 7 - trained model + Mahalanobis distance step by step (what GaussianDetector does) ----
# # ---- trained model (from the 3 toy points) ----
# mu = X.mean(axis=0)                     # mean point: [2, 3]
# D = X - mu                              # offsets of the training points
# S = D.T @ D / len(X)                    # covariance matrix: [[0.667, 0], [0, 2]]
# S_inv = np.linalg.inv(S)                # inverse: [[1.5, 0], [0, 0.5]]
#
# ALPHA = 2.0                             # decision boundary: 2-sigma ellipse
#
# # ---- test points ----
# tests = [(0, 6), (1, 3)]
#
# for p in tests:
#     p = np.array(p, dtype=float)
#
#     d = p - mu                          # step 1: offset vector (point - mean)
#     Sd = S_inv @ d                      # step 2: Sigma^-1 times d (rescale)
#     D2 = d @ Sd                         # step 3: d^T times that -> one number
#     dist = np.sqrt(D2)                  # step 4: square root -> sigmas from center
#
#     label = "class B (seizure)" if dist > ALPHA else "class A (normal)"
#
#     print(f"point {p}")
#     print(f"  d = p - mu      = {d}")
#     print(f"  Sigma^-1 @ d    = {Sd}")
#     print(f"  D^2 = d^T S^-1 d = {D2:.2f}")
#     print(f"  distance        = {dist:.2f} sigma -> {label}\n")

# ---- Cell 8 - nearest-neighbor ratio d1/d2 by hand (what NNRatioDetector does) ----
# RATIO_CUT = .5                          # flag if x is farther than the data's own spacing
#
# def dist(a, b):                          # plain Euclidean distance
#     return np.sqrt(np.sum((a - b) ** 2))
#
# tests = [(0, 6), (1, 3)]
#
# for p in tests:
#     p = np.array(p, dtype=float)
#
#     # steps 1-2: nearest training point to p
#     d_to_train = np.array([dist(p, xi) for xi in X])
#     n = int(np.argmin(d_to_train))       # index of x_n
#     d1 = d_to_train[n]
#
#     # steps 3-4: nearest training point to x_n (skip itself)
#     d_from_n = np.array([dist(X[n], xj) for xj in X])
#     d_from_n[n] = np.inf                 # don't let x_n match itself
#     nn = int(np.argmin(d_from_n))        # index of x_nn
#     d2 = d_from_n[nn]
#
#     # step 5: compare
#     ratio = d1 / d2
#     label = "class B (seizure)" if ratio > RATIO_CUT else "class A (normal)"
#
#     print(f"point {p}")
#     print(f"  distances to training points = {d_to_train.round(2)}")
#     print(f"  x_n  = {X[n]},  d1 = {d1:.2f}")
#     print(f"  x_nn = {X[nn]}, d2 = {d2:.2f}")
#     print(f"  ratio d1/d2 = {ratio:.2f} -> {label}\n")

# ---- Cell 9 - axis-aligned sigma distance, classify, and plot the decision boundary ----
# from matplotlib.patches import Ellipse
#
# ALPHA = 2.0                                   # decision boundary: the 2-sigma ellipse
#
# def distance(px, py):
#     zx = (px - mu_x) / sig_x                  # x offset in sigma units
#     zy = (py - mu_y) / sig_y                  # y offset in sigma units
#     return np.sqrt(zx ** 2 + zy ** 2)
#
# def classify(px, py):
#     d = distance(px, py)
#     label = "class B (seizure)" if d > ALPHA else "class A (normal)"
#     return d, label
#
# tests = [(0, 6), (1, 3)]
# for px, py in tests:
#     d, label = classify(px, py)
#     print(f"({px}, {py}): d = {d:.2f} sigma -> {label}")
#
# # ---- plot the model and the test points ----
# fig, ax = plt.subplots(figsize=(6, 6))
# ax.add_patch(Ellipse((mu_x, mu_y), 2*sig_x, 2*sig_y,
#                      facecolor="tab:green", alpha=0.3, label="1 sigma"))
# ax.add_patch(Ellipse((mu_x, mu_y), 2*ALPHA*sig_x, 2*ALPHA*sig_y, fill=False,
#                      edgecolor="black", linewidth=2,
#                      label=f"decision boundary (alpha = {ALPHA} sigma)"))
# ax.scatter(x1, x2, color="tab:blue", zorder=3, label="training points")
# ax.scatter(mu_x, mu_y, marker="+", s=150, color="black", zorder=3, label="mean")
#
# for px, py in tests:
#     d, label = classify(px, py)
#     color = "red" if d > ALPHA else "blue"
#     ax.scatter(px, py, s=120, marker="s", color=color, zorder=4)
#     ax.plot([mu_x, px], [mu_y, py], linestyle=":", color=color)      # distance line
#     ax.annotate(f"({px},{py})  d={d:.2f}", (px, py),
#                 textcoords="offset points", xytext=(8, 8))
#
# ax.set_xlim(-2, 6); ax.set_ylim(-1, 7.5); ax.set_aspect("equal")
# ax.set_xlabel("x1"); ax.set_ylabel("y")
# ax.set_title("Solution 1: if d(x, mu) > alpha -> seizure")
# ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
# plt.show()
