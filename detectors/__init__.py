from .gaussian import GaussianDetector
from .gmm import GMMDetector
from .parzen import ParzenDetector
from .nn_ratio import NNRatioDetector
from .kcenters import KCentersDetector
from .svdd import SVDDDetector

# Every detector has the same two methods: fit(X_normal) and score(X).
# The app shows these names in its dropdown.
DETECTORS = {
    "Gaussian (K = 1)": GaussianDetector,
    "GMM (EM, K = 3)": GMMDetector,
    "Parzen window": ParzenDetector,
    "Nearest-neighbor ratio": NNRatioDetector,
    "K-centers (K = 5)": KCentersDetector,
    "SVDD (support vector data description)": SVDDDetector,
}
