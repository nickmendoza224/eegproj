#Actual function for
import numpy as np


def log_power(rec):
    power = rec.data.var(axis=2)      # epochs x channels
    return np.log(power + 1e-12)