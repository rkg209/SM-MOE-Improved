import numpy as np
from sklearn.metrics import mutual_info_score

def mi_test(a, b):
    a = np.ravel(a).astype(int)
    b = np.ravel(b).astype(int)
    # If your inputs are floats you can discretize them first:
    # e.g. a = np.floor(255 * (a - a.min()) / (a.max() - a.min() + 1e-12)).astype(int)

    # mutual_info_score works on 1D integer arrays
    return mutual_info_score(a, b)
