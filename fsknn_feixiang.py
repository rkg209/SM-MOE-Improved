from sklearn.neighbors import NearestNeighbors
import numpy as np

def fsknn_feixiang(x, train_F, train_L, choice=0.6):
    mask = (x > choice)
    if not np.any(mask):
        return 1.0, 0

    # select only the chosen features
    X = train_F[:, mask]

    # fit 1-NN 
    nn = NearestNeighbors(n_neighbors=5, metric='euclidean')
    nn.fit(X)
    distances, indices = nn.kneighbors(X)

    # indices[:,0] is each point itself; indices[:,1] is its nearest other
    nbr_labels = train_L[indices[:, 1]]
    error = np.mean(nbr_labels != train_L)

    fs = int(mask.sum())
    return error, fs
