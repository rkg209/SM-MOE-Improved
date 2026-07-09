import numpy as np
import scipy.io as sio
from sklearn.model_selection import KFold
import pickle
import os

def divdata10fold(dataName, iter, fold=10):
    # Construct file path and load the .mat file
    file_path = f"dataset/{dataName}.mat"
    mat_data = sio.loadmat(file_path)

    X="X"
    Y="Y"
    
    if dataName=="9Tumor":
        X="ins"
        Y="lab"

    # Extract features and labels
    dataMat = mat_data[X]
    lab = mat_data[Y].flatten()  
    
    n_samples = dataMat.shape[0]
    
    # Normalize the feature matrix column-wise to [0, 1]
    minV = np.min(dataMat, axis=0)
    maxV = np.max(dataMat, axis=0)
    range_val = maxV - minV
    range_val[range_val == 0] = 1 
    newdataMat = (dataMat - minV) / range_val
    
    # File to save/load the fold indices
    indices_file = f"Indices_{dataName}.pkl"
    
    # If iter % 10 == 1, generate new indices and save them; otherwise, load indices.
    if iter % 10 == 1:
        kf = KFold(n_splits=fold, shuffle=True, random_state=42)
        Indices = np.empty(n_samples, dtype=int)
        # We assign a fold label (from 1 to fold) for each sample.
        for fold_idx, (_, test_idx) in enumerate(kf.split(np.arange(n_samples)), start=1):
            Indices[test_idx] = fold_idx
        # Save the generated indices to a file
        with open(indices_file, "wb") as f:
            pickle.dump(Indices, f)
    else:
        if os.path.exists(indices_file):
            with open(indices_file, "rb") as f:
                Indices = pickle.load(f)
        else:
            # If the file doesn't exist, generate indices as above.
            kf = KFold(n_splits=fold, shuffle=True, random_state=42)
            Indices = np.empty(n_samples, dtype=int)
            for fold_idx, (_, test_idx) in enumerate(kf.split(np.arange(n_samples)), start=1):
                Indices[test_idx] = fold_idx
    
    # Determine which fold to use as the test set.
    test_fold = 10 if iter % 10 == 0 else iter % 10
    
    # Select test indices (where Indices equals test_fold) and training indices (complement)
    test_indices = np.where(Indices == test_fold)[0]
    train_indices = np.where(Indices != test_fold)[0]
    
    test_F = newdataMat[test_indices, :]
    test_L = lab[test_indices]
    train_F = newdataMat[train_indices, :]
    train_L = lab[train_indices]
    
    return train_F, train_L, test_F, test_L
























    """
    Load, normalize, and split a dataset into training and testing sets using 10-fold cross-validation.
    
    The .mat file is expected to be located in the "dataset" directory and contain:
        - 'ins': the feature matrix.
        - 'lab': the label vector.
    
    If iter % 10 == 1, new fold indices are generated and saved to "Indices.pkl". For other iterations,
    the indices are loaded from that file.
    
    For splitting:
      - If iter % 10 == 0, samples with fold label 10 form the test set.
      - Otherwise, samples with fold label equal to iter % 10 form the test set.
      - The remainder forms the training set.
    
    Parameters:
        dataName (str): Name of the dataset (without extension).
        iter (int): Current iteration number.
        fold (int): Number of folds for cross-validation (default is 10).
        
    Returns:
        train_F (np.ndarray): Normalized training features.
        train_L (np.ndarray): Training labels.
        test_F (np.ndarray): Normalized testing features.
        test_L (np.ndarray): Testing labels.
    """