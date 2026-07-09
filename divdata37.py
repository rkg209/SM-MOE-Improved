import numpy as np
import scipy.io as sio
from sklearn.model_selection import KFold

def divdata37(dataName):
    # Construct the file path and load the .mat file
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
    
    # Normalize the data column-wise
    maxV = np.max(dataMat, axis=0)
    minV = np.min(dataMat, axis=0)
    range_val = maxV - minV
    range_val[range_val == 0] = 1 
    newdataMat = (dataMat - minV) / range_val
    
    # Create 10-fold indices similar to MATLAB's crossvalind('Kfold', length(lab), 10)
    n_samples = len(lab)
    folds = np.empty(n_samples, dtype=int)
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    for fold, (_, test_index) in enumerate(kf.split(np.arange(n_samples)), start=1):
        folds[test_index] = fold
        
    # Determine test indices: folds 1, 2, or 3
    test_site = np.where((folds == 1) | (folds == 2) | (folds == 3))[0]
    test_F = newdataMat[test_site, :]
    test_L = lab[test_site]
    
    # Determine training indices: folds not 1, 2, or 3
    train_site = np.where((folds != 1) & (folds != 2) & (folds != 3))[0]
    train_F = newdataMat[train_site, :]
    train_L = lab[train_site]
    
    return train_F, train_L, test_F, test_L






































    """
    Load and split the dataset for the given dataName.
    
    The .mat file is expected to be located in the "dataset" directory and contain:
        - 'ins': the feature matrix.
        - 'lab': the label vector.
    
    The function normalizes the feature matrix column-wise to [0, 1] and then
    partitions the data using 10-fold cross-validation. Data from folds 1, 2, and 3
    are used for testing, and the remaining folds for training.
    
    Parameters:
        dataName (str): Name of the dataset (without extension).
        
    Returns:
        train_F (np.ndarray): Normalized training features.
        train_L (np.ndarray): Training labels.
        test_F (np.ndarray): Normalized testing features.
        test_L (np.ndarray): Testing labels.
    """