import numpy as np

def tournament_selection(K, N, *fitness_arrays):
    fitness_arrays = [np.asarray(f).flatten() for f in fitness_arrays]
    n = len(fitness_arrays[0])
    for f in fitness_arrays:
        if len(f) != n:
            raise ValueError("All fitness arrays must have the same length.")

    # Create a matrix where each column corresponds to one fitness criterion.
    keys = tuple(f for f in fitness_arrays[::-1])
    sorted_indices = np.lexsort(keys)
    
    # Create a ranking array so that rank[i] gives the lexicographic rank of candidate i.
    rank = np.empty(n, dtype=int)
    rank[sorted_indices] = np.arange(n)

    # Generate random tournaments: a matrix of shape (K, N) with random candidate indices (0-indexed)
    Parents = np.random.randint(0, n, size=(K, N))
    
    # For each tournament (each column), select the candidate with the minimum rank.
    best_idx = np.argmin(rank[Parents], axis=0)
    indices = Parents[best_idx, np.arange(N)]
    
    return indices













    """
    Performs K-tournament selection based on lexicographic ordering of fitness arrays.

    Parameters:
        K (int): Number of candidates in each tournament.
        N (int): Number of selections (tournaments) to perform.
        *fitness_arrays: One or more 1D numpy arrays of fitness values. 
                         The first array is considered the primary criterion, 
                         the second is used as a tie-breaker, and so on.

    Returns:
        indices (numpy.ndarray): A 1D array of selected candidate indices (length N).
    """