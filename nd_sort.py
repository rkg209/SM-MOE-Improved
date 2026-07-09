
import numpy as np

def nd_sort(*args):
    if len(args) == 2:
        PopObj = np.array(args[0])
        nSort = args[1]
    elif len(args) == 3:
        PopObj = np.array(args[0])
        PopCon = np.array(args[1])
        nSort = args[2]
        # Constrained case: Identify infeasible individuals
        infeasible = np.any(PopCon > 0, axis=1)
        if np.any(infeasible):
            # Set its objective vector to: max(PopObj, axis=0) + sum(max(0, PopCon), axis=1)
            max_obj = np.max(PopObj, axis=0)
            constraint_sum = np.sum(np.maximum(0, PopCon[infeasible]), axis=1)
            PopObj[infeasible, :] = np.tile(max_obj, (np.sum(infeasible), 1)) + \
                                    np.tile(constraint_sum[:, np.newaxis], (1, PopObj.shape[1]))
    else:
        raise ValueError("Invalid number of arguments. Use either 2 or 3 arguments.")

    # PopObj_unique: the unique objective vectors,
    # Loc: an array mapping each individual in PopObj to its unique row index.
    PopObj_unique, unique_indices, Loc = np.unique(PopObj, axis=0, return_index=True, return_inverse=True)
    
    Table = np.bincount(Loc)
    
    N = PopObj_unique.shape[0]  # number of unique individuals
    M = PopObj_unique.shape[1]  # number of objectives

    # Sort the unique objective matrix lexicographically.
    order = np.lexsort(np.flipud(PopObj_unique.T))
    sorted_PopObj = PopObj_unique[order, :]

    # Initialize front numbers for the sorted unique individuals (set to infinity)
    front_no_sorted = np.full(N, np.inf)
    max_f_no = 0

    # Continue assigning fronts until the total number of individuals assigned (counted via Table)
    while np.sum(Table[front_no_sorted < np.inf]) < min(nSort, len(Loc)):
        max_f_no += 1
        # Loop over individuals in the sorted order
        for i in range(N):
            if front_no_sorted[i] == np.inf:
                dominated = False
                # Check against individuals with already assigned front number equal to current max_f_no
                for j in range(i - 1, -1, -1):
                    if front_no_sorted[j] == max_f_no:
                        # Start comparing from the second objective
                        m = 1  
                        while m < M and sorted_PopObj[i, m] >= sorted_PopObj[j, m]:
                            m += 1
                        dominated = (m >= M)
                        if dominated or M == 2:
                            break
                if not dominated:
                    front_no_sorted[i] = max_f_no

    # Unsort the front numbers back to the original order of unique individuals.
    front_no_unsorted = np.empty_like(front_no_sorted)
    front_no_unsorted[order] = front_no_sorted

    # Map each original individual to the front number of its unique representative.
    final_front_no = front_no_unsorted[Loc]

    return final_front_no, max_f_no





































    """
    Perform non-dominated sorting using an efficient non-dominated sort (ENS).

    Usage:
      front_no, max_f_no = nd_sort(PopObj, nSort)
      front_no, max_f_no = nd_sort(PopObj, PopCon, nSort)

    Parameters:
        PopObj (np.ndarray): Matrix of objective values (each row is an individual).
        PopCon (np.ndarray, optional): Matrix of constraint values (each row is an individual).
                                       Only needed for constrained-domination.
        nSort (int or float): The number of individuals to be sorted at least.
                              Use np.inf to sort the whole population.

    Returns:
        front_no (np.ndarray): An array where front_no[i] is the front number assigned to individual i.
        max_f_no (int): The maximum (finite) front number assigned.
    """