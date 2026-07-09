import numpy as np
import time
import math
import random

from fsknn_feixiang import fsknn_feixiang
from nd_sort import nd_sort
from tournament_selection import tournament_selection
from mi_test import mi_test

def sm_moea(train_F, train_L, cnti, config):
    """
    Surrogate-assisted Multi-Objective EA (SM-MOEA).
    """
    print("SM_MOEA Original")
    start_time = time.time()

    maxFES  = config['maxFES']
    sizep   = config['sizep']
    CNTTIME = config['CNTTIME']
    choice  = config['choice']

    dim   = train_F.shape[1]
    ofit  = np.zeros((sizep, 2))
    initThres = 1.0
    thres     = 0.1

    # --- Initialization of dimFitness via 1-D Pareto ranks ---
    pop0    = np.eye(dim, dtype=float)
    dimfit  = np.zeros((dim, 2))
    for m in range(dim):
        e, f = fsknn_feixiang(pop0[m, :], train_F, train_L, choice)
        dimfit[m, 0], dimfit[m, 1] = e, f
    fronts_feat, _ = nd_sort(dimfit, dim)
    dimFitness    = fronts_feat.copy()

    # --- Initialize population masks ---
    Dec  = np.ones((sizep, dim), dtype=bool)
    Mask = np.zeros((sizep, dim), dtype=bool)
    for i in range(sizep):
        k   = math.ceil(random.random() * dim)
        idx = tournament_selection(2, k, dimFitness)
        Mask[i, idx] = True
    off = Dec & Mask

    # --- Evaluate initial population ---
    for i in range(sizep):
        e, f = fsknn_feixiang(off[i, :].astype(float), train_F, train_L, choice)
        ofit[i, 0], ofit[i, 1] = e, f
    fronts, _ = nd_sort(ofit[:, :2], sizep)
    is_elite  = (fronts == 1)
    pareto    = ofit[is_elite]
    paretoAVE = np.array([pareto[:, 0].mean(), pareto[:, 1].mean()])

    # --- Compute MI, initial DR and bitImportance ---
    MI            = np.array([mi_test(train_F[:, j], train_L) for j in range(dim)])
    DR            = np.array([np.sum(fronts > fronts[i]) for i in range(sizep)]) / sizep
    bitImportance = np.outer(DR, MI) / (MI.sum() * sizep)

    # --- History buffers ---
    tAveError = np.zeros(maxFES)
    tAveFea   = np.zeros(maxFES)
    tErBest   = np.zeros(maxFES)
    tThres    = np.zeros(maxFES)

    # --- Evolutionary loop ---
    FES = 1
    while FES <= maxFES:
        # snapshot before changes
        off_prev = off.copy()

        extTemp    = 0.0
        new_off    = off.copy()
        elite_idxs = np.nonzero(is_elite)[0]

        # Dimensionality reduction + repair
        for i in range(sizep):
            if is_elite[i]:
                continue

            cur_mask  = off[i].copy()
            peer_idx  = random.choice(elite_idxs)
            peer_mask = off[peer_idx]

            ave_bit   = bitImportance[i].mean()
            diff      = ave_bit - bitImportance[i]
            # flip probability for each bit
            p_flip    = (1.0 / (1.0 + np.exp(-5 * diff))) * (initThres * math.exp(-thres * FES))
            r         = np.random.rand(dim)

            # 1) flip some 1s to 0s
            to_zero   = cur_mask & (r < p_flip)
            new_off[i, to_zero] = False
            extTemp  += p_flip.sum()

            # 2) repair step, feature‐wise
            for j in range(dim):
                if bitImportance[i, j] > bitImportance[peer_idx, j]:
                    new_off[i, j] = cur_mask[j]
                else:
                    prob = bitImportance[peer_idx, j] - bitImportance[i, j]
                    if bitImportance[peer_idx, j] > 0 and random.random() < (prob / bitImportance[peer_idx, j]):
                        new_off[i, j] = peer_mask[j]

        off = new_off
        tThres[FES-1] = extTemp / (dim * sizep)

        # Evaluate
        for i in range(sizep):
            e, f = fsknn_feixiang(off[i, :].astype(float), train_F, train_L, choice)
            ofit[i, 0], ofit[i, 1] = e, f

        fronts, _ = nd_sort(ofit[:, :2], sizep)
        is_elite  = (fronts == 1)
        pareto    = ofit[is_elite]
        oldAVE    = paretoAVE.copy()
        paretoAVE = np.array([pareto[:,0].mean(), pareto[:,1].mean()])

        # Update DR
        DR = np.array([np.sum(fronts > fronts[i]) for i in range(sizep)]) / sizep

        # Update bitImportance
        if paretoAVE[0] >= oldAVE[0]:
            # smoothing update
            
            bitImportance = 0.7*bitImportance + \
                0.3*np.outer(DR, MI)/(MI.sum()*sizep)
        else:
            # reward / punish according to bits that actually flipped
            reward = math.exp((4.0/5.0)/math.sqrt(2.0))
            punish = math.exp((-1.0/5.0)/math.sqrt(2.0))
            for i in range(sizep):
                for j in range(dim):
                    if off_prev[i,j] != off[i,j]:
                        # 0->1 ⇒ reward
                        if off_prev[i,j] < off[i,j]:
                            bitImportance[i,j] *= reward
                        # 1->0 ⇒ punish
                        else:
                            bitImportance[i,j] *= punish

        # Record history
        best_err        = ofit[:,0].min()
        tAveError[FES-1] = paretoAVE[0]
        tAveFea[FES-1]   = paretoAVE[1]
        tErBest[FES-1]   = best_err

        # Progress print
        pct = 100.0 * (((cnti-1)*maxFES) + FES) / CNTTIME
        print(f"PRG: {pct:.1f}%-- GEN: {FES:2d}  "
              f"Error: {paretoAVE[0]:.5f}  F: {paretoAVE[1]:.2f}  "
              f"ErBest: {best_err:.5f}  thres: {tThres[FES-1]:.5f}")

        FES += 1

    elapsed = time.time() - start_time
    return (
        ofit[is_elite],                        # solution
        elapsed,                               # time
        off,                                   # final masks
        ofit,                                  # all objective values
        np.where(is_elite)[0],                # indices of elites
        paretoAVE,                             # final pareto averages
        [tAveError, tAveFea, tErBest, tThres], # histories
        bitImportance
    )
