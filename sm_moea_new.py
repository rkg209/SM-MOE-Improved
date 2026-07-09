import numpy as np
import time, math, random

from fsknn_feixiang       import fsknn_feixiang
from nd_sort              import nd_sort
from tournament_selection import tournament_selection
from mi_test              import mi_test

def sm_moea(train_F, train_L, cnti, config):
    """
    Surrogate-assisted MOEA (SM-MOEA) combining:
      • FI: mRMR‐style Feature Importance
      • BI: Empirical‐success‐rate Bit Importance
      • FP: Quantile‐based Feature Pruning
    """
    print("SM_MOEA Updated")
    start_time = time.time()

    maxFES  = config['maxFES']
    sizep   = config['sizep']
    CNTTIME = config['CNTTIME']
    choice  = config['choice']

    dim  = train_F.shape[1]
    ofit = np.zeros((sizep, 2))

    # ─── 1) INITIALIZE dimFitness via 1-D Pareto on unit vectors ───
    pop0   = np.eye(dim, dtype=float)
    dimfit = np.zeros((dim, 2))
    for m in range(dim):
        e,f = fsknn_feixiang(pop0[m,:], train_F, train_L, choice)
        dimfit[m,0], dimfit[m,1] = e, f
    fronts_feat,_ = nd_sort(dimfit, dim)
    dimFitness   = fronts_feat.copy()

    # ─── 2) INITIALIZE POPULATION ───
    Dec  = np.ones((sizep, dim), dtype=bool)
    Mask = np.zeros((sizep, dim), dtype=bool)
    for i in range(sizep):
        k   = math.ceil(random.random()*dim)
        idx = tournament_selection(2, k, dimFitness)
        Mask[i, idx] = True
    off = Dec & Mask

    # ─── 3) EVALUATE INITIAL POP ───
    for i in range(sizep):
        e,f = fsknn_feixiang(off[i,:].astype(float), train_F, train_L, choice)
        ofit[i,0], ofit[i,1] = e, f
    fronts,_  = nd_sort(ofit[:,:2], sizep)
    is_elite  = (fronts==1)
    pareto    = ofit[is_elite]
    paretoAVE = np.array([pareto[:,0].mean(), pareto[:,1].mean()])

    # ─────────────── 4) mRMR‐STYLE FI ───────────────
    # 4.1) relevance = MI(feature, class)
    MI_class = np.array([mi_test(train_F[:,j], train_L) for j in range(dim)])
    # 4.2) pick top‐K by MI_class as S
    K = min(10, dim)
    S_idx = np.argsort(-MI_class)[:K]
    # 4.3) redundancy = avg MI(feature, S)
    MI_red = np.zeros(dim)
    for j in range(dim):
        pairwise = [mi_test(train_F[:,j], train_F[:,k]) for k in S_idx]
        MI_red[j] = np.mean(pairwise)
    # 4.4) mRMR score = rel - red, normalize [0,1]
    FI = MI_class - MI_red
    FI = (FI - FI.min())/(FI.max()-FI.min()+1e-12)

    # ─────────────── 5) INITIAL BI STATE ───────────────
    MI = MI_class  # still handy for stats
    DR = np.array([np.sum(fronts>fronts[i]) for i in range(sizep)])/sizep
    succ_trials  = np.zeros((sizep,dim))
    succ_success = np.zeros((sizep,dim))
    succRate     = np.ones((sizep,dim))
    bitImportance = (DR[:,None] * FI[None,:] * succRate)/(FI.sum()*sizep)

    # ─────────────── 6) HISTORY BUFFERS ───────────────
    tErr  = np.zeros(maxFES)
    tFea  = np.zeros(maxFES)
    tBest = np.zeros(maxFES)
    tTh   = np.zeros(maxFES)

    # ─── 7) EVOLUTIONARY LOOP ───
    FES = 1
    # quantile schedule params
    max_q, min_q = 0.20, 0.05

    while FES <= maxFES:
        prev_off   = off.copy()
        prev_errs  = ofit[:,0].copy()
        new_off    = off.copy()
        elites     = np.nonzero(is_elite)[0]

        # FP: compute how many to drop
        qt = max_q - (max_q-min_q)*(FES-1)/(maxFES-1)
        n_drop = int(math.floor(qt*dim))
        extTemp = 0

        for i in range(sizep):
            if is_elite[i]: continue

            cur_mask = off[i]
            peer     = random.choice(elites)
            peer_mask= off[peer]

            # 1) DROP the bottom‐n_drop bits by bitImportance
            if n_drop>0:
                worst = np.argsort(bitImportance[i])[:n_drop]
                new_off[i,worst] = False
                extTemp += len(worst)

            # 2) REPAIR
            for j in range(dim):
                bi_i   = bitImportance[i,j]
                bi_p   = bitImportance[peer,j]
                if bi_i > bi_p:
                    new_off[i,j] = cur_mask[j]
                else:
                    diff = bi_p - bi_i
                    if bi_p>0 and random.random() < (diff/bi_p):
                        new_off[i,j] = peer_mask[j]

        off = new_off
        tTh[FES-1] = extTemp/(dim*sizep)

        # ─── EVALUATE ───
        for i in range(sizep):
            e,f = fsknn_feixiang(off[i,:].astype(float),
                                 train_F, train_L, choice)
            ofit[i,0], ofit[i,1] = e,f

        # update fronts & elites
        fronts,_  = nd_sort(ofit[:,:2], sizep)
        is_elite  = (fronts==1)
        pareto    = ofit[is_elite]
        oldAVE    = paretoAVE.copy()
        paretoAVE = np.array([pareto[:,0].mean(),
                              pareto[:,1].mean()])

        # update DR
        DR = np.array([np.sum(fronts>fronts[i]) for i in range(sizep) ])/sizep

        # BI: empirical‐rate update
        new_errs = ofit[:,0]
        for i in range(sizep):
            for j in range(dim):
                if prev_off[i,j] != off[i,j]:
                    succ_trials[i,j]  += 1
                    if new_errs[i] < prev_errs[i]:
                        succ_success[i,j]+= 1
        # recompute succRate
        succRate = np.divide(succ_success, succ_trials,
                            out=np.zeros_like(succ_success),
                            where=succ_trials>0)

        # recompute bitImportance
        bitImportance = (DR[:,None] * FI[None,:] * succRate)/(FI.sum()*sizep)

        # record history
        best_err     = ofit[:,0].min()
        tErr[FES-1]  = paretoAVE[0]
        tFea[FES-1]  = paretoAVE[1]
        tBest[FES-1]= best_err

        # print progress
        pct = 100.0 * (((cnti-1)*maxFES)+(FES))/(CNTTIME)
        print(f"PRG: {pct:.1f}%-- GEN:{FES:2d}  "
              f"Err:{paretoAVE[0]:.5f} F:{paretoAVE[1]:.2f} "
              f"Best:{best_err:.5f} Thres:{tTh[FES-1]:.5f}")

        FES += 1

    elapsed = time.time() - start_time
    return (
        ofit[is_elite],                       # solution front
        elapsed,                              # runtime
        off,                                  # final masks
        ofit,                                 # all objectives
        np.where(is_elite)[0],               # elite indices
        paretoAVE,                            # final averages
        [tErr,tFea,tBest,tTh],               # histories
        bitImportance                        # final BI
    )
