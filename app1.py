# app.py
import streamlit as st
import numpy as np
import math
import random

from divdata10fold import divdata10fold
from fsknn_feixiang import fsknn_feixiang
from nd_sort        import nd_sort
from tournament_selection import tournament_selection
from mi_test        import mi_test

st.title("SM‑MOEA Real‑Time Progress")
st.markdown("Click **Run** once you’ve chosen your settings on the left.")

# ◀️ Sidebar controls
dataset = st.sidebar.selectbox("Dataset", [
    "LUNG","GLIOMA","Leukemia_1","DLBCL","9Tumor",
    "Brain_Tumor_1","CARCINOM","Brain_Tumor_2",
    "Leukemia_3","CLL_SUB_111","11_Tumor"
])
popsize = st.sidebar.number_input("Population size",   min_value=10,  max_value=500, value=100)
gens    = st.sidebar.number_input("Generations",       min_value=10,  max_value=500, value=100)
# choice is now hard‑coded to 0.6, so no slider

if st.sidebar.button("Run SM‑MOEA"):
    # 1) load data (LOOCV fold=10, run=1)
    train_F, train_L, test_F, test_L = divdata10fold(dataset, 1, fold=10)
    choice = 0.6

    # pack config
    config = {
        'maxFES': gens,
        'sizep': popsize,
        'CNTTIME': gens,  # single call so total evals = gens
        'choice': choice
    }

    # ───── Initialization ─────
    dim = train_F.shape[1]
    # a) compute dimFitness via 1‑D Pareto on unit vectors
    pop0   = np.eye(dim, dtype=float)
    dimfit = np.zeros((dim, 2))
    for m in range(dim):
        e, f = fsknn_feixiang(pop0[m], train_F, train_L, choice)
        dimfit[m] = [e, f]
    fronts_feat, _ = nd_sort(dimfit, dim)
    dimFitness     = fronts_feat.copy()

    # b) init population masks
    Dec  = np.ones((popsize, dim), dtype=bool)
    Mask = np.zeros((popsize, dim), dtype=bool)
    for i in range(popsize):
        k   = math.ceil(random.random() * dim)
        idx = tournament_selection(2, k, dimFitness)
        Mask[i, idx] = True
    off = Dec & Mask

    # c) evaluate initial population
    ofit = np.zeros((popsize, 2))
    for i in range(popsize):
        e, f = fsknn_feixiang(off[i].astype(float), train_F, train_L, choice)
        ofit[i] = [e, f]
    fronts, _   = nd_sort(ofit, popsize)
    is_elite    = (fronts == 1)
    pareto      = ofit[is_elite]
    paretoAVE   = np.array([pareto[:,0].mean(), pareto[:,1].mean()])

    # d) compute initial MI, DR, bitImportance
    MI            = np.array([mi_test(train_F[:, j], train_L) for j in range(dim)])
    DR            = np.array([np.sum(fronts>fronts[i]) for i in range(popsize)])/popsize
    bitImportance = np.outer(DR, MI)/(MI.sum()*popsize)

    # ───── Set up live charts & progress bar ─────
    progress   = st.progress(0)
    err_chart  = st.line_chart({"Avg Error":[paretoAVE[0]]})
    feat_chart = st.line_chart({"Avg Features":[paretoAVE[1]]})

    # ───── Evolutionary Loop ─────
    initThres = 1.0
    thres     = 0.1
    for gen in range(1, gens+1):
        off_prev  = off.copy()
        new_off   = off.copy()
        elite_idxs= np.where(is_elite)[0]

        # 1) Dimensionality reduction + repair
        for i in range(popsize):
            if is_elite[i]:
                continue
            cur_mask  = off[i].copy()
            peer      = random.choice(elite_idxs)
            peer_mask = off[peer]
            ave_bit   = bitImportance[i].mean()
            diff      = ave_bit - bitImportance[i]
            p_flip    = (1.0/(1+np.exp(-5*diff))) * (initThres * math.exp(-thres*gen))
            r         = np.random.rand(dim)
            to_zero   = cur_mask & (r < p_flip)
            new_off[i,to_zero] = False
            for j in range(dim):
                if bitImportance[i,j] > bitImportance[peer,j]:
                    new_off[i,j] = cur_mask[j]
                else:
                    prob = bitImportance[peer,j] - bitImportance[i,j]
                    if bitImportance[peer,j]>0 and random.random() < (prob/bitImportance[peer,j]):
                        new_off[i,j] = peer_mask[j]

        off = new_off

        # 2) Evaluate
        for i in range(popsize):
            e, f = fsknn_feixiang(off[i].astype(float), train_F, train_L, choice)
            ofit[i] = [e, f]
        fronts, _ = nd_sort(ofit, popsize)
        is_elite  = (fronts == 1)
        pareto    = ofit[is_elite]
        oldAVE    = paretoAVE.copy()
        paretoAVE = np.array([pareto[:,0].mean(), pareto[:,1].mean()])

        # 3) Update DR & bitImportance
        DR = np.array([np.sum(fronts>fronts[i]) for i in range(popsize)])/popsize
        if paretoAVE[0] >= oldAVE[0]:
            bitImportance = 0.7*bitImportance + \
                0.3*np.outer(DR, MI)/(MI.sum()*popsize)
        else:
            reward = math.exp((4/5)/math.sqrt(2))
            punish = math.exp((-1/5)/math.sqrt(2))
            for i in range(popsize):
                for j in range(dim):
                    if off_prev[i,j] != off[i,j]:
                        bitImportance[i,j] *= (reward if off[i,j] else punish)

        # 4) Update UI
        err_chart.add_rows({"Avg Error":[paretoAVE[0]]})
        feat_chart.add_rows({"Avg Features":[paretoAVE[1]]})
        progress.progress(int(100*gen/gens))

    st.success("Done!")
