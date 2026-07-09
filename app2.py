# streamlit_app.py
import streamlit as st
import numpy as np
import math
import random
import time

# your existing building‑blocks
from divdata10fold            import divdata10fold
from fsknn_feixiang           import fsknn_feixiang
from nd_sort                  import nd_sort
from tournament_selection     import tournament_selection
from mi_test                  import mi_test

st.title("SM‑MOEA Updated Live Progress")

# sidebar params
dataset = st.sidebar.selectbox("Dataset", [
    "LUNG","GLIOMA","Leukemia_1","DLBCL","9Tumor",
    "Brain_Tumor_1","CARCINOM","Brain_Tumor_2",
    "Leukemia_3","CLL_SUB_111","11_Tumor"
])
popsize = st.sidebar.number_input("Population size",  min_value=10, max_value=500, value=100)
gens    = st.sidebar.number_input("Generations",      min_value=10, max_value=500, value=100)
# choice  = st.sidebar.slider("Feature‐threshold (choice)", min_value=0.0, max_value=1.0, value=0.6)
choice=0.6

if st.sidebar.button("Run SM‑MOEA"):
    # 1) load your data
    train_F, train_L, test_F, test_L = divdata10fold(dataset, 1, fold=10)
    dim = train_F.shape[1]

    # 2) init 1‑D Pareto on unit vectors → dimFitness
    pop0   = np.eye(dim)
    dimfit = np.zeros((dim,2))
    for m in range(dim):
        e,f = fsknn_feixiang(pop0[m], train_F, train_L, choice)
        dimfit[m] = [e,f]
    fronts_feat,_ = nd_sort(dimfit, dim)
    dimFitness    = fronts_feat.copy()

    # 3) init pop masks
    Dec  = np.ones((popsize,dim),dtype=bool)
    Mask = np.zeros((popsize,dim),dtype=bool)
    for i in range(popsize):
        k   = math.ceil(random.random()*dim)
        idx = tournament_selection(2, k, dimFitness)
        Mask[i, idx] = True
    off = Dec & Mask

    # 4) eval init pop
    ofit       = np.zeros((popsize,2))
    for i in range(popsize):
        e,f = fsknn_feixiang(off[i].astype(float), train_F, train_L, choice)
        ofit[i] = [e,f]
    fronts,_  = nd_sort(ofit, popsize)
    is_elite  = (fronts==1)
    pareto    = ofit[is_elite]
    paretoAVE = np.array([pareto[:,0].mean(), pareto[:,1].mean()])

    # 5) compute FI and initial BI
    MI_class    = np.array([mi_test(train_F[:,j], train_L) for j in range(dim)])
    DR          = np.array([np.sum(fronts>fronts[i]) for i in range(popsize)])/popsize
    FI_norm     = (MI_class - MI_class.min())/(MI_class.max()-MI_class.min()+1e-12)
    bitImp      = np.outer(DR, FI_norm)/(FI_norm.sum()*popsize)

    # 6) set up charts & progress
    progress   = st.progress(0)
    err_chart  = st.line_chart({"Avg Error":[paretoAVE[0]]})
    feat_chart = st.line_chart({"Avg Features":[paretoAVE[1]]})

    # 7) evolutionary loop
    initThres = 1.0
    thresDec  = 0.1
    for gen in range(1, gens+1):
        off_prev   = off.copy()
        ofit_prev  = ofit[:,0].copy()

        # a) reduction + repair
        new_off    = off.copy()
        elite_idxs = np.nonzero(is_elite)[0]
        ave_bits   = bitImp.mean(axis=1)

        for i in range(popsize):
            if is_elite[i]:
                continue

            cur_mask   = off[i].copy()
            peer       = random.choice(elite_idxs)
            peer_mask  = off[peer]

            diff       = ave_bits[i] - bitImp[i]
            p_flip     = (1/(1+np.exp(-5*diff))) * (initThres*math.exp(-thresDec*gen))
            r          = np.random.rand(dim)

            # flip some 1→0
            to_zero    = cur_mask & (r < p_flip)
            new_off[i,to_zero] = False

            # repair
            for j in range(dim):
                if bitImp[i,j] > bitImp[peer,j]:
                    new_off[i,j] = cur_mask[j]
                else:
                    prob = bitImp[peer,j] - bitImp[i,j]
                    if bitImp[peer,j]>0 and random.random() < (prob/bitImp[peer,j]):
                        new_off[i,j] = peer_mask[j]

        off = new_off

        # b) evaluate
        for i in range(popsize):
            e,f = fsknn_feixiang(off[i].astype(float), train_F, train_L, choice)
            ofit[i] = [e,f]

        fronts,_  = nd_sort(ofit, popsize)
        is_elite  = (fronts==1)
        pareto    = ofit[is_elite]
        oldAVE    = paretoAVE.copy()
        paretoAVE = np.array([pareto[:,0].mean(), pareto[:,1].mean()])

        # c) update DR & BI
        DR = np.array([np.sum(fronts>fronts[i]) for i in range(popsize)])/popsize

        if paretoAVE[0] >= oldAVE[0]:
            bitImp = 0.7*bitImp + 0.3*np.outer(DR,FI_norm)/(FI_norm.sum()*popsize)
        else:
            reward = math.exp((4/5)/math.sqrt(2))
            punish = math.exp((-1/5)/math.sqrt(2))
            for i in range(popsize):
                for j in range(dim):
                    if off_prev[i,j] != off[i,j]:
                        bitImp[i,j] *= ( reward if off[i,j] else punish )

        # d) update UI
        err_chart.add_rows({"Avg Error":[paretoAVE[0]]})
        feat_chart.add_rows({"Avg Features":[paretoAVE[1]]})
        progress.progress(int(100*gen/gens))

    st.success("SM‑MOEA finished!")
