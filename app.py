# app.py
import streamlit as st
import numpy as np
import time
import math
import random

from divdata10fold import divdata10fold
from divdata37      import divdata37
from fsknn_feixiang import fsknn_feixiang
from nd_sort        import nd_sort
from tournament_selection import tournament_selection
from mi_test        import mi_test

st.title("SM‑MOEA Real‑Time Progress")
st.markdown("Select your dataset and EA parameters, then click **Run**.")

# UI controls
dataset = st.selectbox("Dataset", [
    "LUNG","GLIOMA","Leukemia_1",
    "DLBCL","9Tumor","Brain_Tumor_1",
    "CARCINOM","Brain_Tumor_2",
    "Leukemia_3","CLL_SUB_111","11_Tumor"
])
popsize = st.number_input("Population size", min_value=10, max_value=500, value=100)
gens    = st.number_input("Generations",     min_value=10, max_value=500, value=100)

if st.button("Run SM‑MOEA"):
    # Load data via 10‑fold LOOCV by default
    train_F, train_L, test_F, test_L = divdata10fold(dataset, 1, fold=10)

    # Config (we fix choice=0.6)
    choice = 0.6

    dim = train_F.shape[1]

    # 1) Initialize dimFitness via 1-D Pareto ranks
    pop0   = np.eye(dim, dtype=float)
    dimfit = np.zeros((dim,2))
    for m in range(dim):
        e,f = fsknn_feixiang(pop0[m], train_F, train_L, choice)
        dimfit[m,0], dimfit[m,1] = e,f
    fronts_feat,_ = nd_sort(dimfit, dim)
    dimFitness   = fronts_feat.copy()

    # 2) Init population masks
    Dec  = np.ones((popsize,dim),dtype=bool)
    Mask = np.zeros((popsize,dim),dtype=bool)
    for i in range(popsize):
        k   = math.ceil(random.random()*dim)
        idx = tournament_selection(2, k, dimFitness)
        Mask[i,idx] = True
    off = Dec & Mask

    # 3) Evaluate initial population
    ofit = np.zeros((popsize,2))
    for i in range(popsize):
        e,f = fsknn_feixiang(off[i].astype(float), train_F, train_L, choice)
        ofit[i] = [e,f]
    fronts,_  = nd_sort(ofit, popsize)
    is_elite  = (fronts==1)
    pareto    = ofit[is_elite]
    paretoAVE = np.array([pareto[:,0].mean(), pareto[:,1].mean()])

    # 4) Compute MI, DR, bitImportance
    MI            = np.array([mi_test(train_F[:,j], train_L) for j in range(dim)])
    DR            = np.array([np.sum(fronts>fronts[i]) for i in range(popsize)])/popsize
    bitImp        = np.outer(DR, MI)/(MI.sum()*popsize)

    # Set up real‑time plots & progress bar
    progress = st.progress(0)
    err_chart   = st.line_chart({"Avg Error":[paretoAVE[0]]})
    feat_chart  = st.line_chart({"Avg Features":[paretoAVE[1]]})

    # 5) Evolutionary loop
    for gen in range(1, gens+1):
        off_prev = off.copy()
        # a) dimensionality reduction + repair
        new_off = off.copy()
        elite_idxs = np.where(is_elite)[0]
        ave_bits   = bitImp.mean(axis=1)
        for i in range(popsize):
            if is_elite[i]: continue
            peer = random.choice(elite_idxs)
            diff = ave_bits[i] - bitImp[i]
            p_flip = (1/(1+np.exp(-5*diff))) * math.exp(-0.1*gen)
            r = np.random.rand(dim)
            # flip 1→0
            to_zero = off[i] & (r < p_flip)
            new_off[i,to_zero] = False
            # repair
            for j in range(dim):
                if bitImp[i,j] > bitImp[peer,j]:
                    new_off[i,j] = off[i,j]
                else:
                    prob = bitImp[peer,j]-bitImp[i,j]
                    if bitImp[peer,j]>0 and random.random() < prob/bitImp[peer,j]:
                        new_off[i,j] = off[peer,j]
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

        # c) update bitImp
        DR = np.array([np.sum(fronts>fronts[i]) for i in range(popsize)])/popsize
        if paretoAVE[0] >= oldAVE[0]:
            bitImp = 0.7*bitImp + 0.3*np.outer(DR,MI)/(MI.sum()*popsize)
        else:
            reward = math.exp((4/5)/math.sqrt(2))
            punish = math.exp((-1/5)/math.sqrt(2))
            for i in range(popsize):
                for j in range(dim):
                    if off_prev[i,j] != off[i,j]:
                        bitImp[i,j] *= reward if off[i,j] else punish

        # d) update UI
        err_chart.add_rows({"Avg Error":[paretoAVE[0]]})
        feat_chart.add_rows({"Avg Features":[paretoAVE[1]]})
        progress.progress(int(100*gen/gens))

    st.success("Done!")
