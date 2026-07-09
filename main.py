# main.py

import os
import time
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from divdata10fold import divdata10fold
from divdata37     import divdata37
from sm_moea       import sm_moea
from nd_sort       import nd_sort

def evaluate_on_test_set(test_F, test_L, masks):
    """Return (errors, n_feats) for each boolean mask in masks."""
    errs, feats = [], []
    for mask in masks:
        sel = mask.copy()
        if not sel.any():
            errs.append(1.0)
            feats.append(0)
            continue
        mdl = KNeighborsClassifier(n_neighbors=5)
        mdl.fit(test_F[:, sel], test_L)
        pred = mdl.predict(test_F[:, sel])
        errs.append(1.0 - np.mean(pred == test_L))
        feats.append(int(sel.sum()))
    return np.array(errs), np.array(feats)

def main():
    # ───────────────────────────────────────────────────────────────────────────
    # 1) USER SETTINGS
    algorithmName  = 'SM-MOEA'
    #dataNameArray = ['9Tumor','11_Tumor','Brain_Tumor_1','Brain_Tumor_2','CARCINOM','CLL_SUB_111','DLBCL','GLIOMA','Leukemia_1','Leukemia_3','LUNG']
    dataNameArray  = [
        'LUNG'
    ]
    use_LOOCV      = True
    fold           = 10
    iterator       = 3 if use_LOOCV else 1
    maxFES         = 100
    sizep          = 100
    choice         = 0.6
    CNTTIME        = maxFES * iterator
    results_root   = 'results'
    # ───────────────────────────────────────────────────────────────────────────

    os.makedirs(results_root, exist_ok=True)

    for dataName in dataNameArray:
        print(f"\n=== Dataset: {dataName} ===")
        outdir = os.path.join(results_root, dataName)
        os.makedirs(outdir, exist_ok=True)

        # per‐run records
        run_records = []

        # collect for union‐Pareto
        union_objs = []

        for run in range(1, iterator+1):
            print(f"‐‐ run {run}/{iterator} ‐‐")
            # 1) split
            if use_LOOCV:
                train_F, train_L, test_F, test_L = divdata10fold(dataName, run, fold)
            else:
                train_F, train_L, test_F, test_L = divdata37(dataName)

            # 2) launch SM-MOEA
            config = dict(maxFES=maxFES, sizep=sizep, CNTTIME=CNTTIME, choice=choice)
            t0 = time.time()
            sol_objs, elapsed, final_masks, all_objs, elite_idxs, \
            paretoAVE, histories, bitImp = sm_moea(train_F, train_L, run, config)
            elapsed = time.time() - t0

            # 3) eval solutions on the TEST set
            masks = final_masks[elite_idxs]
            errs, feats = evaluate_on_test_set(test_F, test_L, masks)

            # record per‐solution into union
            for e,f in zip(errs,feats):
                union_objs.append((e,f))

            # record this run’s aggregated metrics
            run_records.append({
                'run':          run,
                'mean_err':     errs.mean(),
                'std_err':      errs.std(ddof=1),
                'mean_feats':   feats.mean(),
                'std_feats':    feats.std(ddof=1),
                'runtime_sec':  elapsed
            })

            # 4) save per‐run .npz
            np.savez(
                os.path.join(outdir, f"{algorithmName}-{dataName}-run{run}.npz"),
                train_F=train_F, train_L=train_L,
                test_F=test_F,   test_L=test_L,
                sol_objs=sol_objs,
                masks=masks,
                all_objs=all_objs,
                histories=histories,
                paretoAVE=paretoAVE,
                bitImportance=bitImp,
                runtime=elapsed
            )

        # end runs

        # 5) write run_summary.csv
        df_runs = pd.DataFrame(run_records)
        df_runs.to_csv(os.path.join(outdir,'run_summary.csv'), index=False)

        # 6) union‐Pareto front
        union_arr = np.array(union_objs)
        if union_arr.size:
            frontsU,_ = nd_sort(union_arr, union_arr.shape[0])
            pfidx = np.where(frontsU==1)[0]
            union_pf = union_arr[pfidx]
        else:
            union_pf = np.empty((0,2))
        # save union front
        np.savez(
            os.path.join(outdir, f"{algorithmName}-{dataName}-union.npz"),
            union_front=union_pf
        )

        # 7) write agg_summary.csv (aggregate across runs)
        agg = {
            'dataset':      dataName,
            'union_err':    union_pf[:,0].mean() if union_pf.size else np.nan,
            'union_feats':  union_pf[:,1].mean() if union_pf.size else np.nan,
            'mean_run_err': df_runs['mean_err'].mean(),
            'std_run_err':  df_runs['mean_err'].std(ddof=1),
            'mean_run_feats': df_runs['mean_feats'].mean(),
            'std_run_feats':  df_runs['mean_feats'].std(ddof=1),
            'mean_runtime':   df_runs['runtime_sec'].mean(),
            'std_runtime':    df_runs['runtime_sec'].std(ddof=1)
        }
        pd.DataFrame([agg]).to_csv(os.path.join(outdir,'agg_summary.csv'), index=False)

        print(f"Results for {dataName} in {outdir}")

if __name__ == '__main__':
    main()
