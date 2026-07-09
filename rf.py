# rf_imp_stab_refined_tuned.py

import os, time
import numpy  as np
import pandas as pd

from sklearn.ensemble        import RandomForestClassifier
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, KFold, ParameterSampler
from sklearn.metrics         import zero_one_loss

from divdata10fold import divdata10fold
from divdata37     import divdata37

def get_cv_splitter(y, n_splits=3):
    counts = np.bincount(y)
    if counts.min() < n_splits:
        return KFold(n_splits=n_splits, shuffle=True, random_state=0)
    else:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)

def cv_error_mask(X, y, mask, n_splits=3):
    errs = []
    splitter = get_cv_splitter(y, n_splits)
    for tr, te in splitter.split(X, y):
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X[tr][:, mask], y[tr])
        errs.append(zero_one_loss(y[te], knn.predict(X[te][:, mask])))
    return np.mean(errs)

def refine_by_frequency_cv(trF, trL, freq_norm, n_splits=3):
    threshes = np.sort(np.unique(freq_norm))[::-1]
    best_err, best_mask = 1.0, None
    for t in threshes:
        mask = freq_norm >= t
        if not mask.any(): continue
        err = cv_error_mask(trF, trL, mask, n_splits)
        if err < best_err or (err == best_err and mask.sum() < best_mask.sum()):
            best_err, best_mask = err, mask.copy()
    if best_mask is None or not best_mask.any():
        best_mask = np.zeros_like(freq_norm, dtype=bool)
        best_mask[np.argmax(freq_norm)] = True
    return best_mask

def stability_selection(trF, trL, pct, n_bootstraps=20, rf_params=None):
    n, d = trF.shape
    rf0 = RandomForestClassifier(**(rf_params or {}))
    freq = np.zeros(d, dtype=int)
    for b in range(n_bootstraps):
        idx = np.random.choice(n, n, replace=True)
        rf0.fit(trF[idx], trL[idx])
        imp = rf0.feature_importances_
        thr = np.percentile(imp, pct)
        mask_b = imp > thr
        if not mask_b.any():
            mask_b[np.argmax(imp)] = True
        freq += mask_b
    return freq / n_bootstraps

def evaluate_on_test_set(teF, teL, mask):
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(teF[:, mask], teL)
    pred = knn.predict(teF[:, mask])
    return 1.0 - np.mean(pred == teL), int(mask.sum())

def tune_hyperparams(trF, trL, rf_base, imp, n_iter=12):
    """
    Random search over hyperparams:
      - n_estimators: 50,100,200
      - max_features: 'sqrt','log2'
      - n_bootstraps: 10,20,40
      - pct:          50,60,70,80
    We do a quick 3-fold CV on each (using raw importances + freq selection),
    and pick the combo with lowest CV error (ties→fewer features).
    """
    param_dist = {
        'n_estimators': [50,100,200],
        'max_features': ['sqrt','log2'],
        'n_bootstraps': [10,20,40],
        'pct':          [50,60,70,80],
    }
    best = (np.inf, np.inf, None)
    for params in ParameterSampler(param_dist, n_iter, random_state=0):
        # fit RF with these params to get fresh importances
        rf = RandomForestClassifier(
            n_estimators=params['n_estimators'],
            max_features=params['max_features'],
            random_state=0,
            n_jobs=-1
        )
        rf.fit(trF, trL)
        imp0 = rf.feature_importances_

        # threshold raw importances at pct→mask0
        thr = np.percentile(imp0, params['pct'])
        mask0 = imp0 > thr
        if not mask0.any():
            mask0[np.argmax(imp0)] = True

        # get stability freq_norm
        freq = stability_selection(
            trF, trL, params['pct'],
            n_bootstraps=params['n_bootstraps'],
            rf_params=dict(
                n_estimators=params['n_estimators'],
                max_features=params['max_features'],
                random_state=0,
                n_jobs=-1
            )
        )
        # refine via CV
        mask = refine_by_frequency_cv(trF, trL, freq, n_splits=3)

        err = cv_error_mask(trF, trL, mask, n_splits=3)
        feats = mask.sum()
        if err < best[0] or (err == best[0] and feats < best[1]):
            best = (err, feats, params)
    return best[2]

def main():
    algorithmName = 'RFImp_StabRefined_Tuned'
    # dataNameArray = [
    #     '9Tumor','11_Tumor','Brain_Tumor_1','Brain_Tumor_2',
    #     'CARCINOM','CLL_SUB_111','DLBCL','GLIOMA',
    #     'Leukemia_1','Leukemia_3','LUNG'
    # ]
    dataNameArray = [
        'LUNG'
    ]
    use_LOOCV    = True
    fold         = 10
    iterator     = 3 if use_LOOCV else 1
    results_root = 'results_rf_stab_refined_tuned'
    os.makedirs(results_root, exist_ok=True)

    rf_base = dict(random_state=0, n_jobs=-1)

    for dataName in dataNameArray:
        print(f"\n=== Dataset: {dataName} ===")
        outdir = os.path.join(results_root, dataName)
        os.makedirs(outdir, exist_ok=True)

        records = []
        for run in range(1, iterator+1):
            print(f"-- run {run}/{iterator} --", end=' ')
            if use_LOOCV:
                trF, trL, teF, teL = divdata10fold(dataName, run, fold)
            else:
                trF, trL, teF, teL = divdata37(dataName)

            # initial importances (50, sqrt) just to seed tuning
            rf0 = RandomForestClassifier(**dict(rf_base, n_estimators=50, max_features='sqrt'))
            rf0.fit(trF, trL)
            imp = rf0.feature_importances_

            # hyperparam search
            best_params = tune_hyperparams(trF, trL, rf_base, imp, n_iter=12)
            print(f"[{best_params}] ", end='')

            # now build final
            t0 = time.time()
            rf_all = RandomForestClassifier(
                n_estimators=best_params['n_estimators'],
                max_features=best_params['max_features'],
                **rf_base
            )
            rf_all.fit(trF, trL)
            imp = rf_all.feature_importances_

            # raw‐threshold → pct, bootstrap, refine
            freq_norm = stability_selection(
                trF, trL, best_params['pct'],
                n_bootstraps=best_params['n_bootstraps'],
                rf_params=dict(
                    n_estimators=best_params['n_estimators'],
                    max_features=best_params['max_features'],
                    **rf_base
                )
            )
            final_mask = refine_by_frequency_cv(trF, trL, freq_norm, n_splits=3)
            runtime    = time.time() - t0

            err_test, n_feat = evaluate_on_test_set(teF, teL, final_mask)

            records.append({
                'run':        run,
                **best_params,
                'test_err':   err_test,
                'n_features': n_feat,
                'runtime':    runtime
            })

            print(f"err={err_test:.3f},f={n_feat},t={runtime:.1f}s")

        df = pd.DataFrame(records)
        df.to_csv(os.path.join(outdir,'run_summary.csv'), index=False)
        agg = {
            'dataset':       dataName,
            'mean_test_err': df['test_err'].mean(),
            'std_test_err':  df['test_err'].std(ddof=1),
            'mean_feats':    df['n_features'].mean(),
            'std_feats':     df['n_features'].std(ddof=1),
            'mean_time':     df['runtime'].mean(),
            'std_time':      df['runtime'].std(ddof=1)
        }
        pd.DataFrame([agg]).to_csv(
            os.path.join(outdir,'agg_summary.csv'),
            index=False
        )
        print(f"Results for {dataName} saved in {outdir}")

if __name__=='__main__':
    main()
