# main_elastic_stability_tuned.py

import os
import time
import warnings
import numpy as np
import pandas as pd

from sklearn.utils          import resample
from sklearn.preprocessing  import StandardScaler
from sklearn.linear_model   import ElasticNetCV
from sklearn.neighbors      import KNeighborsClassifier
from sklearn.exceptions     import ConvergenceWarning
from sklearn.model_selection import (
    StratifiedKFold, KFold
)
from sklearn.metrics import zero_one_loss

from divdata10fold import divdata10fold
from divdata37     import divdata37

# suppress noisy warnings
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

def get_cv_splitter(y, n_splits=3):
    counts = np.bincount(y)
    if counts.min() < n_splits:
        return KFold(n_splits=n_splits, shuffle=True, random_state=0)
    else:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)

def cv_error_mask(X, y, mask, n_splits=3):
    """Compute KNN CV error on X[:,mask]."""
    errs = []
    splitter = get_cv_splitter(y, n_splits)
    for tr, te in splitter.split(X, y):
        mdl = KNeighborsClassifier(n_neighbors=5)
        mdl.fit(X[tr][:,mask], y[tr])
        errs.append(zero_one_loss(y[te], mdl.predict(X[te][:,mask])))
    return np.mean(errs)

def stability_freq_norm(X, y, base_estimator, n_bootstraps=20):
    """
    Bootstrap the base_estimator, collect feature‐nonzero counts,
    and return freq_norm in [0,1].
    """
    n_feats = X.shape[1]
    freq    = np.zeros(n_feats, dtype=int)
    for b in range(n_bootstraps):
        Xb, yb = resample(X, y, replace=True, random_state=b)
        base_estimator.fit(Xb, yb)
        freq += (base_estimator.coef_ != 0)
    return freq / n_bootstraps

def refine_by_thresholds(freq_norm, X, y, thresholds):
    """
    For each thresh in `thresholds`, build mask = freq_norm>=thresh,
    CV‐evaluate it, pick the mask with lowest CV error (tie→fewer feats).
    """
    best_err = np.inf
    best_mask = None
    for t in thresholds:
        mask = freq_norm >= t
        if not mask.any():
            continue
        err = cv_error_mask(X, y, mask, n_splits=3)
        if (err < best_err) or (err == best_err and mask.sum() < best_mask.sum()):
            best_err, best_mask = err, mask.copy()
    # fallback: pick the single most frequent feature
    if best_mask is None or not best_mask.any():
        best_mask = np.zeros_like(freq_norm, dtype=bool)
        best_mask[np.argmax(freq_norm)] = True
    return best_mask

def evaluate_on_test_set(X, y, mask):
    """Train a 5‐NN on X[:,mask] and measure test error + n_features."""
    mdl = KNeighborsClassifier(n_neighbors=5)
    mdl.fit(X[:,mask], y)
    pred = mdl.predict(X[:,mask])
    return 1 - np.mean(pred == y), int(mask.sum())

def main():
    algorithmName  = 'ElasticNetStabTuned'
    # dataNameArray  = [
    #   '9Tumor','11_Tumor','Brain_Tumor_1','Brain_Tumor_2',
    #   'CARCINOM','CLL_SUB_111','DLBCL','GLIOMA',
    #   'Leukemia_1','Leukemia_3','LUNG'
    # ]
    dataNameArray  = [
      'LUNG'
    ]
    use_LOOCV      = True
    fold           = 10
    iterator       = 3 if use_LOOCV else 1
    results_root   = 'results_enet_stab_tuned'
    os.makedirs(results_root, exist_ok=True)

    # tighten ENet grid for speed
    enet_kwargs = dict(
      l1_ratio=[0.3,0.5,0.7],
      alphas=np.logspace(-3, 1, 15),
      cv=5,
      max_iter=50_000,
      tol=1e-3,
      n_jobs=-1,
      random_state=0
    )

    # thresholds to try on stability freq
    stability_thresholds = [0.3, 0.5, 0.7]

    for dataName in dataNameArray:
        print(f"\n=== Dataset: {dataName} ===")
        outdir = os.path.join(results_root, dataName)
        os.makedirs(outdir, exist_ok=True)

        run_records = []
        for run in range(1, iterator+1):
            print(f"-- run {run}/{iterator} --")
            # 1) split
            if use_LOOCV:
                trF, trL, teF, teL = divdata10fold(dataName, run, fold)
            else:
                trF, trL, teF, teL = divdata37(dataName)

            # 2) scale
            scaler = StandardScaler()
            trFs = scaler.fit_transform(trF)
            teFs = scaler.transform(teF)

            t0 = time.time()
            # 3) fit ElasticNetCV to pick (alpha, l1_ratio)
            enet = ElasticNetCV(**enet_kwargs)
            enet.fit(trFs, trL)

            # 4) compute normalized selection frequency
            stab_est = ElasticNetCV(
                l1_ratio=[enet.l1_ratio_],
                alphas=[enet.alpha_],
                cv=5,
                max_iter=50_000,
                tol=1e-3,
                random_state=0
            )
            freq_norm = stability_freq_norm(
                trFs, trL, stab_est,
                n_bootstraps=20
            )

            # 5) refine mask by scanning stability thresholds
            final_mask = refine_by_thresholds(
                freq_norm, trFs, trL,
                thresholds=stability_thresholds
            )

            runtime = time.time() - t0

            # 6) evaluate on test
            test_err, n_feat = evaluate_on_test_set(teFs, teL, final_mask)

            run_records.append({
                'run':         run,
                'enet_alpha':  enet.alpha_,
                'enet_l1rat':  enet.l1_ratio_,
                'stab_thresh': stability_thresholds,
                'test_err':    test_err,
                'n_features':  n_feat,
                'runtime_sec': runtime
            })

            # save per‐run data
            np.savez(
                os.path.join(outdir, f"{algorithmName}-run{run}.npz"),
                trF=trF, trL=trL,
                teF=teF, teL=teL,
                scaler_mean=scaler.mean_,
                scaler_scale=scaler.scale_,
                enet_coef=enet.coef_,
                freq_norm=freq_norm,
                final_mask=final_mask,
                test_err=test_err,
                n_feat=n_feat,
                runtime=runtime
            )

        # end runs
        df = pd.DataFrame(run_records)
        df.to_csv(os.path.join(outdir,'run_summary.csv'), index=False)

        agg = {
            'dataset':       dataName,
            'mean_test_err': df['test_err'].mean(),
            'std_test_err':  df['test_err'].std(ddof=1),
            'mean_feats':    df['n_features'].mean(),
            'std_feats':     df['n_features'].std(ddof=1),
            'mean_time':     df['runtime_sec'].mean(),
            'std_time':      df['runtime_sec'].std(ddof=1)
        }
        pd.DataFrame([agg]).to_csv(
            os.path.join(outdir,'agg_summary.csv'),
            index=False
        )
        print(f"Results for {dataName} saved in {outdir}")

if __name__ == '__main__':
    main()
